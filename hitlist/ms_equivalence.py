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

"""Species-, instrument-, and prep-conditioned MS candidate peptide sets (#1038).

Provides a deterministic, opt-in derived layer over lossless Hitlist facts and
reference proteomes (never mutating raw observed rows or generating negatives):

- **Phase 1 (100% corpus coverage immediately)**:
  - ``il_key`` (``I -> L``) species-proteome equivalence index and candidate-set
    resolver returning ``[(peptide, n_flank, c_flank, gene_id, gene_name,
    protein_id, match_kind)]`` plus ``is_il_ambiguous_in_proteome`` and
    ``n_proteome_il_candidates``.
  - Synthetic non-MS assays (``mhc_binding``, ``mhc_stability``, ``tcell``)
    always resolve to a singleton ``{(exact_peptide, "exact")}``.
  - Cross-species MHC-I NGLY1 vs. chemical deamidation classifier checking
    source-protein-context ``N-X-S/T (X != P)`` (including ``c_flank``) +
    site-level UniProt glycosite / ER-lumenal topology.
  - ``OX:M`` bare-sequence linking (``match_kind="met_ox_bare"``) and
    orthogonal ``ptm_disposition`` classification.
- **Phase 2 (strictly gated on #1037 acquisition metadata)**:
  - Near-isobaric ~33-36 mDa expansions (``K <-> Q``, ``M(ox) <-> F``,
    ``Hyp <-> I/L``) ONLY when ``ms1_resolution_tier == "low_res"``.
  - N-terminal P1-P2 inversion audit flags ONLY when ``search_mode == "de_novo"``
    (or explicitly requested for unmapped cryptic audits).
"""

from __future__ import annotations

import re
from collections.abc import Iterable

import pandas as pd

from .peptide_modifications import classify_ptm_disposition
from .proteome import DEFAULT_FLANK, SEED_KMER_LENGTH, ProteomeIndex

#: Canonical candidate-set match kinds emitted by :func:`resolve_ms_peptide_candidates`.
MATCH_KIND_VALUES: tuple[str, ...] = (
    "exact",
    "isobaric_il",
    "isobaric_il_reference_match",
    "observed_unmapped",
    "ngly1_deamidated",
    "deamidation_wt_candidate",
    "met_ox_bare",
    "low_res_kq",
    "low_res_mox_f",
    "low_res_hyp_il",
    "p1_p2_inversion",
)

#: Cross-species NGLY1 vs. chemical deamidation dispositions (#1038).
DEAMIDATION_DISPOSITION_VALUES: tuple[str, ...] = (
    "not_applicable",
    "ngly1_high_confidence",
    "ngly1_motif_only",
    "chemical_deamidation_hotspot",
    "glutamine_deamidation_ambiguous",
    "deamidation_ambiguous",
)

SYNTHETIC_ASSAY_MODALITIES: frozenset[str] = frozenset(
    {
        "binding",
        "mhc_binding",
        "mhc_stability",
        "stability",
        "tcell",
        "t_cell",
        "synthetic_assay",
    }
)

_MOD_ITEM_RE = re.compile(r"^([A-Z][A-Z0-9]*):([A-Z])(\d+)$")


def il_key(peptide: str) -> str:
    """Canonical MS-isobaric I/L equivalence key (replaces ``I`` with ``L``)."""
    return str(peptide or "").strip().upper().replace("I", "L")


class ProteomeILIndex:
    """Fast ``il_key`` (``I <-> L``) equivalence index over a reference proteome (#1038).

    Indexes every reference protein under ``I -> L`` normalization using a fixed
    k-mer seed so looking up all real biological ``I/L`` isomers of any peptide
    (length >= ``seed_length``) returns exact proteome sequences with verified
    flanking context ``(n_flank, c_flank)``, ``gene_id``, ``gene_name``, and
    ``protein_id`` — collapsing ``2^{n_IL}`` theoretical strings to 1-3 real
    reference candidates.
    """

    def __init__(
        self,
        *,
        proteins: dict[str, str],
        protein_meta: dict[str, dict],
        seed_length: int = SEED_KMER_LENGTH,
        flank: int = DEFAULT_FLANK,
        proteome_index: ProteomeIndex | None = None,
    ) -> None:
        self.proteins = proteins
        self.protein_meta = protein_meta
        self.seed_length = int(seed_length)
        self.flank = int(flank)
        self.proteome_index = proteome_index
        self._il_proteins: dict[str, str] = {
            pid: seq.replace("I", "L") for pid, seq in proteins.items()
        }
        self._seed_postings: dict[str, list[tuple[str, int]]] = {}
        k = self.seed_length
        for pid, il_seq in self._il_proteins.items():
            n = len(il_seq)
            if n < k:
                continue
            for pos in range(n - k + 1):
                seed = il_seq[pos : pos + k]
                self._seed_postings.setdefault(seed, []).append((pid, pos))

    @classmethod
    def from_proteome_index(
        cls,
        index: ProteomeIndex,
        *,
        seed_length: int | None = None,
        flank: int = DEFAULT_FLANK,
    ) -> ProteomeILIndex:
        """Build an ``il_key`` equivalence index from an existing :class:`ProteomeIndex`."""
        k = int(seed_length) if seed_length is not None else min(index.lengths)
        return cls(
            proteins=index.proteins,
            protein_meta=index.protein_meta,
            seed_length=k,
            flank=flank,
            proteome_index=index,
        )

    def lookup_exact(self, peptide: str) -> list[dict[str, object]]:
        """Return deduplicated reference hits matching ``peptide`` exactly."""
        pep = str(peptide or "").strip().upper()
        if not pep:
            return []
        if self.proteome_index is not None and len(pep) >= min(self.proteome_index.lengths):
            hits = self.proteome_index.lookup(pep)
            return self._format_hits(hits, len(pep))
        return [h for h in self.lookup_il_candidates(pep) if h["peptide"] == pep]

    def lookup_il_candidates(self, peptide: str) -> list[dict[str, object]]:
        """Return all reference-proteome peptides sharing ``il_key(peptide)``.

        Deduplicates to one deterministic best protein occurrence per distinct
        candidate peptide sequence (preferring canonical transcript, protein-coding
        biotype, non-empty gene name, longer flanks, then lexicographic protein/pos).
        """
        pep = str(peptide or "").strip().upper()
        plen = len(pep)
        if plen < self.seed_length:
            return []
        key = il_key(pep)
        postings = self._seed_postings.get(key[: self.seed_length])
        if not postings:
            return []
        raw_hits: list[tuple[str, int]] = []
        for pid, pos in postings:
            il_seq = self._il_proteins[pid]
            if pos + plen <= len(il_seq) and il_seq[pos : pos + plen] == key:
                raw_hits.append((pid, pos))
        return self._format_hits(raw_hits, plen)

    def _format_hits(
        self,
        raw_hits: Iterable[tuple[str, int]],
        plen: int,
    ) -> list[dict[str, object]]:
        best_by_peptide: dict[str, tuple[tuple, dict[str, object]]] = {}
        for pid, pos in raw_hits:
            seq = self.proteins[pid]
            cand_pep = seq[pos : pos + plen]
            n_flank = seq[max(0, pos - self.flank) : pos]
            c_flank = seq[pos + plen : pos + plen + self.flank]
            meta = self.protein_meta.get(pid, {})
            gene_name = str(meta.get("gene_name") or "")
            gene_id = str(meta.get("gene_id") or "")
            is_canon = bool(meta.get("is_canonical_transcript", False))
            biotype = str(meta.get("gene_biotype") or "")
            rank = (
                0 if is_canon else 1,
                0 if biotype == "protein_coding" else 1,
                0 if gene_name else 1,
                -(len(n_flank) + len(c_flank)),
                pid,
                pos,
            )
            record: dict[str, object] = {
                "peptide": cand_pep,
                "n_flank": n_flank,
                "c_flank": c_flank,
                "gene_id": gene_id,
                "gene_name": gene_name,
                "protein_id": pid,
                "position": int(pos),
            }
            prev = best_by_peptide.get(cand_pep)
            if prev is None or rank < prev[0]:
                best_by_peptide[cand_pep] = (rank, record)
        return [item[1] for _, item in sorted(best_by_peptide.items(), key=lambda kv: kv[0])]


def _parse_mod_entries(peptide_modifications: str) -> list[tuple[str, str, int]]:
    out: list[tuple[str, str, int]] = []
    text = str(peptide_modifications or "").strip()
    if not text:
        return out
    for part in text.split(";"):
        m = _MOD_ITEM_RE.match(part.strip())
        if m:
            out.append((m.group(1), m.group(2), int(m.group(3))))
    return out


def classify_deamidation_disposition(
    peptide: str,
    *,
    mhc_class: str = "",
    c_flank: str = "",
    peptide_modifications: str = "",
    deamidated_positions: Iterable[int] | None = None,
    wt_peptide: str = "",
    is_annotated_glycosite: bool = False,
    has_er_lumenal_topology: bool = False,
    prep_protocol: str = "unknown",
) -> dict[str, object]:
    """Classify ``N -> D`` / ``Q -> E`` deamidation into biological NGLY1 vs. artifact (#1038).

    Checks the canonical ``N-X-S/T (X != P)`` sequon in full source-protein
    context (``peptide + c_flank``) so P8/P9 N-glycosites whose ``X`` and ``S/T``
    reside in ``c_flank`` are detected accurately. Requires site-level UniProt
    ``CARBOHYD`` annotation or ER-lumenal/secreted topology for
    ``ngly1_high_confidence``.
    """
    pep = str(peptide or "").strip().upper()
    cfl = str(c_flank or "").strip().upper()
    cls = str(mhc_class or "").strip().upper()
    prep = str(prep_protocol or "unknown").strip().lower()
    wt = str(wt_peptide or "").strip().upper()

    # Collect 0-based (index, wt_residue) deamidation sites from explicit DEAM mods,
    # explicit positions, or a 1-aa N->D / Q->E comparison against wt_peptide.
    sites: list[tuple[int, str]] = []
    for mod, res, pos1 in _parse_mod_entries(peptide_modifications):
        if mod == "DEAM" and res in {"N", "Q"} and 1 <= pos1 <= len(pep):
            sites.append((pos1 - 1, res))
    if deamidated_positions is not None:
        for pos1 in deamidated_positions:
            idx = int(pos1) - 1
            if 0 <= idx < len(pep):
                wt_res = (
                    wt[idx]
                    if len(wt) == len(pep) and wt[idx] in {"N", "Q"}
                    else ("Q" if pep[idx] in {"Q", "E"} else "N")
                )
                if (idx, wt_res) not in sites:
                    sites.append((idx, wt_res))
    if not sites and wt and len(wt) == len(pep):
        diffs = [(i, wt[i], pep[i]) for i in range(len(pep)) if wt[i] != pep[i]]
        if len(diffs) == 1:
            idx, ref_aa, alt_aa = diffs[0]
            if (ref_aa, alt_aa) in {("N", "D"), ("Q", "E")}:
                sites.append((idx, ref_aa))

    if not sites:
        return {
            "deamidation_disposition": "not_applicable",
            "has_ngly1_sequon": False,
            "has_ngs_ngt_overlap": False,
            "has_chemical_hotspot": False,
            "wt_candidate_peptide": "",
        }

    # Reconstruct WT sequence with N/Q restored at deamidated sites.
    wt_chars = list(pep)
    for idx, wt_res in sites:
        wt_chars[idx] = wt_res
    wt_reconstructed = "".join(wt_chars)
    full_context = wt_reconstructed + cfl

    asn_sites = [idx for idx, res in sites if res == "N"]
    gln_sites = [idx for idx, res in sites if res == "Q"]

    has_ngly1_sequon = False
    has_ngs_ngt_overlap = False
    has_chemical_hotspot = False

    for idx in asn_sites:
        next1 = full_context[idx + 1] if idx + 1 < len(full_context) else ""
        next2 = full_context[idx + 2] if idx + 2 < len(full_context) else ""
        if next1 in {"G", "S"}:
            has_chemical_hotspot = True
        if next1 and next1 != "P" and next2 in {"S", "T"}:
            has_ngly1_sequon = True
            if next1 == "G":
                has_ngs_ngt_overlap = True

    if asn_sites:
        if cls == "I" and has_ngly1_sequon:
            if is_annotated_glycosite or has_er_lumenal_topology:
                disposition = "ngly1_high_confidence"
            else:
                disposition = "ngly1_motif_only"
        elif has_chemical_hotspot or prep == "enzymatic_digest":
            disposition = "chemical_deamidation_hotspot"
        else:
            disposition = "deamidation_ambiguous"
    elif gln_sites:
        disposition = "glutamine_deamidation_ambiguous"
    else:
        disposition = "deamidation_ambiguous"

    return {
        "deamidation_disposition": disposition,
        "has_ngly1_sequon": has_ngly1_sequon,
        "has_ngs_ngt_overlap": has_ngs_ngt_overlap,
        "has_chemical_hotspot": has_chemical_hotspot,
        "wt_candidate_peptide": wt_reconstructed if wt_reconstructed != pep else "",
    }


def _single_aa_substitutions(
    peptide: str,
    swap_pairs: Iterable[tuple[str, str]],
    *,
    restrict_positions: set[int] | None = None,
) -> set[str]:
    """Generate unique single-AA substitutions matching ``swap_pairs``."""
    out: set[str] = set()
    pair_list = list(swap_pairs)
    for idx, aa in enumerate(peptide):
        if restrict_positions is not None and idx not in restrict_positions:
            continue
        for src, dst in pair_list:
            if aa == src:
                out.add(peptide[:idx] + dst + peptide[idx + 1 :])
    return out


def resolve_ms_peptide_candidates(
    peptide: str,
    *,
    il_index: ProteomeILIndex | None = None,
    assay_modality: str = "ms",
    mhc_class: str = "",
    has_ptm=False,
    peptide_modifications: str = "",
    peptide_modifications_raw: str = "",
    ms1_resolution_tier: str = "unknown",
    prep_protocol: str = "unknown",
    search_mode: str = "unknown",
    wt_peptide: str = "",
    c_flank: str = "",
    is_annotated_glycosite: bool = False,
    has_er_lumenal_topology: bool = False,
    include_de_novo_inversions: bool = False,
) -> dict[str, object]:
    """Resolve species-, instrument-, and prep-conditioned candidate peptide sets (#1038).

    Never fabricates unknown acquisition metadata:
    - Synthetic non-MS assays always resolve to singleton ``{(peptide, "exact")}``.
    - Phase 1 (``I/L`` proteome equivalence, NGLY1 vs. chemical deamidation,
      ``OX:M`` bare-sequence linking) runs on 100% of MS rows.
    - Phase 2 near-isobaric ~33-36 mDa expansions (``K <-> Q``, ``M(ox) <-> F``,
      ``Hyp <-> I/L``) run ONLY when ``ms1_resolution_tier == "low_res"``.
    - P1-P2 inversions run ONLY when ``search_mode == "de_novo"`` or
      ``include_de_novo_inversions=True``.
    """
    pep = str(peptide or "").strip().upper()
    mod_norm = str(assay_modality or "ms").strip().lower()
    prep_norm = str(prep_protocol or "unknown").strip().lower()
    tier_norm = str(ms1_resolution_tier or "unknown").strip().lower()
    smode_norm = str(search_mode or "unknown").strip().lower()
    key = il_key(pep)

    # Synthetic non-MS assays carry zero MS sequence ambiguity.
    if mod_norm in SYNTHETIC_ASSAY_MODALITIES or prep_norm == "synthetic_assay":
        exact_hits = il_index.lookup_exact(pep) if il_index is not None else []
        if exact_hits:
            cand = {**exact_hits[0], "match_kind": "exact"}
        else:
            cand = {
                "peptide": pep,
                "n_flank": "",
                "c_flank": c_flank,
                "gene_id": "",
                "gene_name": "",
                "protein_id": "",
                "position": -1,
                "match_kind": "exact",
            }
        ptm_disp = classify_ptm_disposition(
            has_ptm, peptide_modifications, peptide_modifications_raw
        )
        return {
            "peptide": pep,
            "il_key": key,
            "candidates": [cand],
            "is_il_ambiguous_in_proteome": False,
            "n_proteome_il_candidates": 1,
            "deamidation_disposition": "not_applicable",
            "ptm_disposition": ptm_disp,
        }

    candidates: list[dict[str, object]] = []
    seen_pairs: set[tuple[str, str]] = set()

    def _add_candidate(rec: dict[str, object], match_kind: str) -> None:
        pair = (str(rec["peptide"]), match_kind)
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            candidates.append({**rec, "match_kind": match_kind})

    # Phase 1a: species-proteome I/L equivalence set.
    il_hits = il_index.lookup_il_candidates(pep) if il_index is not None else []
    exact_present = any(h["peptide"] == pep for h in il_hits)
    effective_c_flank = c_flank
    if il_hits:
        for hit in il_hits:
            if hit["peptide"] == pep:
                if not effective_c_flank:
                    effective_c_flank = str(hit.get("c_flank") or "")
                _add_candidate(hit, "exact")
            else:
                kind = "isobaric_il" if exact_present else "isobaric_il_reference_match"
                _add_candidate(hit, kind)
        n_il_cands = len(il_hits)
        is_il_ambig = n_il_cands >= 2 or not exact_present
    else:
        _add_candidate(
            {
                "peptide": pep,
                "n_flank": "",
                "c_flank": effective_c_flank,
                "gene_id": "",
                "gene_name": "",
                "protein_id": "",
                "position": -1,
            },
            "observed_unmapped",
        )
        n_il_cands = 0
        is_il_ambig = False

    # Phase 1b: NGLY1 vs. chemical deamidation disposition.
    deam_info = classify_deamidation_disposition(
        pep,
        mhc_class=mhc_class,
        c_flank=effective_c_flank,
        peptide_modifications=peptide_modifications,
        wt_peptide=wt_peptide,
        is_annotated_glycosite=is_annotated_glycosite,
        has_er_lumenal_topology=has_er_lumenal_topology,
        prep_protocol=prep_norm,
    )
    deam_disp = str(deam_info["deamidation_disposition"])
    if deam_disp == "ngly1_high_confidence":
        # Tag presented D-form explicitly as biologically deglycosylated.
        presented_d = pep
        if not wt_peptide and deam_info["wt_candidate_peptide"] == "":
            # Explicit DEAM:N on an unmodified-letter bare sequence: construct D form.
            chars = list(pep)
            for mod, res, pos1 in _parse_mod_entries(peptide_modifications):
                if mod == "DEAM" and res == "N" and 1 <= pos1 <= len(chars):
                    chars[pos1 - 1] = "D"
            presented_d = "".join(chars)
        _add_candidate(
            {
                "peptide": presented_d,
                "n_flank": candidates[0]["n_flank"] if candidates else "",
                "c_flank": effective_c_flank,
                "gene_id": candidates[0]["gene_id"] if candidates else "",
                "gene_name": candidates[0]["gene_name"] if candidates else "",
                "protein_id": candidates[0]["protein_id"] if candidates else "",
                "position": candidates[0]["position"] if candidates else -1,
            },
            "ngly1_deamidated",
        )
    elif deam_disp in {
        "chemical_deamidation_hotspot",
        "deamidation_ambiguous",
        "glutamine_deamidation_ambiguous",
    }:
        wt_cand = str(deam_info["wt_candidate_peptide"] or pep)
        wt_hits = il_index.lookup_exact(wt_cand) if il_index is not None else []
        if wt_hits:
            _add_candidate(wt_hits[0], "deamidation_wt_candidate")
        else:
            _add_candidate(
                {
                    "peptide": wt_cand,
                    "n_flank": "",
                    "c_flank": effective_c_flank,
                    "gene_id": "",
                    "gene_name": "",
                    "protein_id": "",
                    "position": -1,
                },
                "deamidation_wt_candidate",
            )

    # Phase 1c: OX:M bare-sequence linking (for negative decoy exclusion & optional MIL).
    parsed_mods = _parse_mod_entries(peptide_modifications)
    met_ox_positions = {pos1 - 1 for mod, res, pos1 in parsed_mods if mod == "OX" and res == "M"}
    if met_ox_positions:
        exact_m = il_index.lookup_exact(pep) if il_index is not None else []
        if exact_m:
            _add_candidate(exact_m[0], "met_ox_bare")
        else:
            _add_candidate(
                {
                    "peptide": pep,
                    "n_flank": "",
                    "c_flank": effective_c_flank,
                    "gene_id": "",
                    "gene_name": "",
                    "protein_id": "",
                    "position": -1,
                },
                "met_ox_bare",
            )

    # Phase 2a: low_res MS1 (~33-36 mDa near-isobaric shifts) strictly gated on #1037 tier.
    if tier_norm == "low_res" and il_index is not None:
        # K <-> Q (0.0364 Da)
        for cand_seq in sorted(_single_aa_substitutions(pep, (("K", "Q"), ("Q", "K")))):
            for hit in il_index.lookup_exact(cand_seq):
                _add_candidate(hit, "low_res_kq")
        # M(ox) <-> F (0.0330 Da)
        if met_ox_positions or "F" in pep:
            mox_f_cands: set[str] = set()
            if met_ox_positions:
                mox_f_cands |= _single_aa_substitutions(
                    pep, (("M", "F"),), restrict_positions=met_ox_positions
                )
            if "F" in pep:
                mox_f_cands |= _single_aa_substitutions(pep, (("F", "M"),))
            for cand_seq in sorted(mox_f_cands):
                for hit in il_index.lookup_exact(cand_seq):
                    _add_candidate(hit, "low_res_mox_f")
        # Hyp <-> I/L (0.0364 Da)
        hyp_positions = {pos1 - 1 for mod, res, pos1 in parsed_mods if mod == "HYP" and res == "P"}
        if hyp_positions or "I" in pep or "L" in pep:
            hyp_cands: set[str] = set()
            if hyp_positions:
                hyp_cands |= _single_aa_substitutions(
                    pep, (("P", "I"), ("P", "L")), restrict_positions=hyp_positions
                )
            if "I" in pep or "L" in pep:
                hyp_cands |= _single_aa_substitutions(pep, (("I", "P"), ("L", "P")))
            for cand_seq in sorted(hyp_cands):
                for hit in il_index.lookup_exact(cand_seq):
                    _add_candidate(hit, "low_res_hyp_il")

    # Phase 2b: de novo N-terminal P1-P2 inversion audit flag strictly gated on search_mode.
    if (
        (smode_norm == "de_novo" or include_de_novo_inversions)
        and len(pep) >= 2
        and il_index is not None
    ):
        swapped = pep[1] + pep[0] + pep[2:]
        if swapped != pep:
            for hit in il_index.lookup_exact(swapped):
                _add_candidate(hit, "p1_p2_inversion")

    ptm_disp = classify_ptm_disposition(
        has_ptm,
        peptide_modifications,
        peptide_modifications_raw,
        deamidation_disposition=deam_disp,
    )
    return {
        "peptide": pep,
        "il_key": key,
        "candidates": candidates,
        "is_il_ambiguous_in_proteome": is_il_ambig,
        "n_proteome_il_candidates": n_il_cands,
        "deamidation_disposition": deam_disp,
        "ptm_disposition": ptm_disp,
    }


def annotate_ms_equivalence_summary(
    obs: pd.DataFrame,
    *,
    il_index: ProteomeILIndex | None = None,
) -> pd.DataFrame:
    """Attach lightweight Phase 1 ``il_key``, ambiguity, and PTM disposition columns to ``obs``."""
    out = obs.copy()
    if out.empty:
        out["il_key"] = pd.Series(dtype="string")
        out["is_il_ambiguous_in_proteome"] = pd.Series(dtype=bool)
        out["n_proteome_il_candidates"] = pd.Series(dtype="int64")
        out["ptm_disposition"] = pd.Series(dtype="string")
        return out

    peps = out["peptide"].astype("string").fillna("")
    out["il_key"] = peps.str.upper().str.replace("I", "L", regex=False)

    if il_index is not None:
        uniq_peps = peps.unique().tolist()
        ambig_map: dict[str, bool] = {}
        count_map: dict[str, int] = {}
        for p in uniq_peps:
            hits = il_index.lookup_il_candidates(str(p))
            n_hits = len(hits)
            exact = any(h["peptide"] == str(p).upper() for h in hits)
            count_map[p] = n_hits
            ambig_map[p] = n_hits >= 2 or (n_hits == 1 and not exact)
        out["n_proteome_il_candidates"] = peps.map(count_map).fillna(0).astype("int64")
        out["is_il_ambiguous_in_proteome"] = peps.map(ambig_map).fillna(False).astype(bool)
    else:
        out["n_proteome_il_candidates"] = 0
        out["is_il_ambiguous_in_proteome"] = False

    has_ptm_col = out["has_ptm"] if "has_ptm" in out.columns else pd.Series(pd.NA, index=out.index)
    mods_col = (
        out["peptide_modifications"].astype("string").fillna("")
        if "peptide_modifications" in out.columns
        else pd.Series("", index=out.index, dtype="string")
    )
    raw_col = (
        out["peptide_modifications_raw"].astype("string").fillna("")
        if "peptide_modifications_raw" in out.columns
        else pd.Series("", index=out.index, dtype="string")
    )
    work = pd.DataFrame(
        {
            "hp": has_ptm_col.astype("boolean")
            .map({True: "1", False: "0"})
            .astype("string")
            .fillna("?"),
            "m": mods_col,
            "r": raw_col,
        }
    )
    uniq = work.drop_duplicates().copy()
    uniq["_disp"] = [
        classify_ptm_disposition(pd.NA if h == "?" else (h == "1"), m, r)
        for h, m, r in uniq.itertuples(index=False, name=None)
    ]
    out["ptm_disposition"] = (
        work.merge(uniq, on=["hp", "m", "r"], how="left")["_disp"].astype("string").to_numpy()
    )
    return out
