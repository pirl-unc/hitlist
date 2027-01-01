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

"""Parse IEDB PTM annotations from the Epitope|Name column.

IEDB sometimes embeds post-translational modifications inline in the
peptide name, e.g. ``LQPFPQPQLPY + DEAM(Q8)`` (deamidated Q at position
8). When stored as-is, these strings break length-based filters, model
training inputs, and amino-acid validation. This module pulls the
modification out into a structured form while preserving the
information.

Output of :func:`parse_peptide_modifications`:

- ``peptide`` — bare AA sequence (no annotation).
- ``peptide_modifications`` — canonical ``MOD:<residue><pos>;...`` string,
  empty when no PTM. Sortable, parquet-friendly, easy to filter on.
- ``has_ptm`` — boolean convenience flag.
- ``peptide_extended`` — ProForma 2.0-style string with PTM tags inline,
  e.g. ``LQPFPQPQ[Deamidated]LPY``. Suitable for PTM-aware model inputs.
"""

from __future__ import annotations

import re

#: Canonical standardized PTM type vocabulary shared across all Hitlist modalities (#1712).
CANONICAL_PTM_VALUES: frozenset[str] = frozenset(
    {
        "met_ox",
        "cys_carbamidomethyl",
        "cys_cysteinylation",
        "nterm_acetylation",
        "phospho_sty",
        "deamidation_nq",
        "pyro_glu",
        "tmt_label",
        "methylation",
        "citrullination",
        "silac_heavy",
        "other_ptm",
    }
)

# IEDB format: BARE + MOD1(POSITIONS) [+ MOD2(POSITIONS) ...].
# POSITIONS is one or more "<residue><digits>" separated by commas (with optional whitespace).
# Modification codes may be mixed-case (e.g. "NAc") or hyphenated (e.g. "D-AA", "HYL-GAL",
# "HYL-GLYC"), and bare sequences may include ambiguity/non-standard single-letter codes
# such as X/U/B/Z/O (#1883).
# Examples in the corpus:
#   "LQPFPQPQLPY + DEAM(Q8)"
#   "CLGGLLTMV + MCM(G3,G4,T7,M8)"
#   "EVLYLKPLAGVYRSLKKQLE + MCM(K6, P7)"
#   "GILGFVFTL + MCM(F7, A8 )"     # note trailing space inside parens
#   "ELAGIGILTV + OX(M5) + PHOS(S2)"  # multiple distinct PTM blocks (#1037)
#   "HQIYPVTQPLAPVHNPISV + NAc(S18)"  # mixed-case IEDB code (#1883)
#   "IVDQCCTSI + D-AA(C6)"            # hyphenated IEDB code (#1883)
_MOD_BLOCK_PATTERN = r"[A-Za-z][A-Za-z0-9-]*\([^)]+\)"
_PTM_RE = re.compile(
    rf"^(?P<bare>[A-Z]+)"
    rf"(?P<blocks>(?:\s*\+\s*{_MOD_BLOCK_PATTERN})+)\s*$"
)
_MOD_BLOCK_RE = re.compile(r"\+\s*(?P<mod>[A-Za-z][A-Za-z0-9-]*)\((?P<positions>[^)]+)\)")
_POS_RE = re.compile(r"([A-Z])\s*(\d+)")

# Mapping from IEDB short codes to ProForma 2.0 monomer names. ProForma
# uses Unimod / PSI-MOD names; for codes that don't have a clean PSI-MOD
# tag we keep the IEDB short code so the extended string still encodes
# the modification type. See https://www.psidev.info/proforma.
_PROFORMA_TAG: dict[str, str] = {
    "ABA": "ABA",
    "ACET": "Acetyl",
    "AIB": "AIB",
    "AMID": "Amidated",
    "BIOT": "Biotin",
    "CITR": "Citrullination",
    "CYSTL": "Cysteinyl",
    "D-AA": "D-AA",
    "DEAM": "Deamidated",
    "DEHY": "Dehydrated",
    "FORM": "Formyl",
    "GAL": "Hex",
    "GLUC": "Hex",
    "GLUT": "Glutathione",
    "GLYC": "Glycosyl",
    "HYL": "Hydroxyl",
    "HYL-GAL": "Hex-Hydroxyl",
    "HYL-GLYC": "Glycosyl-Hydroxyl",
    "HYLGLUCGAL": "Hex(2)Hydroxyl",
    "HYP": "Hydroxyproline",
    "IASA": "IASA",
    "INDIST": "Indistinguishable",
    "ISO": "Iso",
    "MCM": "MCM",
    "METH": "Methyl",
    "MULT": "Multiple",
    "MYRI": "Myristoyl",
    "NAC": "NAC",
    "NIT": "Nitro",
    "NLEU": "NLEU",
    "OTH": "Other",
    "OX": "Oxidation",
    "PALM": "Palmitoyl",
    "PHOS": "Phospho",
    "PYRE": "Pyro-glu",
    "RED": "Reduced",
    "SCM": "SCM",
    "SEC": "Selenocysteine",
    "SULF": "Sulfo",
    "UNK": "Unknown",
}


def parse_peptide_modifications(s: str) -> tuple[str, str, bool, str]:
    """Split an IEDB peptide string into bare sequence + modifications.

    Parameters
    ----------
    s
        Raw peptide string from IEDB's ``Epitope | Name`` column. May be
        a bare AA sequence (``"LQPFPQPQLPY"``) or carry one or more PTM
        annotations (``"LQPFPQPQLPY + DEAM(Q8)"`` or
        ``"ELAGIGILTV + OX(M5) + PHOS(S2)"``).

    Returns
    -------
    (bare, modifications, has_ptm, extended)
        - ``bare`` — bare AA sequence (no annotation). Equal to the
          input when no PTM is present, or when the annotation is
          unparseable (preserves information rather than dropping).
        - ``modifications`` — canonical ``MOD:<residue><pos>`` string,
          multi-position and multi-block modifications joined by ``;``.
          Empty string when no PTM.
        - ``has_ptm`` — ``True`` iff at least one PTM block was
          successfully parsed.
        - ``extended`` — ProForma string with PTM tags inline at each
          modified residue. Equal to ``bare`` when no PTM.
    """
    s = (s or "").strip()
    if not s:
        return "", "", False, ""
    if "+" not in s:
        return s, "", False, s
    m = _PTM_RE.match(s)
    if not m:
        # Unparseable PTM annotation — preserve the original string in
        # both bare and extended so we don't silently drop information.
        # Curators can grep these out via the "+" character.
        return s, "", False, s
    bare = m.group("bare")
    blocks = list(_MOD_BLOCK_RE.finditer(m.group("blocks")))
    if not blocks:
        return s, "", False, s

    canonical_parts: list[str] = []
    tags_by_idx: dict[int, list[str]] = {}
    for block in blocks:
        mod = block.group("mod").upper()
        positions = _POS_RE.findall(block.group("positions"))
        if not positions:
            return s, "", False, s
        tag = _PROFORMA_TAG.get(mod, mod)
        for residue, pos1_str in positions:
            canonical_parts.append(f"{mod}:{residue}{pos1_str}")
            idx = int(pos1_str) - 1
            # Defensive: only annotate if the residue at the claimed position
            # actually matches what IEDB said it should be.
            if 0 <= idx < len(bare) and bare[idx] == residue:
                tags_by_idx.setdefault(idx, []).append(tag)

    canonical = ";".join(canonical_parts)
    extended_chars = list(bare)
    for idx in sorted(tags_by_idx, reverse=True):
        inline = "".join(f"[{t}]" for t in tags_by_idx[idx])
        extended_chars[idx] = f"{extended_chars[idx]}{inline}"
    extended = "".join(extended_chars)
    return bare, canonical, True, extended


#: Explicit PTM provenance categories persisted on ``observations.parquet``.
#: Preserves the distinction between confirmed unmodified (``"none"``),
#: unreported / missing PTM status (``"unknown"``), and known PTM classes.
PTM_CATEGORY_VALUES: tuple[str, ...] = (
    "none",
    "unknown",
    "oxidation",
    "deamidation",
    "phosphorylation",
    "cysteinylation",
    "acetylation",
    "citrullination",
    "glycosylation",
    "methylation",
    "pyroglutamate",
    "carboxymethylation",
    "multiple",
    "other_ptm",
)

#: Explicit provenance explaining why ``is_potential_contaminant`` is set on an
#: MS observation row. Supplementary datasets in ``supplementary.yaml`` use
#: ``is_potential_contaminant=True`` to mark MS-observed peptides lacking a
#: NetMHCpan/MixMHCpred binder prediction (NOT biochemical keratin/trypsin
#: contaminants), so downstream models (e.g. Presto) can avoid circular
#: predictor-bias filtering.
CONTAMINANT_BASIS_VALUES: tuple[str, ...] = (
    "none",
    "predictor_unassigned_supplementary",
    "other_flagged_contaminant",
)

_MOD_CODE_TO_PTM_CATEGORY: dict[str, str] = {
    "OX": "oxidation",
    "DEAM": "deamidation",
    "PHOS": "phosphorylation",
    "CYSTL": "cysteinylation",
    "GLUT": "cysteinylation",
    "RED": "cysteinylation",
    "SCM": "cysteinylation",
    "ACET": "acetylation",
    "FORM": "acetylation",
    "CITR": "citrullination",
    "GLYC": "glycosylation",
    "GAL": "glycosylation",
    "GLUC": "glycosylation",
    "HYLGLUCGAL": "glycosylation",
    "METH": "methylation",
    "PYRE": "pyroglutamate",
    "MCM": "carboxymethylation",
    "MULT": "multiple",
}

_RAW_PTM_KEYWORD_MAP: tuple[tuple[str, str], ...] = (
    ("phospho", "phosphorylation"),
    ("oxidat", "oxidation"),
    ("deamid", "deamidation"),
    ("cysteinyl", "cysteinylation"),
    ("glutathion", "cysteinylation"),
    ("acetyl", "acetylation"),
    ("formyl", "acetylation"),
    ("citrullin", "citrullination"),
    ("glycosyl", "glycosylation"),
    ("hexnac", "glycosylation"),
    ("methyl", "methylation"),
    ("pyro-glu", "pyroglutamate"),
    ("pyroglu", "pyroglutamate"),
    ("carboxymethyl", "carboxymethylation"),
    ("carbamidomethyl", "carboxymethylation"),
)


def classify_ptm_category(
    has_ptm,
    peptide_modifications: str = "",
    peptide_modifications_raw: str = "",
) -> str:
    """Classify a peptide observation into an explicit :data:`PTM_CATEGORY_VALUES` bucket.

    Never collapses missing/NA ``has_ptm`` into ``"none"``: missing PTM status
    with no parsed modification string maps to ``"unknown"``.
    """
    import pandas as pd

    mod_str = "" if pd.isna(peptide_modifications) else str(peptide_modifications).strip()
    raw_str = "" if pd.isna(peptide_modifications_raw) else str(peptide_modifications_raw).strip()

    def _from_mod_strings() -> str:
        cats: set[str] = set()
        if mod_str:
            for item in mod_str.split(";"):
                tok = item.strip()
                if not tok:
                    continue
                code = tok.split(":", 1)[0].strip().upper()
                cats.add(_MOD_CODE_TO_PTM_CATEGORY.get(code, "other_ptm"))
        if not cats and raw_str:
            low = raw_str.lower()
            for kw, cat in _RAW_PTM_KEYWORD_MAP:
                if kw in low:
                    cats.add(cat)
        if not cats:
            return "other_ptm"
        if "multiple" in cats or len(cats) > 1:
            return "multiple"
        return next(iter(cats))

    if pd.isna(has_ptm):
        if mod_str or raw_str:
            return _from_mod_strings()
        return "unknown"
    if not bool(has_ptm):
        return "none"
    return _from_mod_strings()


#: Orthogonal PTM biological-vs-artifact disposition categories (#1038).
#: Complements ``PTM_CATEGORY_VALUES`` (chemical class) by distinguishing
#: likely sample-prep artifacts from biological/enzymatic modifications.
PTM_DISPOSITION_VALUES: tuple[str, ...] = (
    "unmodified",
    "prep_artifact_likely",
    "biological_enzymatic",
    "ambiguous_deamidation",
    "other",
    "unknown",
)

_PREP_ARTIFACT_MOD_CODES: frozenset[str] = frozenset(
    {"OX", "SCM", "MCM", "PYRE", "CYSTL", "GLUT", "RED"}
)
_BIOLOGICAL_ENZYMATIC_MOD_CODES: frozenset[str] = frozenset(
    {"PHOS", "CITR", "ACET", "FORM", "METH", "GLYC", "GAL", "GLUC", "HYP", "HYL", "HYLGLUCGAL"}
)


def classify_ptm_disposition(
    has_ptm,
    peptide_modifications: str = "",
    peptide_modifications_raw: str = "",
    *,
    deamidation_disposition: str = "not_applicable",
) -> str:
    """Classify a peptide observation into an orthogonal :data:`PTM_DISPOSITION_VALUES` bucket (#1038).

    Distinguishes unmodified peptides, likely prep artifacts (``OX:M``,
    ``SCM``/``MCM``, ``PYRE``, ``CYSTL``, chemical deamidation hotspots),
    biological/enzymatic PTMs (``PHOS``, ``CITR``, ``ACET``, ``METH``,
    ``GLYC``, ``HYP``, ``HYL``, ``ngly1_high_confidence``), ambiguous
    deamidations, other PTMs, and unknown PTM status.
    """
    import pandas as pd

    mod_str = "" if pd.isna(peptide_modifications) else str(peptide_modifications).strip()
    raw_str = "" if pd.isna(peptide_modifications_raw) else str(peptide_modifications_raw).strip()

    if pd.isna(has_ptm) and not mod_str and not raw_str:
        return "unknown"
    if not pd.isna(has_ptm) and not bool(has_ptm) and not mod_str:
        return "unmodified"

    codes: set[str] = set()
    if mod_str:
        for item in mod_str.split(";"):
            tok = item.strip()
            if tok:
                codes.add(tok.split(":", 1)[0].strip().upper())

    if codes & _BIOLOGICAL_ENZYMATIC_MOD_CODES:
        return "biological_enzymatic"
    if "DEAM" in codes:
        if deamidation_disposition == "ngly1_high_confidence":
            return "biological_enzymatic"
        if deamidation_disposition == "chemical_deamidation_hotspot":
            return "prep_artifact_likely"
        return "ambiguous_deamidation"
    if codes and codes <= _PREP_ARTIFACT_MOD_CODES:
        return "prep_artifact_likely"
    if not codes and raw_str:
        low = raw_str.lower()
        if any(
            kw in low for kw in ("phospho", "citrullin", "acetyl", "methyl", "glycosyl", "hydroxy")
        ):
            return "biological_enzymatic"
        if "deamid" in low:
            if deamidation_disposition == "ngly1_high_confidence":
                return "biological_enzymatic"
            if deamidation_disposition == "chemical_deamidation_hotspot":
                return "prep_artifact_likely"
            return "ambiguous_deamidation"
        if any(kw in low for kw in ("oxidat", "carbamidomethyl", "carboxymethyl", "pyro")):
            return "prep_artifact_likely"
    return "other"


def classify_contaminant_basis(
    is_potential_contaminant,
    *,
    source: str = "",
    supplementary_file: str = "",
) -> str:
    """Explain the provenance of ``is_potential_contaminant`` for an MS observation row."""
    import pandas as pd

    if pd.isna(is_potential_contaminant) or not bool(is_potential_contaminant):
        return "none"
    src = "" if pd.isna(source) else str(source).strip().lower()
    supp_file = "" if pd.isna(supplementary_file) else str(supplementary_file).strip()
    if src == "supplement" or bool(supp_file):
        return "predictor_unassigned_supplementary"
    return "other_flagged_contaminant"


def annotate_ptm_and_contaminant_provenance(obs):
    """Attach dictionary-encoded ``ptm_category`` and ``contaminant_basis`` to ``obs``.

    Deduplicates unique input tuples before classification so annotating the
    full 6M+ row corpus runs in under a second with minimal memory.
    """
    import pandas as pd

    out = obs.copy()
    if out.empty:
        out["ptm_category"] = pd.Categorical([], categories=list(PTM_CATEGORY_VALUES))
        out["contaminant_basis"] = pd.Categorical([], categories=list(CONTAMINANT_BASIS_VALUES))
        return out

    # --- ptm_category ---
    if "has_ptm" in out.columns:
        has_ptm_raw = out["has_ptm"].astype("boolean")
        has_ptm_key = has_ptm_raw.map({True: "1", False: "0"}).astype("string").fillna("?")
    else:
        has_ptm_key = pd.Series("?", index=out.index, dtype="string")
    mods_s = (
        out["peptide_modifications"].astype("string").fillna("").str.strip()
        if "peptide_modifications" in out.columns
        else pd.Series("", index=out.index, dtype="string")
    )
    raw_mods_s = (
        out["peptide_modifications_raw"].astype("string").fillna("").str.strip()
        if "peptide_modifications_raw" in out.columns
        else pd.Series("", index=out.index, dtype="string")
    )
    ptm_work = pd.DataFrame({"k": has_ptm_key, "m": mods_s, "r": raw_mods_s})
    ptm_uniq = ptm_work.drop_duplicates().copy()
    ptm_vals = []
    for k_v, m_v, r_v in ptm_uniq.itertuples(index=False, name=None):
        hp = pd.NA if k_v == "?" else (k_v == "1")
        ptm_vals.append(classify_ptm_category(hp, m_v, r_v))
    ptm_uniq["_ptm_cat"] = ptm_vals
    ptm_mapped = ptm_work.merge(ptm_uniq, on=["k", "m", "r"], how="left")["_ptm_cat"]
    out["ptm_category"] = pd.Categorical(
        ptm_mapped.to_numpy(), categories=list(PTM_CATEGORY_VALUES)
    )

    # --- contaminant_basis ---
    if "is_potential_contaminant" in out.columns:
        cont_key = (
            out["is_potential_contaminant"]
            .astype("boolean")
            .fillna(False)
            .map({True: "1", False: "0"})
            .astype("string")
        )
    else:
        cont_key = pd.Series("0", index=out.index, dtype="string")
    src_s = (
        out["source"].astype("string").fillna("").str.strip()
        if "source" in out.columns
        else pd.Series("", index=out.index, dtype="string")
    )
    sfile_s = (
        out["supplementary_file"].astype("string").fillna("").str.strip()
        if "supplementary_file" in out.columns
        else pd.Series("", index=out.index, dtype="string")
    )
    cont_work = pd.DataFrame({"c": cont_key, "s": src_s, "f": sfile_s})
    cont_uniq = cont_work.drop_duplicates().copy()
    cont_vals = [
        classify_contaminant_basis(c_v == "1", source=s_v, supplementary_file=f_v)
        for c_v, s_v, f_v in cont_uniq.itertuples(index=False, name=None)
    ]
    cont_uniq["_cont_basis"] = cont_vals
    cont_mapped = cont_work.merge(cont_uniq, on=["c", "s", "f"], how="left")["_cont_basis"]
    out["contaminant_basis"] = pd.Categorical(
        cont_mapped.to_numpy(), categories=list(CONTAMINANT_BASIS_VALUES)
    )
    return out


# ---------------------------------------------------------------------------
# Unified multi-engine PTM parser & canonical ProForma 2.0 normalizer (#1712)
# ---------------------------------------------------------------------------

_UNIMOD_PTM_MAP: dict[int, str] = {
    1: "nterm_acetylation",
    4: "cys_carbamidomethyl",
    7: "deamidation_nq",
    21: "phospho_sty",
    27: "pyro_glu",
    28: "pyro_glu",
    34: "methylation",
    35: "met_ox",
    36: "methylation",
    37: "methylation",
    214: "tmt_label",
    259: "silac_heavy",
    267: "silac_heavy",
    312: "cys_cysteinylation",
    737: "tmt_label",
    2016: "tmt_label",
}
_CANONICAL_TO_PROFORMA_TAG: dict[str, str] = {
    "nterm_acetylation": "Acetyl",
    "met_ox": "Oxidation",
    "cys_carbamidomethyl": "Carbamidomethyl",
    "cys_cysteinylation": "Cysteinyl",
    "phospho_sty": "Phospho",
    "deamidation_nq": "Deamidated",
    "pyro_glu": "Pyro-glu",
    "citrullination": "Citrullination",
    "methylation": "Methyl",
    "tmt_label": "TMT6plex",
    "silac_heavy": "Label:Heavy",
    "other_ptm": "Other",
}
_IEDB_CODE_TO_CANONICAL_PTM: dict[str, str] = {
    "OX": "met_ox",
    "PHOS": "phospho_sty",
    "DEAM": "deamidation_nq",
    "CYSTL": "cys_cysteinylation",
    "PYRE": "pyro_glu",
    "CITR": "citrullination",
    "METH": "methylation",
    "ACET": "nterm_acetylation",
}
_HEAVY_ISOTOPE_MASS_BY_RES: dict[str, frozenset[int]] = {
    "G": frozenset({3}),
    "A": frozenset({4}),
    "V": frozenset({6}),
    "P": frozenset({6}),
    "M": frozenset({6}),
    "L": frozenset({7}),
    "I": frozenset({7}),
    "K": frozenset({8}),
    "R": frozenset({10}),
    "F": frozenset({10}),
    "Y": frozenset({10}),
}

_UNIMOD_RE = re.compile(r"unimod\s*:\s*(\d+)", re.IGNORECASE)
_FLOAT_DELTA_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$")
_FRAGPIPE_MOD_RE = re.compile(r"^(?:(N-term)\(([^)]+)\)|(\d+)([A-Z])\(([^)]+)\))$", re.IGNORECASE)
_POS_PAREN_MOD_RE = re.compile(r"^([A-Z])(\d+)\(([^)]+)\)$")
_AT_POS_MOD_RE = re.compile(r"^(.+)@(\d+)$")
_PD_MOD_RE = re.compile(r"^(?:(?:\d+x\s*)([^[\]]+?)\s+|(\d+x[^[\]]+?))\[([^\]]+)\]$", re.IGNORECASE)
_METHYL_WORD_RE = re.compile(r"\b(?:mono|di|tri)?methyl(?:ation|ated)?\b", re.IGNORECASE)
_INLINE_MOD_SEQ_RE = re.compile(r"^(?:[A-Z_a-z]|\([^)]+\)|\[[^\]]+\]|\*)+$")
_INLINE_TOKEN_RE = re.compile(r"\(([^)]+)\)|\[([^\]]+)\]|([A-Za-z])(\*)?")
_CAM_SITE_RE = re.compile(r"^CAM\(([A-Z])(\d+)\)$", re.IGNORECASE)
_PEAKS_FLANK_RE = re.compile(r"^[A-Z-]\.(.+)\.[A-Z-]$")
_LEGACY_NTERM_SITE_RE = re.compile(r"^(?:Nterm|N-term):([A-Za-z0-9_:>+.-]+)$", re.IGNORECASE)
_LEGACY_CTERM_SITE_RE = re.compile(r"^(?:Cterm|C-term):([A-Za-z0-9_:>+.-]+)$", re.IGNORECASE)
_LEGACY_RES_SITE_RE = re.compile(r"^([A-Z])(\d+):([A-Za-z0-9_:>+.-]+)$")
_IEDB_MOD_SITE_RE = re.compile(r"^([A-Z][A-Z0-9-]*):([A-Z])(\d+)$")
_PROFORMA_UNLOC_RE = re.compile(r"^((?:\[[^\]]+\])+)\?(.+)$")
_PROFORMA_NTERM_RE = re.compile(r"^((?:\[[^\]]+\])+)-(.+)$")
_PROFORMA_CTERM_RE = re.compile(r"^(.+)-((?:\[[^\]]+\])+)$")
_BRACKET_TAG_RE = re.compile(r"\[([^\]]+)\]")
_CLEAN_TAG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9:._+>-]*$")


def _split_outside_brackets(text: str) -> list[str]:
    """Split *text* on ``;`` or ``,`` only outside square brackets ``[...]``."""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in text:
        if ch == "[":
            depth += 1
            buf.append(ch)
        elif ch == "]":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch in ";," and depth == 0:
            tok = "".join(buf).strip()
            if tok:
                parts.append(tok)
            buf = []
        else:
            buf.append(ch)
    tok = "".join(buf).strip()
    if tok:
        parts.append(tok)
    return parts


def _classify_ptm_descriptor(
    token: str, residue: str = "", *, is_nterm: bool = False
) -> str | None:
    """Classify one PTM descriptor, UniMod ID, or numeric mass shift into canonical vocabulary."""
    text = token.strip()
    if not text:
        return None
    low = text.lower()
    if low in {"unmodified", "none", "na", "n/a", "hydrogen", "-"}:
        return None

    # Exact canonical or legacy Hitlist token shortcuts
    if low in CANONICAL_PTM_VALUES:
        return low
    if low in {"oxidation_m", "met_ox"}:
        return "met_ox"
    if low in {"label:heavy", "heavy"}:
        return "silac_heavy"

    m_um = _UNIMOD_RE.search(text)
    if m_um:
        return _UNIMOD_PTM_MAP.get(int(m_um.group(1)), "other_ptm")

    if _FLOAT_DELTA_RE.match(text):
        dm = float(text)
        res_u = residue.upper()
        if 15.5 <= dm <= 16.5 and res_u in {"M", ""}:
            return "met_ox"
        if 56.8 <= dm <= 57.3 and res_u in {"C", ""}:
            return "cys_carbamidomethyl"
        if 118.8 <= dm <= 119.3 and res_u in {"C", ""}:
            return "cys_cysteinylation"
        if 41.8 <= dm <= 42.025 and (is_nterm or res_u == ""):
            return "nterm_acetylation"
        if 79.8 <= dm <= 80.2 and res_u in {"S", "T", "Y", ""}:
            return "phospho_sty"
        if 0.95 <= dm <= 1.05:
            if res_u == "R":
                return "citrullination"
            if res_u in {"N", "Q", ""}:
                return "deamidation_nq"
        if -18.2 <= dm <= -16.8:
            return "pyro_glu"
        if (228.8 <= dm <= 230.0) or (304.0 <= dm <= 305.0):
            return "tmt_label"
        if (13.9 <= dm <= 14.2) or (27.9 <= dm <= 28.2) or (42.03 <= dm <= 42.1):
            return "methylation"
        if (
            res_u in _HEAVY_ISOTOPE_MASS_BY_RES
            and abs(dm - round(dm)) < 0.05
            and round(dm) in _HEAVY_ISOTOPE_MASS_BY_RES[res_u]
        ):
            return "silac_heavy"
        return "other_ptm"

    # Ordered keyword matching: carbamidomethyl/carboxymethyl MUST precede methylation.
    if "carbamidomethyl" in low or "carboxyamidomethyl" in low:
        return "cys_carbamidomethyl"
    if "carboxymethyl" in low:
        return "other_ptm"
    if "cysteinyl" in low:
        return "cys_cysteinylation"
    if "pyro-glu" in low or "pyro_glu" in low or "pyroglu" in low or "pyroglutam" in low:
        return "pyro_glu"
    if "deamid" in low:
        return "deamidation_nq"
    if "phospho" in low:
        return "phospho_sty"
    if "tmt" in low or "itraq" in low:
        return "tmt_label"
    if "citrullin" in low or "deiminat" in low:
        return "citrullination"
    if "silac" in low or "label:13c" in low or "label:15n" in low or "13c(6)" in low:
        return "silac_heavy"
    if "acetyl" in low:
        if is_nterm or "n-term" in low or "nterm" in low or residue.upper() in {"", "NTERM"}:
            return "nterm_acetylation"
        return "other_ptm"
    if "oxid" in low:
        return "met_ox" if residue.upper() in {"M", ""} else "other_ptm"
    if _METHYL_WORD_RE.search(low):
        return "methylation"
    return "other_ptm"


def _proforma_tag_for(
    ptm: str,
    *,
    raw_token: str = "",
    residue: str = "",
) -> str:
    """Resolve the canonical ProForma 2.0 bracket tag for a classified PTM."""
    res_u = residue.upper()
    if ptm == "pyro_glu":
        if res_u == "Q":
            return "Gln->pyro-Glu"
        if res_u == "E":
            return "Glu->pyro-Glu"
        return "Pyro-glu"
    if ptm != "other_ptm":
        return _CANONICAL_TO_PROFORMA_TAG[ptm]
    tok = raw_token.strip()
    if not tok:
        return "Other"
    up = tok.upper()
    if up in _PROFORMA_TAG:
        return _PROFORMA_TAG[up]
    low = tok.lower()
    if "acetyl" in low:
        return "Acetyl"
    if "carboxymethyl" in low:
        return "Carboxymethyl"
    if "trioxid" in low or "cysteic" in low:
        return "Trioxidation"
    if "dioxid" in low or "sulfin" in low:
        return "Dioxidation"
    if "oxid" in low:
        return "Oxidation"
    if _CLEAN_TAG_RE.match(tok) and low != "other_ptm":
        return tok
    return "Other"


def _parse_inline_modified_sequence(
    mod_seq: str,
    summary_hint: str = "",
) -> tuple[set[str], set[str], set[str], dict[int, set[str]]]:
    """Extract canonical PTM types, N-term/C-term ProForma tags, and 1-based residue tags."""
    ptms: set[str] = set()
    nterm_tags: set[str] = set()
    cterm_tags: set[str] = set()
    pos_tags: dict[int, set[str]] = {}
    seq_s = mod_seq.strip().strip("_")
    if not seq_s:
        return ptms, nterm_tags, cterm_tags, pos_tags

    # Handle explicit ProForma 2.0 N-terminal prefix "[Acetyl]-PEPTIDE"
    m_nt = _PROFORMA_NTERM_RE.match(seq_s)
    if m_nt:
        for tag in _BRACKET_TAG_RE.findall(m_nt.group(1)):
            ptm = _classify_ptm_descriptor(tag, is_nterm=True)
            if ptm:
                ptms.add(ptm)
                nterm_tags.add(_proforma_tag_for(ptm, raw_token=tag))
        seq_s = m_nt.group(2).strip()

    # Handle explicit ProForma 2.0 C-terminal suffix "PEPTIDE-[Amidated]"
    m_ct = _PROFORMA_CTERM_RE.match(seq_s)
    if m_ct:
        for tag in _BRACKET_TAG_RE.findall(m_ct.group(2)):
            ptm = _classify_ptm_descriptor(tag)
            if ptm:
                ptms.add(ptm)
                cterm_tags.add(_proforma_tag_for(ptm, raw_token=tag))
        seq_s = m_ct.group(1).strip()

    hint_low = summary_hint.lower()
    lower_c_ptm = (
        "cys_cysteinylation"
        if ("cysteinyl" in hint_low and "c:carbamidomethyl" not in hint_low)
        else "cys_carbamidomethyl"
    )
    has_phospho_hint = "phospho" in hint_low

    pos = 0
    last_aa = ""
    for m in _INLINE_TOKEN_RE.finditer(seq_s):
        p_mod, b_mod, aa, star = m.groups()
        if p_mod is not None:
            is_nt = pos == 0
            res_c = "" if is_nt else last_aa
            # PEAKS 12.5 writes N-terminal acetylation after residue 1 as "A(+42.01)...".
            if (
                not is_nt
                and pos == 1
                and _FLOAT_DELTA_RE.match(p_mod.strip())
                and 41.8 <= float(p_mod.strip()) <= 42.025
                and ("n-term" in hint_low or res_c != "K")
            ):
                is_nt = True
                res_c = ""
            ptm = _classify_ptm_descriptor(p_mod, residue=res_c, is_nterm=is_nt)
            if ptm:
                ptms.add(ptm)
                tag = _proforma_tag_for(ptm, raw_token=p_mod, residue=res_c)
                if is_nt:
                    nterm_tags.add(tag)
                else:
                    pos_tags.setdefault(pos, set()).add(tag)
        elif b_mod is not None:
            b_clean = b_mod.strip()
            # Stopfer 2020 hipMHC bracketed phosphoresidue syntax: RVA[S]PTSGVK
            if len(b_clean) == 1 and b_clean in {"S", "T", "Y"}:
                pos += 1
                last_aa = b_clean
                ptms.add("phospho_sty")
                pos_tags.setdefault(pos, set()).add("Phospho")
            else:
                is_nt = pos == 0 or (pos == 1 and "n-term" in b_clean.lower())
                res_c = "" if is_nt else last_aa
                ptm = _classify_ptm_descriptor(b_clean, residue=res_c, is_nterm=is_nt)
                if ptm:
                    ptms.add(ptm)
                    tag = _proforma_tag_for(ptm, raw_token=b_clean, residue=res_c)
                    if is_nt:
                        nterm_tags.add(tag)
                    else:
                        pos_tags.setdefault(pos, set()).add(tag)
        elif aa is not None:
            pos += 1
            last_aa = aa.upper()
            if star:
                hint_ptm = _classify_ptm_descriptor(summary_hint, residue=last_aa)
                if hint_ptm:
                    ptms.add(hint_ptm)
                    pos_tags.setdefault(pos, set()).add(
                        _proforma_tag_for(hint_ptm, raw_token=summary_hint, residue=last_aa)
                    )
            elif aa.islower():
                if aa == "m":
                    ptms.add("met_ox")
                    pos_tags.setdefault(pos, set()).add("Oxidation")
                elif aa == "q":
                    ptms.add("pyro_glu")
                    pos_tags.setdefault(pos, set()).add("Gln->pyro-Glu")
                elif aa == "n":
                    ptms.add("deamidation_nq")
                    pos_tags.setdefault(pos, set()).add("Deamidated")
                elif aa == "c":
                    ptms.add(lower_c_ptm)
                    pos_tags.setdefault(pos, set()).add(_CANONICAL_TO_PROFORMA_TAG[lower_c_ptm])
                elif aa in {"s", "t", "y"} and has_phospho_hint:
                    ptms.add("phospho_sty")
                    pos_tags.setdefault(pos, set()).add("Phospho")
    return ptms, nterm_tags, cterm_tags, pos_tags


def _render_proforma(
    pep_u: str,
    *,
    unlocalized_tags: set[str],
    nterm_tags: set[str],
    cterm_tags: set[str],
    pos_tags: dict[int, set[str]],
) -> str:
    """Render a deterministic canonical HUPO-PSI ProForma 2.0 string."""
    if not pep_u:
        return ""
    unloc_prefix = (
        "".join(f"[{t}]" for t in sorted(unlocalized_tags)) + "?" if unlocalized_tags else ""
    )
    nt_prefix = "".join(f"[{t}]" for t in sorted(nterm_tags)) + "-" if nterm_tags else ""
    ct_suffix = "-" + "".join(f"[{t}]" for t in sorted(cterm_tags)) if cterm_tags else ""
    chars: list[str] = []
    for idx, ch in enumerate(pep_u, start=1):
        tags = pos_tags.get(idx)
        if tags:
            chars.append(ch + "".join(f"[{t}]" for t in sorted(tags)))
        else:
            chars.append(ch)
    return f"{unloc_prefix}{nt_prefix}{''.join(chars)}{ct_suffix}"


def normalize_peptide_ptms(peptide: str, raw_mod: str = "") -> tuple[str, str, bool | None]:
    """Parse heterogeneous PTM notations into canonical vocabulary + ProForma 2.0.

    Accepts ProForma 2.0 (idempotent), IEDB inline (``PEPTIDE + DEAM(Q8)``) and
    ``MOD:Rpos`` tokens (``DEAM:Q8;OX:M5``), legacy Hitlist 1-based site tokens
    (``Nterm:acetyl``, ``M9:oxidation_m``, ``S2:phospho_sty``), MaxQuant, FragPipe,
    DIA-NN, PEAKS, Proteome Discoverer, Spectrum Mill, and Stopfer bracketed formats.

    Returns ``(peptide_modifications, peptide_proforma, has_ptm)``:
    - ``peptide_modifications``: sorted semicolon-delimited :data:`CANONICAL_PTM_VALUES`
      tokens (empty string when unmodified or inapplicable).
    - ``peptide_proforma``: canonical ProForma 2.0 string (bare uppercase peptide when
      unmodified; empty string when ``peptide`` is empty).
    - ``has_ptm``: ``True`` when modified, ``False`` when confirmed unmodified, ``None``
      when both ``peptide`` and ``raw_mod`` are empty (e.g. protein-group rows).
    """
    pep_raw = str(peptide or "").strip()
    raw_s = str(raw_mod or "").strip()

    # Handle IEDB inline "BARE + MOD(Rpos)" embedded directly in peptide
    if "+" in pep_raw and not raw_s:
        bare_iedb, mod_iedb, has_iedb, _ = parse_peptide_modifications(pep_raw)
        if has_iedb:
            pep_raw = bare_iedb
            raw_s = mod_iedb

    pep_u = pep_raw.upper()
    if not raw_s or raw_s.lower() in {"unmodified", "none", "na", "n/a", "-"}:
        if not pep_u:
            return "", "", None
        return "", pep_u, False

    ptms: set[str] = set()
    localized_ptms: set[str] = set()
    nterm_tags: set[str] = set()
    cterm_tags: set[str] = set()
    pos_tags: dict[int, set[str]] = {}
    unlocalized_by_ptm: dict[str, set[str]] = {}

    def _add_localized(
        ptm: str,
        *,
        tag: str,
        pos: int | None = None,
        is_nterm: bool = False,
        is_cterm: bool = False,
    ) -> None:
        ptms.add(ptm)
        localized_ptms.add(ptm)
        if is_nterm:
            nterm_tags.add(tag)
        elif is_cterm:
            cterm_tags.add(tag)
        elif pos is not None and (not pep_u or 1 <= pos <= len(pep_u)):
            pos_tags.setdefault(pos, set()).add(tag)

    def _add_unlocalized(ptm: str, *, tag: str) -> None:
        ptms.add(ptm)
        unlocalized_by_ptm.setdefault(ptm, set()).add(tag)

    # 0. Fast-path exact ProForma 2.0 input (unlocalized prefix and/or N-term prefix)
    proforma_body = raw_s
    m_unloc = _PROFORMA_UNLOC_RE.match(proforma_body)
    if m_unloc:
        for tag in _BRACKET_TAG_RE.findall(m_unloc.group(1)):
            ptm = _classify_ptm_descriptor(tag)
            if ptm:
                _add_unlocalized(ptm, tag=_proforma_tag_for(ptm, raw_token=tag))
        proforma_body = m_unloc.group(2).strip()
        if proforma_body.upper() == pep_u and "[" not in proforma_body and "-" not in proforma_body:
            raw_s = ""
        else:
            raw_s = proforma_body

    # 1. Split optional pipe-delimited "<summary> | <modified_sequence>"
    summary_part = raw_s
    inline_seq = ""
    if "|" in raw_s:
        left, right = raw_s.split("|", 1)
        summary_part = left.strip()
        inline_seq = right.strip()
    elif ":" in raw_s and not re.match(r"^[A-Za-z0-9_-]+:", raw_s):
        # e.g. "Oxidation(M): M*ALSTYYAL" — never split inside "[Label:Heavy]" or "(UniMod:28)"
        left, right = raw_s.split(":", 1)
        if (
            left.count("[") == left.count("]")
            and left.count("(") == left.count(")")
            and ("*" in right or "(" in right or "[" in right)
        ):
            summary_part = left.strip()
            inline_seq = right.strip()

    if inline_seq:
        s_ptms, s_nt, s_ct, s_pos = _parse_inline_modified_sequence(
            inline_seq, summary_hint=summary_part
        )
        ptms.update(s_ptms)
        localized_ptms.update(s_ptms)
        nterm_tags.update(s_nt)
        cterm_tags.update(s_ct)
        for p_idx, tags in s_pos.items():
            if not pep_u or 1 <= p_idx <= len(pep_u):
                pos_tags.setdefault(p_idx, set()).update(tags)

    # 2. Parse each semicolon/comma-separated token
    raw_tokens = _split_outside_brackets(summary_part) if summary_part else []
    for tok in raw_tokens:
        # ProForma 2.0 N-term / C-term + inline sequence: "[Acetyl]-DAHKSEVAM[Oxidation]RFK-[Amidated]"
        if _PROFORMA_NTERM_RE.match(tok) or _PROFORMA_CTERM_RE.match(tok):
            s_ptms, s_nt, s_ct, s_pos = _parse_inline_modified_sequence(
                tok, summary_hint=summary_part
            )
            ptms.update(s_ptms)
            localized_ptms.update(s_ptms)
            nterm_tags.update(s_nt)
            cterm_tags.update(s_ct)
            for p_idx, tags in s_pos.items():
                if not pep_u or 1 <= p_idx <= len(pep_u):
                    pos_tags.setdefault(p_idx, set()).update(tags)
            continue

        # Legacy Hitlist N-term / C-term site tokens: "Nterm:acetyl", "Cterm:amidated"
        m_lnt = _LEGACY_NTERM_SITE_RE.match(tok)
        if m_lnt:
            desc = m_lnt.group(1)
            ptm = _classify_ptm_descriptor(desc, is_nterm=True)
            if ptm:
                _add_localized(ptm, tag=_proforma_tag_for(ptm, raw_token=desc), is_nterm=True)
            continue

        m_lct = _LEGACY_CTERM_SITE_RE.match(tok)
        if m_lct:
            desc = m_lct.group(1)
            ptm = _classify_ptm_descriptor(desc)
            if ptm:
                tag = (
                    "Amidated" if "amid" in desc.lower() else _proforma_tag_for(ptm, raw_token=desc)
                )
                _add_localized(ptm, tag=tag, is_cterm=True)
            continue

        # Legacy Hitlist 1-based residue site token: "M9:oxidation_m", "S2:phospho_sty"
        m_lrs = _LEGACY_RES_SITE_RE.match(tok)
        if m_lrs:
            res_c, pos_i, desc = m_lrs.group(1).upper(), int(m_lrs.group(2)), m_lrs.group(3)
            ptm = _classify_ptm_descriptor(desc, residue=res_c)
            if ptm:
                _add_localized(
                    ptm,
                    tag=_proforma_tag_for(ptm, raw_token=desc, residue=res_c),
                    pos=pos_i,
                )
            continue

        # IEDB canonical MOD:Rpos token: "DEAM:Q8", "OX:M5", "PHOS:S2", "AMID:Y9"
        m_iedb = _IEDB_MOD_SITE_RE.match(tok)
        if m_iedb:
            code, res_c, pos_i = (
                m_iedb.group(1).upper(),
                m_iedb.group(2).upper(),
                int(m_iedb.group(3)),
            )
            if code == "OX":
                ptm = "met_ox" if res_c == "M" else "other_ptm"
            elif code == "ACET":
                ptm = "other_ptm"
            else:
                ptm = _IEDB_CODE_TO_CANONICAL_PTM.get(code, "other_ptm")
            tag = _proforma_tag_for(ptm, raw_token=code, residue=res_c)
            if code == "AMID" and pep_u and pos_i == len(pep_u) and pep_u[-1] == res_c:
                _add_localized(ptm, tag="Amidated", is_cterm=True)
            elif not pep_u or (1 <= pos_i <= len(pep_u) and pep_u[pos_i - 1] == res_c):
                _add_localized(ptm, tag=tag, pos=pos_i)
            else:
                _add_unlocalized(ptm, tag=tag)
            continue

        # FragPipe Assigned Modifications: "9M(15.9949)", "N-term(42.0106)"
        m_fp = _FRAGPIPE_MOD_RE.match(tok)
        if m_fp:
            if m_fp.group(1):
                desc = m_fp.group(2)
                ptm = _classify_ptm_descriptor(desc, is_nterm=True)
                if ptm:
                    _add_localized(ptm, tag=_proforma_tag_for(ptm, raw_token=desc), is_nterm=True)
            else:
                pos_i = int(m_fp.group(3))
                res_c = m_fp.group(4).upper()
                desc = m_fp.group(5)
                ptm = _classify_ptm_descriptor(desc, residue=res_c)
                if ptm:
                    _add_localized(
                        ptm,
                        tag=_proforma_tag_for(ptm, raw_token=desc, residue=res_c),
                        pos=pos_i,
                    )
            continue

        # MaxQuant/FragPipe positional form: "M9(Oxidation)", "C4(Cysteinyl_variable)"
        m_pp = _POS_PAREN_MOD_RE.match(tok)
        if m_pp:
            res_c = m_pp.group(1).upper()
            pos_i = int(m_pp.group(2))
            desc = m_pp.group(3)
            ptm = _classify_ptm_descriptor(desc, residue=res_c)
            if ptm:
                _add_localized(
                    ptm,
                    tag=_proforma_tag_for(ptm, raw_token=desc, residue=res_c),
                    pos=pos_i,
                )
            continue

        # "@pos" positional form: "Oxidation@3", "Acetyl@0", "Gln->pyro-Glu@0"
        m_at = _AT_POS_MOD_RE.match(tok)
        if m_at:
            desc = m_at.group(1).strip()
            pos_i = int(m_at.group(2))
            is_nt = pos_i == 0
            res_c = pep_u[pos_i - 1] if (1 <= pos_i <= len(pep_u)) else ""
            ptm = _classify_ptm_descriptor(desc, residue=res_c, is_nterm=is_nt)
            if ptm:
                if is_nt:
                    if ptm == "pyro_glu" and pep_u[:1] in {"Q", "E"}:
                        _add_localized(
                            ptm,
                            tag=_proforma_tag_for(ptm, raw_token=desc, residue=pep_u[0]),
                            pos=1,
                        )
                    else:
                        _add_localized(
                            ptm, tag=_proforma_tag_for(ptm, raw_token=desc), is_nterm=True
                        )
                elif res_c:
                    _add_localized(
                        ptm,
                        tag=_proforma_tag_for(ptm, raw_token=desc, residue=res_c),
                        pos=pos_i,
                    )
                else:
                    _add_unlocalized(ptm, tag=_proforma_tag_for(ptm, raw_token=desc))
            continue

        # Proteome Discoverer form: "1xTMT6plex [N-Term]", "2xTMT6plex [K1; K9]", "1xOxidation [M2]"
        m_pd = _PD_MOD_RE.match(tok)
        if m_pd:
            desc = (m_pd.group(1) or m_pd.group(2) or "").strip()
            loc_parts = [p.strip() for p in re.split(r"[;,]", m_pd.group(3)) if p.strip()]
            for loc in loc_parts:
                is_nt = loc.lower().replace("-", "") == "nterm"
                m_loc = re.match(r"^([A-Z])(\d+)$", loc.upper())
                res_c = m_loc.group(1) if m_loc else ""
                ptm = _classify_ptm_descriptor(desc, residue=res_c, is_nterm=is_nt)
                if ptm:
                    if is_nt:
                        _add_localized(
                            ptm, tag=_proforma_tag_for(ptm, raw_token=desc), is_nterm=True
                        )
                    elif m_loc:
                        _add_localized(
                            ptm,
                            tag=_proforma_tag_for(ptm, raw_token=desc, residue=res_c),
                            pos=int(m_loc.group(2)),
                        )
                    else:
                        _add_unlocalized(ptm, tag=_proforma_tag_for(ptm, raw_token=desc))
            continue

        # Shorthand carbamidomethyl site token: "CAM(C1)"
        m_cam = _CAM_SITE_RE.match(tok)
        if m_cam:
            _add_localized("cys_carbamidomethyl", tag="Carbamidomethyl", pos=int(m_cam.group(2)))
            continue

        # Bare inline modified sequence token (has parens/brackets around mods inside AA seq,
        # optionally flanked by PEAKS "X.<seq>.X", never English words like "Oxidation(M)")
        cand_tok = tok
        m_flank = _PEAKS_FLANK_RE.match(cand_tok)
        if m_flank:
            cand_tok = m_flank.group(1)
        stripped_tok = re.sub(r"\([^)]*\)|\[[^\]]*\]", "", cand_tok)
        stripped_alpha = re.sub(r"[^A-Za-z]", "", stripped_tok)
        if (
            ("(" in cand_tok or "[" in cand_tok)
            and _INLINE_MOD_SEQ_RE.match(cand_tok)
            and not re.search(r"[a-z]{3}", stripped_tok)
            and (len(stripped_alpha) >= 5 or (bool(pep_u) and stripped_alpha.upper() == pep_u))
        ):
            s_ptms, s_nt, s_ct, s_pos = _parse_inline_modified_sequence(
                cand_tok, summary_hint=summary_part
            )
            ptms.update(s_ptms)
            localized_ptms.update(s_ptms)
            nterm_tags.update(s_nt)
            cterm_tags.update(s_ct)
            for p_idx, tags in s_pos.items():
                if not pep_u or 1 <= p_idx <= len(pep_u):
                    pos_tags.setdefault(p_idx, set()).update(tags)
            continue

        # Spectrum Mill "C:Carbamidomethylation" / "m:Oxidized methionine" / PEAKS summary
        sm_prefix = re.match(r"^([A-Za-z]):\s*(.+)$", tok)
        if sm_prefix:
            res_tok, desc = sm_prefix.group(1), sm_prefix.group(2).strip()
            ptm = _classify_ptm_descriptor(desc, residue=res_tok.upper())
            if ptm:
                # Fixed uppercase C:Carbamidomethylation applies to every C in the peptide
                if res_tok == "C" and ptm == "cys_carbamidomethyl" and pep_u:
                    matched_c = False
                    for idx_c, ch in enumerate(pep_u, start=1):
                        if ch == "C":
                            _add_localized(ptm, tag="Carbamidomethyl", pos=idx_c)
                            matched_c = True
                    if not matched_c:
                        _add_unlocalized(ptm, tag="Carbamidomethyl")
                else:
                    _add_unlocalized(
                        ptm, tag=_proforma_tag_for(ptm, raw_token=desc, residue=res_tok.upper())
                    )
            continue

        # Summary token: "Oxidation (M)", "2 Oxidation (M)", "Acetylation (N-term)", "Pyro-glu from Q"
        cleaned = re.sub(r"^\d+\s+", "", tok).strip()
        is_nt_desc = "n-term" in cleaned.lower() or "nterm" in cleaned.lower()
        ptm = _classify_ptm_descriptor(cleaned, is_nterm=is_nt_desc)
        if ptm:
            if ptm == "nterm_acetylation":
                _add_localized(ptm, tag="Acetyl", is_nterm=True)
            elif ptm == "pyro_glu" and pep_u[:1] in {"Q", "E"} and "pyro_glu" not in localized_ptms:
                _add_localized(
                    ptm,
                    tag=_proforma_tag_for(ptm, raw_token=cleaned, residue=pep_u[0]),
                    pos=1,
                )
            else:
                _add_unlocalized(ptm, tag=_proforma_tag_for(ptm, raw_token=cleaned))

    if not ptms:
        ptms.add("other_ptm")
        unlocalized_by_ptm.setdefault("other_ptm", set()).add("Other")

    # Drop unlocalized tags for PTM types already localized on this peptide
    final_unloc: set[str] = set()
    for ptm_k, tags in unlocalized_by_ptm.items():
        if ptm_k not in localized_ptms:
            final_unloc.update(tags)

    ordered_ptms = ";".join(sorted(ptms))
    proforma = _render_proforma(
        pep_u,
        unlocalized_tags=final_unloc,
        nterm_tags=nterm_tags,
        cterm_tags=cterm_tags,
        pos_tags=pos_tags,
    )
    return ordered_ptms, proforma, True


def to_canonical_proforma(peptide: str, raw_mod: str = "") -> str:
    """Return the single canonical ProForma 2.0 string for any Hitlist peptide + PTM annotation."""
    _, proforma, _ = normalize_peptide_ptms(peptide, raw_mod)
    return proforma
