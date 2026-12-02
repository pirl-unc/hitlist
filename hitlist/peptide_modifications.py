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

# IEDB format: BARE + MOD1(POSITIONS) [+ MOD2(POSITIONS) ...].
# POSITIONS is one or more "<residue><digits>" separated by commas (with optional whitespace).
# Examples in the corpus:
#   "LQPFPQPQLPY + DEAM(Q8)"
#   "CLGGLLTMV + MCM(G3,G4,T7,M8)"
#   "EVLYLKPLAGVYRSLKKQLE + MCM(K6, P7)"
#   "GILGFVFTL + MCM(F7, A8 )"     # note trailing space inside parens
#   "ELAGIGILTV + OX(M5) + PHOS(S2)"  # multiple distinct PTM blocks (#1037)
_MOD_BLOCK_PATTERN = r"[A-Z][A-Z0-9]*\([^)]+\)"
_PTM_RE = re.compile(
    rf"^(?P<bare>[ACDEFGHIKLMNPQRSTVWY]+)"
    rf"(?P<blocks>(?:\s*\+\s*{_MOD_BLOCK_PATTERN})+)\s*$"
)
_MOD_BLOCK_RE = re.compile(r"\+\s*(?P<mod>[A-Z][A-Z0-9]*)\((?P<positions>[^)]+)\)")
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
    "DEAM": "Deamidated",
    "DEHY": "Dehydrated",
    "FORM": "Formyl",
    "GAL": "Hex",
    "GLUC": "Hex",
    "GLUT": "Glutathione",
    "GLYC": "Glycosyl",
    "HYL": "Hydroxyl",
    "HYLGLUCGAL": "Hex(2)Hydroxyl",
    "HYP": "Hydroxyproline",
    "IASA": "IASA",
    "INDIST": "Indistinguishable",
    "ISO": "Iso",
    "MCM": "MCM",
    "METH": "Methyl",
    "MULT": "Multiple",
    "MYRI": "Myristoyl",
    "NIT": "Nitro",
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
        mod = block.group("mod")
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
