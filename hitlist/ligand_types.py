"""The tested ligand, the restriction system and peptide eligibility (#1403)."""

import pandas as pd

# These are source labels. Do not guess material identity from sequence
# spelling, modifications, ChEBI links, related objects or PDB components.
OBJECT_TYPES = {
    "Linear peptide": "linear_peptide",
    "Non-peptidic": "non_peptidic",
    "Discontinuous peptide on multi chain": "discontinuous_peptide",
    "Discontinuous peptide on single chain": "discontinuous_peptide",
    "Discontinuous peptide": "discontinuous_peptide",
}
LIGAND_TYPES = frozenset((*OBJECT_TYPES.values(), "unknown"))
LIGAND_COLUMNS = ("ligand_type", "is_non_peptide_restriction")
NONLINEAR_TYPES = frozenset({"non_peptidic", "discontinuous_peptide"})


def ligand_types(frame: pd.DataFrame) -> pd.Series:
    """Return a source classification for each row, including legacy unknowns."""
    if "epitope_object_type_raw" in frame:
        raw = frame["epitope_object_type_raw"]
        # Work on the small vocabulary once, including for Arrow dictionaries.
        mapping = {v: OBJECT_TYPES.get(str(v).strip(), "unknown") for v in raw.dropna().unique()}
        return raw.map(mapping).astype("string").fillna("unknown")
    if "ligand_type" in frame:
        values = frame["ligand_type"].astype("string")
        return values.where(values.isin(LIGAND_TYPES), "unknown")
    return pd.Series("unknown", index=frame.index, dtype="string")


def short_class_ii_mask(frame: pd.DataFrame) -> pd.Series:
    """Identify class II peptides under 12 residues using the parsed sequence.

    Short elutions fail MS QC (#122). Measured binding rows instead carry
    a review flag (#1470). A chemical or multichain name has no such length.
    """
    if frame.empty or "mhc_class" not in frame or "peptide" not in frame:
        return pd.Series(False, index=frame.index)
    lengths = frame["peptide"].astype("string").str.len()
    short = (frame["mhc_class"].eq("II") & lengths.lt(12)).fillna(False).astype(bool)
    if short.any():
        # Restrict the lookup to candidate rows and avoid copying wide MS frames.
        cols = [c for c in ("epitope_object_type_raw", "ligand_type") if c in frame]
        if cols:
            short.loc[short] = ~ligand_types(frame.loc[short, cols]).isin(NONLINEAR_TYPES)
    return short


def _restriction_flags(frame: pd.DataFrame) -> pd.Series:
    from .curation import is_non_peptide_ligand

    if "mhc_restriction" in frame:
        mhc = frame["mhc_restriction"]
        values = {a: is_non_peptide_ligand(str(a)) for a in mhc.dropna().unique()}
        return mhc.map(values).astype("boolean").fillna(False).astype(bool)
    if "is_non_peptide_restriction" in frame:
        return frame["is_non_peptide_restriction"].astype("boolean").fillna(False).astype(bool)
    return pd.Series(False, index=frame.index)


def annotate_ligands(frame: pd.DataFrame) -> None:
    """Refresh independent source and restriction fields and the default filter in place."""
    kinds = ligand_types(frame)
    restriction = _restriction_flags(frame)
    excluded = restriction | kinds.eq("non_peptidic")
    if "mhc_restriction" not in frame and "is_non_peptide_ligand" in frame:
        # A projection with only a legacy exclusion bit cannot recover its basis.
        excluded |= frame["is_non_peptide_ligand"].astype("boolean").fillna(False)
    frame["ligand_type"] = kinds
    frame["is_non_peptide_restriction"] = restriction
    frame["is_non_peptide_ligand"] = excluded.astype(bool)


def peptide_exclusions(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Separate non-peptide exclusions from discontinuous peptides in training."""
    if "epitope_object_type_raw" in frame or "ligand_type" in frame:
        kinds = ligand_types(frame)
        excluded = kinds.eq("non_peptidic").astype(bool)
        discontinuous = kinds.eq("discontinuous_peptide").astype(bool)
    else:
        excluded = pd.Series(False, index=frame.index)
        discontinuous = pd.Series(False, index=frame.index)
    for name in ("is_non_peptide_ligand", "is_non_peptide_restriction"):
        if name in frame:
            excluded |= frame[name].astype("boolean").fillna(False)
    if "mhc_restriction" in frame:
        excluded |= _restriction_flags(frame)
    return excluded.astype(bool), discontinuous


def single_chain_exclusion_mask(frame: pd.DataFrame) -> pd.Series:
    """Rows outside single-chain peptide scope, independent of alphabet checks."""
    non_peptide, discontinuous = peptide_exclusions(frame)
    return non_peptide | discontinuous
