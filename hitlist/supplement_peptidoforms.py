"""Preserve source-supplied supplementary chemistry without filling unknowns."""

import hashlib
import json
from functools import lru_cache

import pandas as pd


def peptidoform_keys(frame):
    """Comparable chemistry keys without equating unknown with unmodified."""
    blank = pd.Series("", index=frame.index, dtype="string")
    flags = frame.get("has_ptm", blank).astype("string").fillna("").str.lower().to_numpy()
    modifications = frame.get("peptide_modifications", blank).astype("string").fillna("").to_numpy()
    notation_s = frame.get("peptide_extended", blank).astype("string").fillna("")
    notation = notation_s.mask(notation_s.eq(frame["peptide"]), "").to_numpy()
    cache: dict[tuple[str, str, str], str] = {}
    keys = []
    for row in zip(flags, modifications, notation):
        encoded = cache.get(row)
        if encoded is None:
            encoded = json.dumps(row, separators=(",", ":"))
            cache[row] = encoded
        keys.append(encoded)
    return pd.Series(keys, index=frame.index, dtype="string")


@lru_cache(maxsize=8192)
def _peptidoform_suffix(value, normalized: str, notation: str, status: str) -> str:
    if value is None and normalized == "" and notation == "" and status == "unknown":
        return ""
    identity = [value, normalized, notation, status]
    return (
        ":form:" + hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()
    )


@lru_cache(maxsize=4096)
def _state(flag, modifications):
    token = flag.strip().lower()
    if token in {"", "unknown", "not_reported", "not reported", "unspecified"}:
        reported = None
    elif token in {"true", "1"}:
        reported = True
    elif token in {"false", "0"}:
        reported = False
    else:
        raise ValueError(f"Unsupported supplementary has_ptm value: {flag!r}")
    text = modifications.strip()
    if text.lower() in {"unknown", "not_reported", "not reported", "unspecified"}:
        text = ""
    declared_unmodified = text.lower() in {"none", "unmodified", "no modifications"}
    modified = bool(text) and not declared_unmodified
    conflict = (reported is False and modified) or (reported is True and declared_unmodified)
    if conflict:
        return None, text, "conflicting"
    value = (
        reported
        if reported is not None
        else (True if modified else False if declared_unmodified else None)
    )
    status = "unknown" if value is None else "reported_modified" if value else "reported_unmodified"
    return value, "" if declared_unmodified else text, status


def supplementary_peptidoforms(frame, entry):
    """Return chemistry fields and identity suffix; raw contributor cells stay intact.

    A file-level unmodified declaration is allowed only with an explicit source
    reference and locator. It cannot override contradictory row-level chemistry.
    An empty modification cell alone is not such a declaration.
    """
    policy = entry.get("peptidoform_policy")
    if policy is not None and (
        not isinstance(policy, dict)
        or policy.get("status") != "unmodified"
        or any(
            not isinstance(policy.get(k), str) or not policy[k].strip()
            for k in ("reference", "locator")
        )
    ):
        raise ValueError(
            "Supplementary peptidoform policy requires unmodified status, reference and locator"
        )
    evidence_row = json.dumps({"basis": "row_fields", "policy": policy}, sort_keys=True)
    evidence_file = json.dumps({"basis": "file_policy", "policy": policy}, sort_keys=True)
    has_flags = "has_ptm" in frame.columns
    has_mods = "peptide_modifications" in frame.columns
    has_ext = "peptide_extended" in frame.columns
    peptides = frame["peptide"].to_numpy()

    # Fast path (#63): when no row-level chemistry columns exist, every row in
    # the file shares the exact same chemistry state, evidence JSON, and suffix.
    if not (has_flags or has_mods or has_ext):
        value, normalized, status = _state("", "")
        evidence = evidence_row
        if policy is not None and value is None:
            value, status, evidence = False, "source_policy_unmodified", evidence_file
        suffix = _peptidoform_suffix(value, normalized, "", status)
        n = len(frame)
        return pd.DataFrame(
            {
                "has_ptm": pd.array([value] * n, dtype="boolean"),
                "peptide_modifications": normalized,
                "peptide_extended": peptides,
                "peptide_modifications_raw": "",
                "has_ptm_raw": "",
                "peptidoform_review_status": status,
                "peptidoform_evidence": evidence,
                "_peptidoform_suffix": suffix,
            },
            index=frame.index,
        )

    n = len(frame)
    flags = frame["has_ptm"].to_numpy() if has_flags else [""] * n
    mods = frame["peptide_modifications"].to_numpy() if has_mods else [""] * n
    extended = frame["peptide_extended"].to_numpy() if has_ext else [""] * n

    out_has_ptm: list[bool | None] = []
    out_mods: list[str] = []
    out_ext: list[str] = []
    out_mods_raw: list[str] = []
    out_has_ptm_raw: list[str] = []
    out_status: list[str] = []
    out_evidence: list[str] = []
    out_suffix: list[str] = []

    for flag, modification, notation, peptide in zip(flags, mods, extended, peptides):
        flag_s = flag if isinstance(flag, str) else str(flag)
        mod_s = modification if isinstance(modification, str) else str(modification)
        not_s = notation if isinstance(notation, str) else str(notation)
        value, normalized, status = _state(flag_s, mod_s)
        evidence = evidence_row
        if policy is not None:
            if value is True or status == "conflicting":
                value, status = None, "conflicting"
            elif value is None:
                value, status, evidence = False, "source_policy_unmodified", evidence_file
        # A supplied different notation may contain chemistry we cannot parse.
        # Preserve it, and never let an unmodified flag conceal that ambiguity.
        if not_s and not_s != peptide and value is False:
            value, status = None, "conflicting"
        suffix = _peptidoform_suffix(value, normalized, not_s, status)
        out_has_ptm.append(value)
        out_mods.append(normalized)
        out_ext.append(not_s or peptide)
        out_mods_raw.append(mod_s)
        out_has_ptm_raw.append(flag_s)
        out_status.append(status)
        out_evidence.append(evidence)
        out_suffix.append(suffix)

    return pd.DataFrame(
        {
            "has_ptm": pd.array(out_has_ptm, dtype="boolean"),
            "peptide_modifications": out_mods,
            "peptide_extended": out_ext,
            "peptide_modifications_raw": out_mods_raw,
            "has_ptm_raw": out_has_ptm_raw,
            "peptidoform_review_status": out_status,
            "peptidoform_evidence": out_evidence,
            "_peptidoform_suffix": out_suffix,
        },
        index=frame.index,
    )
