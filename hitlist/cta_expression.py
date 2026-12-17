"""Resolve expression inputs and annotate complete CTA peptide multi-mapping."""

from __future__ import annotations

import csv
import gzip
import json
import math
from fnmatch import fnmatchcase
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from .expression_inputs import expression_input_path, infer_expression_columns
from .genes import _normalize_oncoref_species
from .provenance import file_digest

CTA_POLICY_SELECTORS = ("antigens", "target_selection", "target_sets")
VERIFIABLE_CTA_POLICY_SELECTORS = (
    "legacy",
    "target_sets",
    "cta_selection",
    "target_selection",
    "antigens",
)
_REMOVED_CTA_POLICY_SELECTORS = frozenset({"legacy", "cta_selection"})

# Exact-protein/gene precedence when multiple records resolve to one gene ID (#852):
# Unsafe > Other / Neither / Unassessed / partial-set > CTA.
_CATEGORY_PRECEDENCE = {
    "Unsafe": 0,
    "Unassessed": 1,
    "Unassigned": 1,
    "Neither": 2,
    "Other": 2,
    "Cancer Antigen only": 3,
    "Reproductive Antigen only": 3,
    "CTA": 4,
}


def _serialize_parquet_cell(value):
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value)
    return value


def _serialize_parquet_frame(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for column in out.columns:
        if (
            out[column].dtype == object
            and out[column].map(lambda value: isinstance(value, (list, tuple, dict))).any()
        ):
            out[column] = out[column].map(_serialize_parquet_cell).astype("string")
    return out


def _parse_gene_id_list(value) -> list[str]:
    if isinstance(value, (list, tuple)):
        items = value
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        if text.startswith("["):
            items = json.loads(text)
        else:
            items = [text]
    else:
        return []
    return [str(item).strip() for item in items if str(item).strip()]


def _deduplicate_policy_genes(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame.reset_index(drop=True)
    ranked = frame.copy()
    ranked["_precedence"] = ranked["policy_category"].map(
        lambda value: _CATEGORY_PRECEDENCE.get(str(value), 2)
    )
    ranked = ranked.sort_values(
        ["_precedence", "Ensembl_Gene_ID"], kind="mergesort"
    ).drop_duplicates(subset=["Ensembl_Gene_ID"], keep="first")
    return (
        ranked.drop(columns=["_precedence"])
        .sort_values("Ensembl_Gene_ID", kind="mergesort")
        .reset_index(drop=True)
    )


def _load_target_sets_policy():
    try:
        from oncoref import cta_policy, target_sets
    except ImportError as error:
        raise ImportError(
            "cta_policy='target_sets' requires oncoref>=1.67.15 (oncoref.target_sets and "
            "oncoref.cta_policy); upgrade oncoref or use cta_policy='antigens'"
        ) from error

    frame = target_sets.results().copy()
    manifest = cta_policy.manifest() if hasattr(cta_policy, "manifest") else {}
    policy_id = str(
        manifest.get("policy_id")
        or getattr(cta_policy, "POLICY_ID", "")
        or getattr(target_sets, "POLICY_ID", "oncoref.target-sets")
    )
    reference_id = str(manifest.get("reference") or manifest.get("reference_id") or "")
    frame["Ensembl_Gene_ID"] = frame["Gene ID"].astype("string").fillna("").str.strip()
    frame = frame[frame["Ensembl_Gene_ID"].ne("")].copy()
    frame["Symbol"] = (
        frame.get("Gene", pd.Series("", index=frame.index)).astype("string").fillna("")
    )
    frame["policy_category"] = frame["Category"].astype("string").fillna("Neither")
    detail = frame.get("Detail", pd.Series("", index=frame.index)).astype("string").fillna("")
    frame["policy_classification"] = frame["policy_category"]
    has_detail = detail.ne("") & frame["policy_category"].eq("Neither")
    frame.loc[has_detail, "policy_classification"] = (
        frame.loc[has_detail, "policy_category"] + ":" + detail.loc[has_detail]
    )
    frame["policy_id"] = policy_id
    frame["reference_id"] = reference_id
    frame = _deduplicate_policy_genes(_serialize_parquet_frame(frame))
    cta_ids = set(frame.loc[frame["policy_category"].eq("CTA"), "Ensembl_Gene_ID"])
    unsafe_ids = set(frame.loc[frame["policy_category"].eq("Unsafe"), "Ensembl_Gene_ID"])
    counts = frame["policy_category"].value_counts().to_dict()
    receipt = {
        "selector": "target_sets",
        "provider": "oncoref.target_sets",
        "species": "human",
        "policy_id": policy_id,
        "reference_id": reference_id,
        "source_snapshot_id": str(manifest.get("source_snapshot_id", "")),
        "oncoref_version": version("oncoref"),
        "counts": {str(k): int(v) for k, v in counts.items()},
        "n_cta_genes": len(cta_ids),
        "n_unsafe_genes": len(unsafe_ids),
        "unsafe_gene_ids": sorted(unsafe_ids),
        "unsafe_only_forbidden": True,
        "other_is_not_forbidden": True,
        "observed_peptide_blacklist_independent": True,
        "implicit_upgrade": False,
        "owner_manifest": {
            k: v
            for k, v in manifest.items()
            if k in {"schema", "policy_id", "base_policy_id", "reference", "reference_id", "counts"}
        },
    }
    return frame, cta_ids, receipt


def _load_target_selection_policy():
    try:
        from oncoref import target_selection
    except ImportError as error:
        raise ImportError(
            "cta_policy='target_selection' requires oncoref>=1.67.15 (oncoref.target_selection); "
            "upgrade oncoref or use cta_policy='antigens'"
        ) from error

    base = target_selection.results().copy()
    defn = target_selection.definition() if hasattr(target_selection, "definition") else {}
    meta = target_selection.metadata() if hasattr(target_selection, "metadata") else {}
    policy_id = str(
        defn.get("policy_id")
        or meta.get("policy_id")
        or getattr(target_selection, "POLICY_ID", "oncoref.target-selection")
    )
    reference_id = str(meta.get("reference_id") or meta.get("reference") or "")

    exploded_rows = []
    for row in base.to_dict(orient="records"):
        gene_ids = _parse_gene_id_list(row.get("member_gene_ids") or row.get("gene_ids"))
        raw_cat = row.get("category")
        policy_category = (
            "Unassessed" if pd.isna(raw_cat) or not str(raw_cat).strip() else str(raw_cat)
        )
        raw_sub = row.get("subtype")
        subtype = "" if pd.isna(raw_sub) else str(raw_sub).strip()
        policy_classification = (
            f"{policy_category}:{subtype}"
            if policy_category == "Other" and subtype
            else policy_category
        )
        for gene_id in gene_ids:
            record = dict(row)
            record["Ensembl_Gene_ID"] = gene_id
            record["Symbol"] = str(row.get("protein_group_label") or row.get("label") or "")
            record["policy_category"] = policy_category
            record["policy_classification"] = policy_classification
            record["policy_id"] = policy_id
            record["reference_id"] = reference_id
            exploded_rows.append(record)

    frame = _deduplicate_policy_genes(_serialize_parquet_frame(pd.DataFrame(exploded_rows)))
    cta_ids = set(frame.loc[frame["policy_category"].eq("CTA"), "Ensembl_Gene_ID"])
    unsafe_ids = set(frame.loc[frame["policy_category"].eq("Unsafe"), "Ensembl_Gene_ID"])
    counts = frame["policy_category"].value_counts().to_dict()
    receipt = {
        "selector": "target_selection",
        "provider": "oncoref.target_selection",
        "species": "human",
        "policy_id": policy_id,
        "reference_id": reference_id,
        "source_snapshot_id": str(meta.get("source_snapshot_id", "")),
        "oncoref_version": version("oncoref"),
        "counts": {str(k): int(v) for k, v in counts.items()},
        "n_cta_genes": len(cta_ids),
        "n_unsafe_genes": len(unsafe_ids),
        "unsafe_gene_ids": sorted(unsafe_ids),
        "unsafe_only_forbidden": True,
        "other_is_not_forbidden": True,
        "observed_peptide_blacklist_independent": True,
        "implicit_upgrade": False,
    }
    return frame, cta_ids, receipt


def _load_antigens_policy(*, species: str = "human"):
    try:
        from oncoref import antigens
    except ImportError as error:
        raise ImportError(
            "cta_policy='antigens' requires oncoref>=1.67.15 (oncoref.antigens); "
            "upgrade oncoref or use cta_policy='target_selection'"
        ) from error

    resolved_species = _normalize_oncoref_species(species)
    base = antigens.table("all", species=resolved_species).copy()
    summary_counts: dict[str, int] = {}
    if hasattr(antigens, "summary"):
        summary_df = antigens.summary(species=resolved_species)
        if isinstance(summary_df, pd.DataFrame) and not summary_df.empty:
            first_row = summary_df.iloc[0].to_dict()
            for key in ("CTA", "Unsafe", "Other", "CA_only", "RA_only", "proteins"):
                val = first_row.get(key)
                if val is not None and not pd.isna(val):
                    summary_counts[key] = int(val)

    policy_col = (
        base["target_policy_id"]
        if "target_policy_id" in base.columns
        else base.get("policy", pd.Series(dtype=str))
    )
    non_null_policies = sorted({str(v).strip() for v in policy_col.dropna() if str(v).strip()})
    policy_id = str(
        (non_null_policies[0] if non_null_policies else "")
        or getattr(antigens, "POLICY_ID", "oncoref.antigens")
    )
    non_null_refs = sorted(
        {
            str(v).strip()
            for v in base.get("reference_id", pd.Series(dtype=str)).dropna()
            if str(v).strip()
        }
    )
    reference_id = non_null_refs[0] if non_null_refs else ""
    snapshots = sorted(
        {
            str(v).strip()
            for v in base.get("source_snapshot_id", pd.Series(dtype=str)).dropna()
            if str(v).strip()
        }
    )

    exploded_rows = []
    for row in base.to_dict(orient="records"):
        gene_ids = _parse_gene_id_list(row.get("member_gene_ids") or row.get("gene_ids"))
        raw_cat = row.get("category")
        policy_category = (
            "Unassessed" if pd.isna(raw_cat) or not str(raw_cat).strip() else str(raw_cat).strip()
        )
        raw_cls = row.get("classification")
        raw_sub = row.get("subtype")
        subtype = "" if pd.isna(raw_sub) else str(raw_sub).strip()
        if raw_cls is not None and not pd.isna(raw_cls) and str(raw_cls).strip():
            policy_classification = str(raw_cls).strip()
        elif policy_category == "Other" and subtype:
            policy_classification = f"{policy_category}:{subtype}"
        else:
            policy_classification = policy_category
        for gene_id in gene_ids:
            record = dict(row)
            record["Ensembl_Gene_ID"] = gene_id
            record["Symbol"] = str(row.get("protein_group_label") or row.get("label") or "")
            record["policy_category"] = policy_category
            record["policy_classification"] = policy_classification
            record["policy_id"] = policy_id
            record["reference_id"] = reference_id
            exploded_rows.append(record)

    frame = _deduplicate_policy_genes(_serialize_parquet_frame(pd.DataFrame(exploded_rows)))
    cta_ids = set(frame.loc[frame["policy_category"].eq("CTA"), "Ensembl_Gene_ID"])
    unsafe_ids = set(frame.loc[frame["policy_category"].eq("Unsafe"), "Ensembl_Gene_ID"])
    counts = frame["policy_category"].value_counts().to_dict()
    receipt = {
        "selector": "antigens",
        "provider": "oncoref.antigens",
        "species": resolved_species,
        "policy_id": policy_id,
        "reference_id": reference_id,
        "source_snapshot_id": ";".join(snapshots),
        "oncoref_version": version("oncoref"),
        "counts": {str(k): int(v) for k, v in counts.items()},
        "entity_counts": summary_counts,
        "n_cta_genes": len(cta_ids),
        "n_unsafe_genes": len(unsafe_ids),
        "unsafe_gene_ids": sorted(unsafe_ids),
        "unsafe_only_forbidden": True,
        "other_is_not_forbidden": True,
        "observed_peptide_blacklist_independent": True,
        "implicit_upgrade": False,
    }
    return frame, cta_ids, receipt


def _validate_cta_policy_args(cta_policy: str, definition: str, species: str) -> str:
    if cta_policy in _REMOVED_CTA_POLICY_SELECTORS:
        raise ValueError(
            f"cta_policy={cta_policy!r} was removed after oncoref deprecated "
            f"oncoref.cta / oncoref.cta_selection (#1274); use cta_policy='antigens' "
            f"(default), 'target_selection', or 'target_sets'"
        )
    if cta_policy not in CTA_POLICY_SELECTORS:
        raise ValueError(
            f"Unknown cta_policy {cta_policy!r}; expected one of {CTA_POLICY_SELECTORS}"
        )
    if definition != "strict":
        raise ValueError(
            f"CTA definition={definition!r} is no longer supported; "
            f"cta_policy={cta_policy!r} uses OncoRef's versioned antigen policy (#1274)"
        )
    resolved_species = _normalize_oncoref_species(species)
    if cta_policy != "antigens" and resolved_species != "human":
        raise ValueError(
            f"species={species!r} is only supported with cta_policy='antigens' "
            f"(got cta_policy={cta_policy!r})"
        )
    return resolved_species


def _resolve_cta_policy(cta_policy: str, definition: str = "strict", *, species: str = "human"):
    resolved_species = _validate_cta_policy_args(cta_policy, definition, species)
    if cta_policy == "target_sets":
        return _load_target_sets_policy()
    if cta_policy == "antigens":
        return _load_antigens_policy(species=resolved_species)
    return _load_target_selection_policy()


def _build_reference_identity_maps(
    reference: pd.DataFrame,
) -> tuple[dict[str, tuple[str, str]], dict[str, tuple[str, str]]]:
    """Build exact Ensembl-ID and unambiguous symbol lookup maps from a policy table."""
    id_map: dict[str, tuple[str, str]] = {}
    symbol_candidates: dict[str, set[tuple[str, str]]] = {}
    for row in reference[["Ensembl_Gene_ID", "Symbol"]].to_dict(orient="records"):
        gene_id = str(row.get("Ensembl_Gene_ID") or "").strip()
        symbol = str(row.get("Symbol") or "").strip()
        if not gene_id:
            continue
        id_map[gene_id] = (gene_id, symbol or gene_id)
        if symbol:
            parts = (
                [p.strip() for p in symbol.split("/") if p.strip()] if "/" in symbol else [symbol]
            )
            for part in parts:
                symbol_candidates.setdefault(part.upper(), set()).add((gene_id, part))
    symbol_map = {
        key: next(iter(matches)) for key, matches in symbol_candidates.items() if len(matches) == 1
    }
    return id_map, symbol_map


def _reference_gene_identity(
    identifier: str,
    id_map: dict[str, tuple[str, str]],
    symbol_map: dict[str, tuple[str, str]],
) -> tuple[str, str]:
    raw = str(identifier or "").strip()
    if not raw:
        return "", ""
    base = raw.split(".", 1)[0]
    if base in id_map:
        return id_map[base]
    return symbol_map.get(raw.upper(), ("", ""))


def _gene_identity(identifier):
    from oncoref.gene_ids import canonical_gene_id, canonical_gene_symbol

    gene_id = canonical_gene_id(identifier)
    return (gene_id or "", canonical_gene_symbol(gene_id) or "") if gene_id else ("", "")


@lru_cache(maxsize=2)
def _reference_genome(release):
    from pyensembl import EnsemblRelease

    genome = EnsemblRelease(release)
    if not Path(genome.db.local_db_path).is_file():
        raise FileNotFoundError(f"Install/index Ensembl {release} before resolving transcripts")
    return genome


def _transcript_reference(release):
    database = Path(_reference_genome(release).db.local_db_path)
    return {"path": str(database), **file_digest(database)}


def _transcript_identity(identifier, release):
    genome = _reference_genome(release)
    try:
        transcript = genome.transcript_by_id(identifier)
    except (KeyError, ValueError):
        return "", ""
    return _gene_identity(transcript.gene_id)


def _canonical_mapping_gene(identifier):
    from oncoref.gene_ids import resolve_ensembl_id

    return resolve_ensembl_id(identifier) if identifier else ""


def resolve_expression_table(
    path=None,
    *,
    id_column=None,
    tpm_column=None,
    level="auto",
    definition="strict",
    cta_policy="antigens",
    species="human",
    min_tpm=2.0,
    ensembl_release=112,
    exclude_gene_patterns=("MAGE*",),
    allow_genes=("MAGEA4",),
):
    """Resolve one sample's gene/transcript TPM column, without VCF/BAM.

    CSV and TSV (including gzip) are accepted. Original columns and logical
    input-row numbers survive in the audit. Missing TPM is unmeasured, never an
    inclusion request. Duplicate resolved genes/transcripts fail rather than
    silently sum alias copies; distinct transcripts keep their own TPMs.
    Conventional files, identifier headers and TPM columns are inferred when
    unambiguous; explicit arguments override inference. Exclusions affect
    eligibility only, not the canonical CTA background.

    ``cta_policy`` defaults to ``"antigens"`` (``oncoref.antigens``,
    supporting ``species`` in ``"human"``, ``"dog"``, and ``"mouse"``; #1274).
    Pass ``"target_selection"`` or ``"target_sets"`` for an alternative
    versioned OncoRef human owner policy and record its receipt in the bundle.
    """
    resolved_species = _validate_cta_policy_args(cta_policy, definition, species)
    if not math.isfinite(min_tpm) or min_tpm < 0:
        raise ValueError("min_tpm must be finite and nonnegative")
    for values in (exclude_gene_patterns, allow_genes):
        if isinstance(values, str) or any(not isinstance(x, str) or not x.strip() for x in values):
            raise ValueError("Gene exclusions and exceptions must be sequences of nonempty strings")
    path, inferred_path = expression_input_path(path)
    before = file_digest(path)
    suffix = path.with_suffix("").suffix if path.suffix == ".gz" else path.suffix
    if suffix.lower() not in {".csv", ".tsv", ".tab", ".sf", ".results"}:
        raise ValueError(
            "Expression input must be CSV or tab-separated TSV/TAB/SF/RESULTS (optionally .gz)"
        )
    separator = "," if suffix.lower() == ".csv" else "\t"
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream, delimiter=separator), [])
    if not header or len(header) != len(set(header)) or any(not name.strip() for name in header):
        raise ValueError("Expression columns must have unique, nonempty names")
    frame = pd.read_csv(path, sep=separator, dtype=str, keep_default_na=False)
    id_column, tpm_column, level, inferred = infer_expression_columns(
        frame, id_column=id_column, tpm_column=tpm_column, level=level
    )
    frame = frame.rename(columns={name: f"input:{name}" for name in frame.columns})
    frame.insert(0, "input_row", range(1, len(frame) + 1))
    frame["original_identifier"] = frame[f"input:{id_column}"]
    frame["original_tpm"] = frame[f"input:{tpm_column}"]
    if level == "transcript" and resolved_species != "human":
        raise ValueError(
            f"Transcript-level CTA expression resolution currently supports species='human' only "
            f"(got species={species!r})"
        )
    transcript_reference = _transcript_reference(ensembl_release) if level == "transcript" else None
    raw_tpm = frame.original_tpm.str.strip()
    measured = ~raw_tpm.str.casefold().isin(["", "na", "nan", "n/a"])
    values = pd.to_numeric(raw_tpm.where(measured), errors="coerce")
    if (
        measured
        & (values.isna() | ~values.map(lambda x: pd.isna(x) or math.isfinite(x)) | values.lt(0))
    ).any():
        raise ValueError("Measured TPM values must be finite, numeric and nonnegative")
    frame["tpm"] = values
    identifiers = frame.original_identifier.str.strip()
    frame["transcript_id"] = identifiers.str.split(".").str[0] if level == "transcript" else ""
    reference, cta_ids, policy_receipt = _resolve_cta_policy(
        cta_policy, definition, species=resolved_species
    )
    if level == "transcript":
        identities = [_transcript_identity(name, ensembl_release) for name in frame.transcript_id]
    elif resolved_species == "human":
        identities = [_gene_identity(name) for name in identifiers]
    else:
        id_map, symbol_map = _build_reference_identity_maps(reference)
        identities = [_reference_gene_identity(name, id_map, symbol_map) for name in identifiers]
    frame["gene_id"] = [identity[0] for identity in identities]
    frame["gene_name"] = [identity[1] for identity in identities]
    key = frame.transcript_id if level == "transcript" else frame.gene_id
    resolved = frame.gene_id.ne("")
    if key[resolved].duplicated().any():
        raise ValueError(
            "Duplicate resolved expression identifiers; disambiguate rather than sum aliases"
        )
    reference = reference.copy()
    reference["included_in_definition"] = reference.Ensembl_Gene_ID.isin(cta_ids)
    cat_map = dict(zip(reference.Ensembl_Gene_ID, reference.policy_category))
    frame["policy_category"] = frame.gene_id.map(cat_map).fillna("")
    exceptions = {name.strip().upper() for name in allow_genes}
    patterns = [name.strip().upper() for name in exclude_gene_patterns]
    excluded = frame.gene_name.map(
        lambda name: (
            isinstance(name, str)
            and name.upper() not in exceptions
            and any(fnmatchcase(name.upper(), pattern) for pattern in patterns)
        )
    )
    frame["selection_reason"] = "selected"
    for valid, reason in (
        (resolved, "unresolved_identifier"),
        (frame.gene_id.isin(cta_ids), "not_cta"),
        (measured, "missing_tpm"),
        (frame.tpm.ge(min_tpm), "below_tpm"),
        (~excluded, "excluded_gene_pattern"),
    ):
        frame.loc[frame.selection_reason.eq("selected") & ~valid, "selection_reason"] = reason
    frame["selected"] = frame.selection_reason.eq("selected")
    if file_digest(path) != before:
        raise ValueError("Expression input changed during resolution")
    metadata = {
        "input": {"path": str(path.resolve()), **before},
        "inferred_inputs": {"path": inferred_path, **inferred},
        "level": level,
        "id_column": id_column,
        "tpm_column": tpm_column,
        "units": "TPM",
        "min_tpm": min_tpm,
        "definition": definition,
        "species": resolved_species,
        "cta_policy": policy_receipt,
        "oncoref_version": version("oncoref"),
        "ensembl_release": ensembl_release,
        "exclude_gene_patterns": list(exclude_gene_patterns),
        "allow_genes": list(allow_genes),
        "cta_gene_ids": sorted(cta_ids),
        "isoform_policy": "Transcript TPM applies only to the named transcript; gene TPM does not establish an expressed isoform",
    }
    if transcript_reference is not None:
        if _transcript_reference(ensembl_release) != transcript_reference:
            raise ValueError("Transcript reference changed during expression resolution")
        metadata["transcript_reference"] = transcript_reference
    return frame, reference, metadata


def summarize_cta_mappings(mappings, cta_gene_ids, *, use_captured_identities=False):
    """Annotate every mapping and exact peptide's human-reference specificity.

    Pass the COMPLETE mapping slice for each peptide. Callers must verify the
    mapping artifact's reference contract before using these statements.
    Multiple CTA genes retain source ambiguity while remaining CTA-specific;
    independent non-CTA proteins make a peptide unsuitable for CTA exclusivity.
    """
    required = {"peptide", "gene_id", "protein_id", "transcript_id", "proteome"}
    if not required <= set(mappings):
        raise ValueError(f"Incomplete mapping schema: {sorted(required - set(mappings))}")
    result = mappings.copy()
    genes = result.gene_id.astype("string").fillna("")
    if use_captured_identities:
        if "canonical_gene_id" not in result:
            raise ValueError("Captured canonical gene identities are missing")
        if result.groupby("gene_id", dropna=False).canonical_gene_id.nunique().gt(1).any():
            raise ValueError("Conflicting captured canonical gene identities")
    else:
        canonical = {gene: _canonical_mapping_gene(gene) for gene in genes.unique()}
        result["canonical_gene_id"] = genes.map(canonical).astype("string")
    result["human_reference"] = result.proteome.eq("Homo sapiens")
    result["is_cta"] = result.human_reference & result.canonical_gene_id.isin(cta_gene_ids)
    rows = []
    columns = [
        "peptide",
        "cta_specific",
        "shared_between_ctas",
        "shared_with_other_proteins",
        "has_non_cta_match",
        "n_cta_genes",
        "n_non_cta_genes",
        "n_unresolved_human_mappings",
        "n_human_proteins",
        "human_gene_ids",
    ]
    for peptide, frame in result.groupby("peptide", sort=True):
        human = frame[frame.human_reference]
        known = human[human.canonical_gene_id.ne("")]
        ctas = set(known.loc[known.is_cta, "canonical_gene_id"])
        others = set(known.loc[~known.is_cta, "canonical_gene_id"])
        unresolved = int(
            (
                human.canonical_gene_id.astype("string").fillna("").eq("")
                | human.protein_id.astype("string").fillna("").eq("")
                | human.transcript_id.astype("string").fillna("").eq("")
            ).sum()
        )
        n_proteins = human.loc[
            human.protein_id.astype("string").fillna("").ne(""), "protein_id"
        ].nunique()
        rows.append(
            {
                "peptide": peptide,
                "cta_specific": bool(ctas) and not others and not unresolved,
                "shared_between_ctas": len(ctas) > 1,
                "shared_with_other_proteins": n_proteins > 1,
                "has_non_cta_match": bool(others),
                "n_cta_genes": len(ctas),
                "n_non_cta_genes": len(others),
                "n_unresolved_human_mappings": unresolved,
                "n_human_proteins": n_proteins,
                "human_gene_ids": json.dumps(sorted(ctas | others)),
            }
        )
    summary = pd.DataFrame(rows, columns=columns)
    for column in columns:
        dtype = (
            "int64"
            if column.startswith("n_")
            else "string"
            if column in {"peptide", "human_gene_ids"}
            else "bool"
        )
        summary[column] = summary[column].astype(dtype)
    return summary, result
