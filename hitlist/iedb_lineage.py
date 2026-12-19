"""Compare two IEDB exports without treating plausible replacements as identities."""

from __future__ import annotations

import csv
import json
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.csv as arrow_csv

from .curation import ms_excluded_pmids, normalize_allele
from .measurements import iedb_record_ids

_LEDGER = (
    Path(__file__).with_name("data")
    / "evidence_revisions"
    / "historical_iedb_reconciliation_2020_2023.json"
)
_LOCATORS = {"assay_iri", "reference_iri", "source_row", "iedb_assay_id"}
_FIELDS = ["measurement_units", "measurement_inequality", "quantitative_measurement"]


def add_provider_ids(rows: pd.DataFrame) -> None:
    """Preserve the original URLs alongside namespace-specific string keys."""
    for kind in ("assay", "reference"):
        rows[f"iedb_{kind}_id"] = iedb_record_ids(rows[f"{kind}_iri"], kind)


def _decimal_change(old: str, current: str) -> str:
    try:
        a, b = Decimal(old), Decimal(current)
    except InvalidOperation:
        return "unparseable"
    if not a.is_finite() or not b.is_finite():
        return "unparseable"
    if a == b:
        return "same_value"
    # The 2023 export has at most six significant digits. Require both
    # alignment with that grid and agreement within half a last place.
    # At the midpoint either neighboring value could have been printed.
    if b and a:
        place = Decimal(1).scaleb(b.adjusted() - 5)
        if abs(a - b) <= place / 2 and a % place == 0:
            return "precision_tie" if abs(a - b) == place / 2 else "precision_compatible"
    return "revised_magnitude"


def compare_values(rows: pd.DataFrame) -> pd.Series:
    """Compare decimal source text independently of the raw operator and any review."""
    old = rows.quantitative_measurement.astype("string")
    new = rows.quantitative_measurement_current.astype("string")
    status = pd.Series("same_value", index=rows.index, dtype="string")
    changed = old.ne(new) & old.ne("") & new.ne("")
    status.loc[changed] = pd.Series(
        [_decimal_change(a, b) for a, b in zip(old[changed], new[changed])],
        index=old[changed].index,
        dtype="string",
    )
    status.loc[old.eq("") | new.eq("")] = "missing_value"
    status.loc[old.eq("") & new.eq("")] = "no_numeric_value"
    status.loc[rows.measurement_units_2023.ne(rows.measurement_units_current)] = "changed_units"
    status.loc[old.isna() | new.isna()] = "missing_value"
    return status


def _read_current(path: Path, historical: pd.DataFrame, fields: dict[int, str]) -> pd.DataFrame:
    """Stream the bundle's source export. The extra restriction evidence IRI shifts Class."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        groups, names = next(reader), next(reader)
    if (
        len(names) not in (111, 112)
        or names[-1] != "Class"
        or groups[:2] != ["Assay ID", "Reference"]
        or names[94:97]
        != ["Qualitative Measurement", "Measurement Inequality", "Quantitative measurement"]
        or groups[107] != "MHC Restriction"
    ):
        raise ValueError("Unexpected IEDB MHC ligand export layout")
    columns = dict(fields)
    columns[len(names) - 1] = columns.pop(110)
    schema = [columns.get(i, f"unused_{i}") for i in range(len(names))]
    batches = arrow_csv.open_csv(
        path,
        read_options=arrow_csv.ReadOptions(skip_rows=2, column_names=schema, block_size=16 << 20),
        parse_options=arrow_csv.ParseOptions(newlines_in_values=True),
        convert_options=arrow_csv.ConvertOptions(
            include_columns=list(columns.values()),
            column_types={c: pa.string() for c in columns.values()},
            strings_can_be_null=False,
        ),
    )
    wanted = pd.Index(historical.iedb_assay_id.astype(object))
    missing = historical.loc[~historical.current_assay_id_present]
    refs = missing.iedb_reference_id.dropna().unique()
    peptides = missing.peptide.unique()
    parts = []
    offset = 0
    for batch in batches:
        rows = batch.to_pandas(types_mapper=pd.ArrowDtype)
        add_provider_ids(rows)
        keep = wanted.get_indexer(pd.Index(rows.iedb_assay_id, dtype=object)) >= 0
        keep |= (
            rows.iedb_reference_id.isin(refs) & rows.peptide.str.strip().isin(peptides)
        ).to_numpy()
        subset = rows.loc[keep].copy()
        subset["source_row"] = subset.index + offset + 1
        parts.append(subset)
        offset += len(rows)
    current = pd.concat(parts, ignore_index=True)
    if current.iedb_assay_id.isna().any() or current.iedb_assay_id.duplicated().any():
        raise ValueError("Expected unique current IEDB assay identifiers")
    return current


def _compare(old: pd.DataFrame, current: pd.DataFrame, fields: list[str]) -> pd.DataFrame:
    """Compare positionally aligned records and leave absent evidence null."""
    old = old.reset_index(drop=True)
    current = current.reset_index(drop=True)
    changes = pd.Series("", index=old.index, dtype="string")
    for field in fields:
        if field in _LOCATORS:
            continue
        different = old[field].astype("string").ne(current[field].astype("string"))
        changes.loc[different] += field + ";"
    result = old[
        ["source_row", "release_row", "assay_iri", "iedb_assay_id", "iedb_reference_id"]
    ].copy()
    for key in ("source_row", "assay_iri", "iedb_assay_id", "iedb_reference_id"):
        result[key + "_current"] = current[key]
    for key in _FIELDS:
        result[key if key == "quantitative_measurement" else key + "_2023"] = old[key]
        result[key + "_current"] = current[key]
    result["value_comparison"] = compare_values(result)
    present = current.iedb_assay_id.notna()
    result.loc[~present, "value_comparison"] = "absent_from_iedb_export"
    result["source_row_current"] = result.source_row_current.astype("Int64")
    result["changed_fields"] = changes.str.rstrip(";").where(present)
    return result


def _documented_pairs(old: pd.DataFrame, current: pd.DataFrame, ledger: dict) -> dict[str, dict]:
    """Validate both sides of cited retirements. Never grant an equivalence edge."""
    decisions = {}
    historical = old.set_index("iedb_assay_id")
    retained = current.set_index("iedb_assay_id")
    for row in ledger["residual_2_3_0_sette_discrepancies"]:
        before, after = row["retired_2023_assay_id"], row["retained_live_assay_id"]
        if before not in historical.index or after not in retained.index:
            continue
        a, b = historical.loc[before], retained.loc[after]
        if before in decisions:
            raise ValueError("Duplicate retirement in historical IEDB ledger")
        if not (
            a.iedb_reference_id == b.iedb_reference_id == str(row["iedb_reference_id"])
            and a.peptide == b.peptide == row["peptide"]
            and normalize_allele(a.original_allele)
            == normalize_allele(b.original_allele)
            == row["allele"]
            and a.pmid == b.pmid == str(row["pmid"] or "")
            and a.measurement_units == b.measurement_units == "nM"
            and Decimal(a.quantitative_measurement) == Decimal(str(row["retired_2023_value_nm"]))
            and Decimal(b.quantitative_measurement) == Decimal(str(row["retained_live_value_nm"]))
            and all(
                a[key] == b[key]
                for key in (
                    "assay_method",
                    "response_measured",
                    "measurement_inequality",
                    "source_tissue",
                    "cell_name",
                    "host",
                    "culture_condition",
                    "process_type",
                    "in_vitro_process_type",
                )
            )
        ):
            continue
        decisions[before] = row
    return decisions


def _review_candidates(
    missing: pd.DataFrame, current: pd.DataFrame, fields: list[str], ledger: dict
) -> pd.DataFrame:
    # A reference and compatible analyte can nominate alternatives only.
    # Never join blanks, infer a withdrawal, or pick the first alternative.
    def keys(frame):
        valid = (
            frame.iedb_reference_id.notna()
            & frame.peptide.str.strip().ne("")
            & frame.original_allele.str.strip().ne("")
        )
        result = frame.loc[valid, ["iedb_reference_id", "peptide", "original_allele"]].copy()
        result["peptide"] = result.peptide.str.strip()
        result["original_allele"] = result.original_allele.map(
            {a: normalize_allele(a) for a in result.original_allele.unique()}
        )
        return result.assign(position=result.index)

    peers = current[
        current.iedb_reference_id.isin(missing.iedb_reference_id)
        & current.peptide.str.strip().isin(missing.peptide)
    ]
    pairs = keys(missing).merge(keys(peers), on=["iedb_reference_id", "peptide", "original_allele"])
    old = missing.loc[pairs.position_x]
    new = current.loc[pairs.position_y]
    comparison = _compare(old, new, fields)
    comparison["relationship"] = "candidate_only"
    decisions = _documented_pairs(missing, peers, ledger)
    for before, row in decisions.items():
        match = comparison.iedb_assay_id.eq(before) & comparison.iedb_assay_id_current.eq(
            row["retained_live_assay_id"]
        )
        comparison.loc[match, "relationship"] = row["disposition"]
    return comparison


def _classify(
    historical: pd.DataFrame,
    projected: pd.DataFrame,
    current: pd.DataFrame,
    fields: list[str],
    ledger: dict,
    excluded: frozenset[int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per historical assay regardless of the number of possible links."""
    old = historical.reset_index(drop=True)
    aligned = (
        current.set_index("iedb_assay_id", drop=False)
        .reindex(old.iedb_assay_id)
        .reset_index(drop=True)
    )
    result = _compare(old, aligned, fields)
    ids = old.iedb_assay_id
    result["n_bundle_observations"] = (
        ids.map(projected.iedb_assay_id.value_counts()).fillna(0).astype("int64")
    )
    present = result.n_bundle_observations.gt(0)
    if not present.eq(old.current_assay_id_present).all():
        raise ValueError("Inconsistent bundle assay coverage")
    direct = ids.isin(projected.loc[projected.source.eq("iedb"), "iedb_assay_id"])
    raw = result.iedb_assay_id_current.notna()
    result["in_current_iedb_export"] = raw
    result["disposition"] = "unresolved"
    result["evidence"] = pd.Series(pd.NA, index=result.index, dtype="string")
    result.loc[present, "disposition"] = "same_id"
    result.loc[present & ~direct, "disposition"] = "same_id_cedar_only"
    result.loc[raw & ~present, "disposition"] = "unprojected"
    removed = (
        raw
        & ~present
        & old.pmid.isin([str(i) for i in excluded])
        & old.assay_method.str.contains("mass spectrometry", regex=False)
        & old.pmid.eq(aligned.pmid).fillna(False)
        & old.assay_method.eq(aligned.assay_method).fillna(False)
    )
    result.loc[removed, "disposition"] = "excluded_from_ms"
    result.loc[removed, "evidence"] = "pmid_overrides.yaml#pmid=" + old.loc[removed, "pmid"]
    changed = ids.isin(projected.loc[~projected.peptide_matches_2023, "iedb_assay_id"]) | (
        raw & aligned.peptide.str.strip().ne(old.peptide).fillna(True)
    )
    result.loc[changed, "disposition"] = "peptide_conflict"
    result.loc[changed, "evidence"] = pd.NA
    # A provider ID at another reference must be surfaced even on one of
    # multiple projections. Never replace the historical reference silently.
    expected = old.set_index("iedb_assay_id").iedb_reference_id
    conflict = projected.iedb_reference_id.ne(projected.iedb_assay_id.map(expected)).fillna(True)
    mismatch = ids.isin(projected.loc[conflict, "iedb_assay_id"]) | (
        raw & result.iedb_reference_id_current.ne(old.iedb_reference_id).fillna(True)
    )
    result.loc[mismatch, "disposition"] = "reference_conflict"
    result.loc[mismatch, "evidence"] = pd.NA
    candidates = _review_candidates(old.loc[~raw & ~present], current, fields, ledger)
    result["n_candidate_assays"] = (
        ids.map(candidates.iedb_assay_id.value_counts()).fillna(0).astype("int64")
    )
    documented = candidates[candidates.relationship.ne("candidate_only")].set_index("iedb_assay_id")
    result["documented_assay_id"] = ids.map(documented.iedb_assay_id_current)
    cited = result.documented_assay_id.notna()
    result.loc[cited, "disposition"] = ids[cited].map(documented.relationship)
    result.loc[cited, "evidence"] = _LEDGER.name + "#residual_2_3_0_sette_discrepancies"
    return result, candidates


def review_lineage(
    historical: pd.DataFrame, projected: pd.DataFrame, path: Path, fields: dict[int, str]
) -> tuple[dict[str, pd.DataFrame], dict]:
    """Build a historical crosswalk, source records and separate review evidence."""
    current = _read_current(path, historical, fields)
    ledger = json.loads(_LEDGER.read_text())
    rows, candidates = _classify(
        historical,
        projected,
        current,
        [*fields.values(), "iedb_reference_id"],
        ledger,
        ms_excluded_pmids(),
    )
    gaps = rows.loc[rows.n_bundle_observations.eq(0)]
    # The streaming screen uses sets of references and peptides. Discard
    # their incidental cross products after checking actual pairs.
    current = current[
        current.iedb_assay_id.isin(rows.iedb_assay_id)
        | current.iedb_assay_id.isin(candidates.iedb_assay_id_current)
    ]
    references = (
        gaps.groupby(["iedb_reference_id", "disposition"], dropna=False)
        .agg(
            n_historical_assays=("source_row", "size"),
            n_release_labels=("release_row", "nunique"),
            n_candidate_pairs=("n_candidate_assays", "sum"),
        )
        .reset_index()
    )
    tables = {
        "lineage": rows,
        "current_records": current,
        "review_candidates": candidates,
        "reference_review": references,
    }
    summary = {
        "ledger_revision": ledger["revision"],
        "n_historical_assays": len(rows),
        "n_assays_outside_bundle": len(gaps),
        "n_references_outside_bundle": int(gaps.iedb_reference_id.nunique()),
        "n_candidate_pairs": len(candidates),
        "dispositions": {str(k): int(v) for k, v in rows.disposition.value_counts().items()},
    }
    return tables, summary
