"""Exact observations, one-sided limits and versioned binding operator evidence (#1392)."""

from __future__ import annotations

import hashlib
import io
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from .curation_yaml import load_curation_yaml

# The symbol carries inclusivity. Direction refers to the measured quantity, even
# for endpoints where a smaller number indicates stronger binding.
OPERATOR_STATUS = {
    "=": "exact",
    "<": "left_censored_lt",
    "<=": "left_censored_lte",
    ">": "right_censored_gt",
    ">=": "right_censored_gte",
    "": "unreported_operator_numeric",
}
_RELATION = {
    "=": "exact",
    "<": "upper_bound",
    "<=": "upper_bound",
    ">": "lower_bound",
    ">=": "lower_bound",
    "": "unreported",
}
OPERATOR_COLUMNS = (
    "measurement_relation",
    "provider_measurement_inequality",
    "provider_measurement_value",
    "provider_measurement_unit",
    "reviewed_measurement_inequality",
    "operator_review_status",
    "operator_review_revision",
    "operator_evidence",
)
_DATA = Path(__file__).with_name("data")


@cache
def _operator_reviews() -> tuple[str, pd.DataFrame]:
    manifest = load_curation_yaml(_DATA / "binding_operator_reviews.yaml")
    raw = (_DATA / "supplementary/iedb_measurement_operators.csv").read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest["comparison_sha256"]:
        raise ValueError("Binding operator comparison checksum mismatch")
    rows = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False)
    rows = rows.set_index("assay_id")
    reviewed = rows["review_status"].eq("reviewed")
    if not (
        rows.index.is_unique
        and rows["reviewed_operator"].isin(OPERATOR_STATUS).all()
        and reviewed.equals(rows["reviewed_operator"].ne(""))
        and rows.loc[reviewed, "evidence"].ne("").all()
        and rows.loc[reviewed, "pmid"].isin(manifest["papers"]).all()
        and rows["api_operator"].isin(OPERATOR_STATUS).all()
        and rows["review_status"]
        .isin(["control", "reviewed", "provider_only", "interval", "conflict"])
        .all()
    ):
        raise ValueError("Inconsistent binding operator evidence")
    return manifest["revision"], rows


def resolve_binding_operators(result: pd.DataFrame) -> None:
    """Annotate a newly qualified frame in place without modifying submitted fields."""
    for col in OPERATOR_COLUMNS:
        if col == "provider_measurement_value":
            result[col] = np.nan
        else:
            result[col] = pd.Series("", index=result.index, dtype="string")

    if "assay_iri" in result and not result.empty:
        revision, reviews = _operator_reviews()
        ids = (
            result["assay_iri"]
            .astype("string")
            .str.extract(r"^https?://(?:www\.)?iedb\.org/assay/(\d+)/?$", expand=False)
        )
        matches = ids.isin(reviews.index) & result["binding_endpoint_family"].ne("not_binding")
        if "source" in result:
            matches &= result["source"].astype("string").fillna("").str.lower().isin(["", "iedb"])
        positions = np.flatnonzero(matches)
        if positions.size:
            # Positional indexing also handles multiple observations sharing a frame index.
            subset = result.iloc[positions].reset_index(drop=True)
            evidence = reviews.loc[ids.iloc[positions].tolist()].reset_index(drop=True)
            _apply_comparison(subset, evidence, revision)
            for col in (*OPERATOR_COLUMNS, "normalized_inequality", "censoring_status"):
                result.loc[matches, col] = subset[col].to_numpy()

    relation = result["normalized_inequality"].map(_RELATION).astype("string")
    missing = result["normalized_inequality"].eq("") & result["censoring_status"].ne(
        "unreported_operator_numeric"
    )
    relation.loc[missing] = "unavailable"
    status = result["operator_review_status"]
    relation.loc[status.isin(["conflict", "comparison_mismatch"])] = "conflict"
    relation.loc[status.eq("interval")] = "interval"
    result["measurement_relation"] = relation


def _apply_comparison(rows: pd.DataFrame, evidence: pd.DataFrame, revision: str) -> None:
    """Only select a reviewed sign for the same raw measurement in the pinned snapshot."""
    valid = rows["binding_endpoint_family"].eq(evidence["measurement_kind"])
    valid &= evidence["csv_unit"].eq(evidence["api_unit"])
    valid &= evidence["csv_value"].astype(float).eq(evidence["api_value"].astype(float))
    for field, expected in (
        ("measurement_units", "csv_unit"),
        ("measurement_inequality", "csv_operator"),
    ):
        raw = rows.get(field, pd.Series("", index=rows.index, dtype="string"))
        valid &= raw.astype("string").fillna("").str.strip().eq(evidence[expected])
    numbers = pd.to_numeric(
        rows.get("quantitative_value", pd.Series(np.nan, index=rows.index)), errors="coerce"
    )
    valid &= numbers.eq(evidence["csv_value"].astype(float)).fillna(False)
    if "reference_iri" in rows:
        ref = rows["reference_iri"].astype("string").fillna("")
        ref_ids = ref.str.extract(r"^https?://(?:www\.)?iedb\.org/reference/(\d+)/?$", expand=False)
        valid &= ref.eq("") | ref_ids.eq(evidence["reference_id"]).fillna(False)
    if "pmid" in rows:
        pmid = rows["pmid"].astype("string").fillna("").str.removesuffix(".0")
        valid &= pmid.eq("") | pmid.eq(evidence["pmid"])

    rows["operator_review_revision"] = revision
    rows["operator_review_status"] = evidence["review_status"].where(valid, "comparison_mismatch")
    rows["provider_measurement_inequality"] = evidence["api_operator"].where(valid, "")
    rows["provider_measurement_value"] = evidence["api_value"].astype(float).where(valid)
    rows["provider_measurement_unit"] = evidence["api_unit"].where(valid, "")
    rows["operator_evidence"] = evidence["evidence"].where(valid, "")
    reviewed = evidence["reviewed_operator"].where(valid, "")
    rows["reviewed_measurement_inequality"] = reviewed
    use = reviewed.ne("")
    rows.loc[use, "normalized_inequality"] = reviewed[use]
    rows.loc[use, "censoring_status"] = reviewed[use].map(OPERATOR_STATUS)
    # A changed deposit or conflicting sign needs a fresh review, even if the
    # new raw operator is "=". Never silently impute a point from these rows.
    unresolved = rows["operator_review_status"].isin(
        ["conflict", "interval", "comparison_mismatch"]
    )
    rows.loc[unresolved, "normalized_inequality"] = ""
    rows.loc[unresolved, "censoring_status"] = "unresolved_operator"
