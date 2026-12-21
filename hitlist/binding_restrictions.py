"""Apply source-checked single-allele corrections to binding measurements."""

from __future__ import annotations

import re
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from .curation import resolve_mhc_annotation
from .curation_yaml import load_curation_yaml

RESTRICTION_REVIEW_COLUMNS = ("restriction_review_status", "restriction_review_id")
_REGISTRY = Path(__file__).with_name("data") / "binding_restriction_reviews.yaml"


@cache
def _reviews() -> dict[str, dict]:
    doc = load_curation_yaml(_REGISTRY)
    if doc["schema_version"] != 1:
        raise ValueError("Unsupported binding restriction review schema")
    records = {}
    for name, review in doc["reviews"].items():
        locator = re.compile(r"\b" + re.escape(review["locator"]) + r"\b", re.IGNORECASE)
        for group in review["corrections"]:
            original = group["reported"]
            cls = group["reported_class"]
            target = resolve_mhc_annotation(group["restriction"], cls)
            if (
                resolve_mhc_annotation(original).mhc_class != cls
                or target.allele_resolution != "four_digit"
                or target.restriction == original
            ):
                raise ValueError(f"Inconsistent restriction correction in {name}")
            for assay_id, (sign, value) in group["assays"].items():
                iri = f"http://www.iedb.org/assay/{assay_id}"
                if iri in records or sign not in {"=", ">", "<", ">=", "<="} or value <= 0:
                    raise ValueError(f"Invalid or repeated restriction review for {iri}")
                records[iri] = {
                    "review_id": name,
                    "reference": review["reference_iri"],
                    "pmid": review["pmid"],
                    "locator": locator,
                    "endpoint": review["endpoint"],
                    "unit": review["unit"],
                    "sign": sign,
                    "value": value,
                    "original": original,
                    "original_class": cls,
                    "target": target,
                }
    return records


def incoming_restriction_iris(mhc_class: str) -> list[str]:
    """Retain cross-class candidates during Parquet predicate pushdown."""
    return [
        iri
        for iri, rule in _reviews().items()
        if rule["target"].mhc_class == mhc_class != rule["original_class"]
    ]


def _review_status(row: dict, rule: dict) -> str:
    target = rule["target"]
    if not (
        row.get("pmid") in (rule["pmid"], str(rule["pmid"]))
        and rule["locator"].search(str(row.get("assay_location_in_reference")))
        and row.get("binding_endpoint_family") == rule["endpoint"]
        and row.get("measurement_units") == row.get("standardized_unit") == rule["unit"]
        and row.get("measurement_inequality") == row.get("normalized_inequality") == rule["sign"]
        and row.get("quantitative_value") == row.get("standardized_value") == rule["value"]
    ):
        return "comparison_mismatch"

    # A row can be requalified. Require the original pair and a fresh
    # measurement match even when a previous pass resolved the target.
    observed = (row.get("mhc_restriction"), row.get("mhc_class"))
    reported = (row.get("reported_mhc_restriction"), row.get("mhc_class_reported"))
    corrected = (target.restriction, target.mhc_class)
    original = (rule["original"], rule["original_class"])
    if row.get("reported_mhc_name_raw", reported[0]) != reported[0]:
        return "comparison_mismatch"
    if observed == reported == corrected:
        return "upstream_corrected"
    if reported == original and observed in (original, corrected):
        return "corrected"
    return "comparison_mismatch"


def review_binding_restrictions(frame: pd.DataFrame) -> None:
    """Refresh annotations in the qualification copy, preserving deposited labels."""
    for field in RESTRICTION_REVIEW_COLUMNS:
        frame[field] = pd.Series("", index=frame.index, dtype="string")
    if "reported_mhc_restriction" not in frame and "mhc_restriction" in frame:
        frame["reported_mhc_restriction"] = frame["mhc_restriction"]
    if "mhc_class_reported" not in frame and "mhc_class" in frame:
        frame["mhc_class_reported"] = frame["mhc_class"]
    if frame.empty or "assay_iri" not in frame:
        return
    reviews = _reviews()
    positions = np.flatnonzero(frame.assay_iri.isin(reviews))
    if not positions.size:
        return
    # Only materialize the small intersection. Use positions for repeated
    # indexes and expand categorical dictionaries only for new target labels.
    rows = frame.iloc[positions].to_dict("records")
    columns = {name: idx for idx, name in enumerate(frame.columns)}
    for pos, row in zip(positions.tolist(), rows, strict=True):
        rule = reviews[row["assay_iri"]]
        if (
            row.get("source", "iedb") != "iedb"
            or row.get("evidence_kind", "binding") != "binding"
            or row.get("reference_iri") != rule["reference"]
        ):
            continue
        status = _review_status(row, rule)
        frame.iat[pos, columns["restriction_review_status"]] = status
        frame.iat[pos, columns["restriction_review_id"]] = rule["review_id"]
        if status == "comparison_mismatch":
            continue

        target = rule["target"]
        if status == "upstream_corrected":
            target = resolve_mhc_annotation(target.restriction, target.mhc_class)
        fields = {
            **target.as_record_fields(),
            "mhc_allele_set": target.restriction,
            "mhc_allele_set_size": 1,
            "mhc_allele_provenance": "exact",
            "allele": target.restriction,
        }
        for field, value in fields.items():
            if field not in frame:
                continue
            col = frame[field]
            if isinstance(col.dtype, pd.CategoricalDtype) and value not in col.cat.categories:
                frame[field] = col.cat.add_categories([value])
            frame.iat[pos, columns[field]] = value
