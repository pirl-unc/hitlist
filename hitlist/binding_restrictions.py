"""Distinguish source typing from a reviewed target on binding measurements."""

from __future__ import annotations

import re
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from .curation import resolve_mhc_annotation
from .curation_yaml import load_curation_yaml

RESTRICTION_REVIEW_COLUMNS = (
    "restriction_review_status",
    "restriction_review_id",
    "restriction_review_locator",
    "restriction_source_allele",
    "possible_secondary_drb_locus",
)
_REGISTRY = Path(__file__).with_name("data") / "binding_restriction_reviews.yaml"


@cache
def _reviews() -> dict[str, dict]:
    doc = load_curation_yaml(_REGISTRY)
    if doc["schema_version"] != 1:
        raise ValueError("Unsupported binding restriction review schema")
    records = {}
    for name, review in doc["reviews"].items():
        for group in review["corrections"]:
            location = group.get("locator") or review["locator"]
            locator = re.compile(r"\b" + re.escape(location) + r"\b", re.IGNORECASE)
            original = group["reported"]
            cls = group["reported_class"]
            source = group.get("source_allele", "")
            secondary = group.get("possible_secondary_locus", "")
            target = (
                resolve_mhc_annotation(group["restriction"], cls)
                if "restriction" in group
                else None
            )
            # A serotype alone need not resolve a class or a unique allele.
            # Require the typed source to agree with the actual serotype.
            if source:
                typed = resolve_mhc_annotation(source)
                if (
                    typed.mhc_class != cls
                    or typed.allele_resolution != "four_digit"
                    or original not in typed.serotypes.split(";")
                    or (target and target.restriction != source)
                ):
                    raise ValueError(f"Inconsistent source typing in {name}")
            if (
                (not source and resolve_mhc_annotation(original).mhc_class != cls)
                or (target is None and not (source and secondary))
                or (
                    target
                    and (
                        secondary
                        or target.allele_resolution != "four_digit"
                        or target.restriction == original
                    )
                )
            ):
                raise ValueError(f"Inconsistent restriction correction in {name}")
            preparation = review.get("preparation")
            if preparation and (
                preparation != "purified_mhc"
                or not review.get("expected_assay_method")
                or target is None
                or not target.restriction.endswith("/" + original.removeprefix("HLA-"))
            ):
                raise ValueError(f"Inconsistent purified target in {name}")
            for assay_id, comparison in group["assays"].items():
                sign, value, *materials = comparison
                iri = f"http://www.iedb.org/assay/{assay_id}"
                qualitative = review["endpoint"] == "qualitative_binding"
                if (
                    iri in records
                    or sign not in {"", "=", ">", "<", ">=", "<="}
                    or (
                        qualitative
                        and (not preparation or value is not None or sign or review["unit"])
                    )
                    or (not qualitative and (value is None or value <= 0))
                    or len(materials) != int(bool(preparation))
                    or (materials and not materials[0])
                ):
                    raise ValueError(f"Invalid or repeated restriction review for {iri}")
                records[iri] = {
                    "review_id": name,
                    "reference": review["reference_iri"],
                    "pmid": review["pmid"],
                    "locator": locator,
                    "location": location,
                    "preparation": preparation,
                    "peptide": materials[0] if materials else "",
                    "source_locator": review["publication_url"] + " " + location,
                    "endpoint": review["endpoint"],
                    "unit": review["unit"],
                    "method": review.get("expected_assay_method"),
                    "sign": sign,
                    "value": value,
                    "original": original,
                    "original_class": cls,
                    "target": target,
                    "source_allele": source,
                    "secondary": secondary,
                }
    return records


def incoming_restriction_iris(mhc_class: str) -> list[str]:
    """Retain cross-class candidates during Parquet predicate pushdown."""
    return [
        iri
        for iri, rule in _reviews().items()
        if rule["target"] and rule["target"].mhc_class == mhc_class != rule["original_class"]
    ]


def _review_status(row: dict, rule: dict) -> str:
    target = rule["target"]
    if rule["preparation"] and not (
        row.get("assay_preparation") == rule["preparation"]
        and row.get("assay_location_in_reference") == rule["location"]
        and row.get("peptide") == rule["peptide"]
        and not row.get("peptide_modifications")
        and row.get("qualitative_measurement") == "Positive"
    ):
        return "comparison_mismatch"
    if rule["value"] is None:
        same_value = (
            pd.isna(row.get("quantitative_value"))
            and pd.isna(row.get("standardized_value"))
            and not row.get("quantitative_measurement")
        )
    else:
        same_value = row.get("quantitative_value") == row.get("standardized_value") == rule["value"]
    if not (
        row.get("pmid") in (rule["pmid"], str(rule["pmid"]))
        and rule["locator"].search(str(row.get("assay_location_in_reference")))
        and (not rule["method"] or row.get("assay_method") == rule["method"])
        and row.get("binding_endpoint_family") == rule["endpoint"]
        and row.get("measurement_units") == row.get("standardized_unit") == rule["unit"]
        and row.get("measurement_inequality") == row.get("normalized_inequality") == rule["sign"]
        and same_value
    ):
        return "comparison_mismatch"

    # A row can be requalified. Require the original pair and a fresh
    # measurement match even when a previous pass resolved the target.
    observed = (row.get("mhc_restriction"), row.get("mhc_class"))
    reported = (row.get("reported_mhc_restriction"), row.get("mhc_class_reported"))
    original = (rule["original"], rule["original_class"])
    if (row.get("reported_mhc_name_raw") or reported[0]) != reported[0]:
        return "comparison_mismatch"
    if target is None:
        return "source_typing_only" if observed == reported == original else "comparison_mismatch"
    corrected = (target.restriction, target.mhc_class)
    if observed == reported == corrected:
        return "upstream_corrected"
    if reported == original and observed in (original, corrected):
        return "source_supported" if rule["source_allele"] else "corrected"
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
    matched = frame.iloc[positions].astype(object)
    rows = matched.where(matched.notna(), None).to_dict("records")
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
        frame.iat[pos, columns["restriction_review_locator"]] = rule["source_locator"]
        if status == "comparison_mismatch":
            continue

        frame.iat[pos, columns["restriction_source_allele"]] = rule["source_allele"]
        frame.iat[pos, columns["possible_secondary_drb_locus"]] = rule["secondary"]
        target = rule["target"]
        if target is None:
            continue
        if status == "upstream_corrected":
            target = resolve_mhc_annotation(target.restriction, target.mhc_class)
        fields = {
            **target.as_record_fields(),
            "mhc_allele_set": target.restriction,
            "mhc_allele_set_size": 1,
            "mhc_allele_provenance": (
                "sample_serotype_match" if status == "source_supported" else "exact"
            ),
            "allele": target.restriction,
        }
        for field, value in fields.items():
            if field not in frame:
                continue
            col = frame[field]
            if isinstance(col.dtype, pd.CategoricalDtype) and value not in col.cat.categories:
                frame[field] = col.cat.add_categories([value])
            frame.iat[pos, columns[field]] = value
