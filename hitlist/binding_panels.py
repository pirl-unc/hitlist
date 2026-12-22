"""Source evidence for reviewed binding panels, independent of provider labels."""

from __future__ import annotations

import hashlib
import io
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from .curation_yaml import load_curation_yaml
from .ligand_types import short_class_ii_mask

_DATA = Path(__file__).with_name("data")
PANEL_REVIEW_COLUMNS = (
    "panel_review_status",
    "panel_source_locator",
    "panel_endpoint",
    "panel_value",
    "panel_inequality",
    "panel_unit",
    "panel_call",
    "panel_method",
    "panel_cell_line",
    "panel_review_revision",
)
# A missing identity field in a projection cannot grant a numeric review.
_IDENTITY = (
    "source",
    "mhc_class",
    "reference_iri",
    "epitope_iri",
    "peptide",
    "peptide_modifications",
    "mhc_restriction",
    "assay_method",
    "assay_location_in_reference",
    "binding_endpoint_family",
    "response_measured",
    "measurement_units",
    "measurement_inequality",
    "qualitative_measurement",
)


@cache
def _panel_reviews() -> pd.DataFrame:
    doc = load_curation_yaml(_DATA / "binding_panel_reviews.yaml")
    raw = (_DATA / "supplementary/binding_panel_reviews.csv").read_bytes()
    if doc["schema_version"] != 1 or hashlib.sha256(raw).hexdigest() != doc["sha256"]:
        raise ValueError("Invalid binding panel review schema or checksum")
    rows = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False)
    papers = pd.DataFrame.from_dict(doc["papers"], orient="index")
    counts = rows.groupby("pmid").size().to_dict()
    if counts != papers.n_assays.to_dict() or not rows.assay_id.is_unique:
        raise ValueError("Inconsistent binding panel inventory")
    rows = rows.join(papers, on="pmid", validate="many_to_one")
    rows["source"] = "iedb"
    rows["mhc_class"] = "II"
    rows["reference_iri"] = "http://www.iedb.org/reference/" + rows.reference_id
    rows["epitope_iri"] = "http://www.iedb.org/epitope/" + rows.epitope_id
    rows["peptide_modifications"] = rows.source_modifications.fillna("")
    # The publication can show a limit on a different quantity from the
    # deposit. Never transfer its sign to the provider's IC50 field.
    rows["panel_inequality"] = ""
    for pmid, spec in doc["papers"].items():
        for assay, sign in spec.get("panel_inequalities", {}).items():
            cell = rows.pmid.eq(pmid) & rows.assay_id.eq(assay) & rows.panel_value.ne("")
            if cell.sum() != 1 or sign not in {"<", "<=", ">", ">=", "="}:
                raise ValueError(f"Invalid panel comparison for {assay}")
            rows.loc[cell, "panel_inequality"] = sign
    rows["assay_method"] = rows.source_method
    rows["panel_review_revision"] = doc["revision"]
    # A paper may report IC50 where the deposit calls it KD (~IC50).
    # The source value is corroboration, never a replacement endpoint.
    checked = rows.loc[rows.panel_review_status.eq("verified_numeric")]
    factors = {("nM", "nM"): 1, ("h", "min"): 60}
    for row in checked.itertuples():
        factor = factors.get((row.panel_unit, row.measurement_units))
        if not (
            factor
            and row.panel_source_locator
            and row.api_operator == row.measurement_inequality == "="
            and float(str(row.panel_value)) * factor == float(str(row.quantitative_measurement))
        ):
            raise ValueError(f"Uncorroborated numeric panel review for {row.assay_id}")
    rows.index = "http://www.iedb.org/assay/" + rows.assay_id
    return rows


def _same_measurement(frame: pd.DataFrame, expected: pd.DataFrame) -> pd.Series:
    """Match the complete deposited cell, including its grade and raw sign."""
    required = {*_IDENTITY, "pmid", "quantitative_value", "has_ptm"}
    if not required.issubset(frame):
        return pd.Series(False, index=frame.index)
    valid = pd.to_numeric(frame.pmid, errors="coerce").eq(expected.pmid.astype(int))
    valid &= frame.has_ptm.eq(expected.peptide_modifications.ne(""))
    for field in _IDENTITY:
        valid &= frame[field].astype("string").fillna("").str.strip().eq(expected[field])
    values = pd.to_numeric(expected.quantitative_measurement, errors="coerce")
    actual = pd.to_numeric(frame.quantitative_value, errors="coerce")
    valid &= actual.eq(values) | (values.isna() & frame.quantitative_value.isna())
    if "quantitative_measurement" in frame:
        valid &= (
            frame.quantitative_measurement.astype("string")
            .fillna("")
            .eq(expected.quantitative_measurement)
        )
    # Recheck prequalified inputs too. An edited normalized field or copied
    # status must not clear the length hold for another measurement.
    checked = expected.panel_review_status.eq("verified_numeric")
    valid &= ~checked | (
        frame.normalized_inequality.eq("=")
        & frame.standardized_value.eq(values)
        & frame.standardized_unit.eq(expected.measurement_units)
        & frame.censoring_status.eq("exact")
    )
    return valid.fillna(False)


def annotate_binding_panels(frame: pd.DataFrame) -> None:
    """Refresh publication annotations in place, preserving duplicate contributors."""
    short = short_class_ii_mask(frame)
    if "is_short_class_ii_binding" in frame:
        # Keep the hold on projections that dropped the original class metadata.
        short |= frame["is_short_class_ii_binding"].astype("boolean").fillna(False)
    if "binding_endpoint_family" in frame:
        short &= frame["binding_endpoint_family"].ne("not_binding")
    frame["is_short_class_ii_binding"] = short.astype(bool)
    for field in PANEL_REVIEW_COLUMNS:
        frame[field] = pd.Series("", index=frame.index, dtype="string")
    if frame.empty or "assay_iri" not in frame:
        return
    registry = _panel_reviews()
    matches = frame.assay_iri.isin(registry.index)
    if "evidence_kind" in frame:
        matches &= frame.evidence_kind.eq("binding")
    positions = np.flatnonzero(matches.fillna(False))
    if not positions.size:
        return
    # Use positions for repeated indexes and compare only the small overlap.
    subset = frame.iloc[positions].reset_index(drop=True)
    evidence = registry.loc[subset.assay_iri.tolist()].reset_index(drop=True)
    # A known short assay stays on hold even if a projection lost its
    # flag and left the class blank or inconsistent with the deposit.
    frame.loc[matches, "is_short_class_ii_binding"] = (
        subset.is_short_class_ii_binding | short_class_ii_mask(evidence)
    ).to_numpy()
    valid = _same_measurement(subset, evidence)
    # The IEDB identifier alone is enough to withhold a suspect conversion,
    # even on a stale or narrow projection. Only a full match can supply
    # the published cell. Keep the raw number, sign and unit intact.
    held = positions[evidence.panel_endpoint.eq("reciprocal_ic50").to_numpy(dtype=bool)]
    if held.size:
        for key, value in (
            ("standardized_value", np.nan),
            ("standardized_unit", ""),
            ("unit_conversion_status", "reciprocal_scale_conflict"),
        ):
            if key in frame:
                frame.iloc[held, frame.columns.tolist().index(key)] = value
    for field in PANEL_REVIEW_COLUMNS:
        fallback = "comparison_mismatch" if field == "panel_review_status" else ""
        frame.loc[matches, field] = evidence[field].where(valid, fallback).to_numpy()
