"""Count copies of a source observation once, with reversible row assignments (#1629).

The comparison unit is a recorded measurement. Neither a shared training
label nor concordant values establish that two experiments are the same.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# IEDB and CEDAR mirror the same assay identifiers. Supplement and reference
# URLs, even those ending in a number, need not identify a single observation.
_ASSAY = r"^https?://(?:www\.)?(?:iedb|cedar)\.org/assay/([1-9][0-9]*)/?$"
_ANNOTATIONS = (
    "verified_measurement_id",
    "measurement_duplicate_status",
    "measurement_representative_row",
    "n_measurement_rows",
)

# Exclude only locators. Everything else, including unrecognized context fields
# supplied by a caller, participates in the agreement check.
_LOCATORS = {
    "provenance_id",
    "evidence_row_id",
    "evidence_source_id",
    "source_sha256",
    "source_url",
    "release_row",
    "release_table",
    "reviewed_measurement_id",
    "reviewed_measurement_evidence",
}
_RECORD_LOCATORS = {"source_record_id", "source_row", "source_line_number", "assay_iri"}
_REVIEW_LOCATORS = {
    "source_dataset",
    "reference_iri",
    "pmid",
    "submission_id",
    "authors",
    "reference_title",
    "reference_authors",
    "reference_year",
    "reference_journal",
    "measurement_source",
    "assay_location_in_reference",
}


def _text(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame:
        return pd.Series("", index=frame.index, dtype="string")
    return frame[column].astype("string").fillna("").str.strip()


def _identities(frame: pd.DataFrame) -> pd.Series:
    keys = pd.Series(pd.NA, index=frame.index, dtype="string")
    if "source_sha256" in frame:
        digest = _text(frame, "source_sha256").str.lower()
        pinned = digest.str.fullmatch(r"[0-9a-f]{64}")
        if "pinned_source_verified" in frame:
            pinned &= frame.pinned_source_verified.astype("boolean").fillna(False)
        for col in ("source_line_number", "source_row", "source_record_id"):
            if col not in frame:
                continue
            locator = _text(frame, col)
            valid = (
                locator.ne("")
                if col == "source_record_id"
                else locator.str.fullmatch(r"[1-9][0-9]*")
            )
            mask = pinned & valid
            keys.loc[mask] = "sha256:" + digest[mask] + f":{col}:" + locator[mask]
    if "assay_iri" in frame:
        assay = _text(frame, "assay_iri").str.extract(_ASSAY, expand=False)
        eligible = assay.notna() & _text(frame, "source").isin(["", "iedb", "cedar"])
        keys.loc[eligible] = "iedb:assay:" + assay[eligible]
    if "reviewed_measurement_id" in frame:
        reviewed = _text(frame, "reviewed_measurement_id")
        selected = reviewed.ne("")
        if (selected & _text(frame, "reviewed_measurement_evidence").eq("")).any():
            raise ValueError("A reviewed measurement ID requires reviewed_measurement_evidence")
        keys.loc[selected] = "reviewed:" + reviewed[selected]
    if "source_resolution" in frame:
        keys.loc[frame.source_resolution.isin(["generated_control", "unresolved"])] = pd.NA
    return keys


def _conflicts(frame: pd.DataFrame, keys: pd.Series) -> pd.Series:
    """Withhold the whole group on disagreement, including two equal rows and a third outlier."""
    repeated = keys.notna() & keys.duplicated(keep=False)
    conflict = pd.Series(False, index=keys.index)
    if not repeated.any():
        return conflict
    candidates = keys[repeated]
    pinned = candidates[candidates.str.startswith("sha256:")]
    automatic = candidates[~candidates.str.startswith("reviewed:")]
    for col in frame.columns:
        if col in _LOCATORS:
            continue
        if col in _RECORD_LOCATORS or col == "source":
            # An ambiguous local record ID cannot override another locator
            # from that file. A provider ID can span mirrored files.
            checked = pinned
        elif col in _REVIEW_LOCATORS:
            checked = automatic
        else:
            checked = candidates
        if checked.empty:
            continue
        values = frame.loc[checked.index, col]
        try:
            differences = values.groupby(checked, sort=False).nunique(dropna=False)
        except TypeError:
            # Nested payloads have no general exact equality convention. Keep
            # the records separate instead of comparing string renderings.
            conflict.loc[checked.index] = True
            continue
        conflict.loc[checked.index] |= checked.isin(differences.index[differences.gt(1)])
    return conflict


def annotate_measurement_duplicates(frame: pd.DataFrame) -> pd.DataFrame:
    """Return every row in order with a one-based representative row and copy count.

    A provider assay IRI, a SHA-256-scoped raw record, or a caller-reviewed
    identity with evidence is required. Supply full observations before any
    narrow projection. Unknown identities and conflicts each represent
    themselves. A different row ID alone never proves independence.
    """
    if set(_ANNOTATIONS).issubset(frame):
        # A filter or a reorder may remove the original representative.
        # Recompute within the selected rows, never trust stale decisions.
        frame = frame.drop(columns=list(_ANNOTATIONS))
    if not frame.columns.is_unique or set(_ANNOTATIONS).intersection(frame):
        raise ValueError("Expected unique input columns without existing duplicate annotations")
    rows = frame.reset_index(drop=True)
    keys = _identities(rows)
    conflict = _conflicts(rows, keys)
    keys = keys.mask(conflict)
    repeated = keys.notna() & keys.duplicated(keep=False)
    status = pd.Series("unique", index=rows.index, dtype="string")
    status.loc[keys.isna()] = "unidentified"
    status.loc[conflict] = "conflict"
    status.loc[repeated] = "representative"
    status.loc[repeated & keys.duplicated()] = "duplicate"
    representative = pd.Series(np.arange(1, len(rows) + 1), index=rows.index)
    counts = pd.Series(1, index=rows.index, dtype="int64")
    if repeated.any():
        groups = representative[repeated].groupby(keys[repeated], sort=False)
        representative.loc[repeated] = groups.transform("first")
        counts.loc[repeated] = groups.transform("size")
    return frame.assign(
        verified_measurement_id=keys.array,
        measurement_duplicate_status=status.array,
        measurement_representative_row=representative.to_numpy(),
        n_measurement_rows=counts.to_numpy(),
    )


def deduplicate_measurements(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep the first verified copy, plus every conflicting or unidentified record.

    Returns original data columns and index, stripping prior annotations.
    For a complete decision trail use
    :func:`annotate_measurement_duplicates` on the same input.
    """
    annotated = annotate_measurement_duplicates(frame)
    return annotated.loc[annotated.measurement_duplicate_status.ne("duplicate")].drop(
        columns=list(_ANNOTATIONS)
    )
