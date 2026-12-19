"""Count copies of a source observation once, with reversible row assignments (#1629).

The comparison unit is a recorded measurement. Neither a shared training
label nor concordant values establish that two experiments are the same.
"""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa

# Arrow registers compute functions dynamically.
pc: Any = importlib.import_module("pyarrow.compute")

# IEDB and CEDAR mirror the same assay identifiers. Supplement and reference
# URLs, even those ending in a number, need not identify a single observation.
_PROVIDER = r"^https?://(?:www\.)?(?:iedb|cedar)\.org/"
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


def _provider_source(frame: pd.DataFrame) -> pd.Series:
    allowed = ["", "iedb", "cedar"]
    source = frame["source"]
    if isinstance(source.dtype, pd.CategoricalDtype):
        # Normalize each category once instead of expanding millions of rows.
        labels = source.cat.categories
        eligible = labels[labels.astype("string").str.strip().isin(allowed)]
        return source.isna() | source.isin(eligible)
    return _text(frame, "source").isin(allowed)


def iedb_record_ids(iris: pd.Series, kind: str) -> pd.Series:
    """Extract exact IEDB or CEDAR identifiers, keeping the two namespaces distinct."""
    if kind not in {"assay", "reference"}:
        raise ValueError("Expected assay or reference")
    # Arrow avoids a Python regex per row. Keep even very long IDs as text.
    pattern = _PROVIDER + kind + r"/(?P<id>[1-9][0-9]*)/?$"
    matches = pc.extract_regex(pa.array(iris.astype("string").str.strip()), pattern=pattern)
    return pd.Series(pc.struct_field(matches, "id"), index=iris.index, dtype="string")


def _identities(frame: pd.DataFrame) -> pd.Series:
    if "assay_iri" in frame:
        assay = iedb_record_ids(frame["assay_iri"], "assay")
        if "source" in frame:
            assay = assay.where(_provider_source(frame))
        keys = "iedb:assay:" + assay
    else:
        keys = pd.Series(pd.NA, index=frame.index, dtype="string")
    if "source_sha256" in frame:
        digest = _text(frame, "source_sha256").str.lower()
        pinned = keys.isna() & digest.str.fullmatch(r"[0-9a-f]{64}")
        if "pinned_source_verified" in frame:
            pinned &= frame.pinned_source_verified.astype("boolean").fillna(False)
        # Use the strongest available locator for each remaining pinned row.
        for col in ("source_record_id", "source_row", "source_line_number"):
            if not pinned.any():
                break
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
            pinned &= ~valid
    if "reviewed_measurement_id" in frame:
        reviewed = _text(frame, "reviewed_measurement_id")
        selected = reviewed.ne("")
        if (selected & _text(frame, "reviewed_measurement_evidence").eq("")).any():
            raise ValueError("A reviewed measurement ID requires reviewed_measurement_evidence")
        keys.loc[selected] = "reviewed:" + reviewed[selected]
    if "source_resolution" in frame:
        keys = keys.mask(frame.source_resolution.isin(["generated_control", "unresolved"]))
    return keys


def _measurement_groups(frame: pd.DataFrame) -> tuple[pd.Series, pd.Index, pd.Series]:
    """Return identities, conflicting positions and compatible repeated groups."""
    # Positions are independent of potentially non-unique input index labels.
    rows = frame.reset_index(drop=True)
    keys = _identities(rows)
    candidates = keys[keys.notna() & keys.duplicated(keep=False)]
    if candidates.empty:
        return keys, candidates.index, candidates

    # Group by small integers instead of hashing the same strings for each
    # context field. One differing value withholds the entire identity.
    codes, identities = pd.factorize(candidates, sort=False)
    groups = pd.Series(codes, index=candidates.index)
    conflict = np.zeros(len(identities), dtype=bool)
    pinned = groups[candidates.str.startswith("sha256:")]
    automatic = groups[~candidates.str.startswith("reviewed:")]
    # A shared assay often spans distinct samples. Test that discriminator
    # first so wide tables can finish as soon as every group is withheld.
    for col in sorted(rows.columns, key=lambda name: name != "sample_id"):
        if col in _LOCATORS:
            continue
        if col in _RECORD_LOCATORS or col == "source":
            # An ambiguous local record ID cannot override another locator
            # from that file. A provider ID can span mirrored files.
            checked = pinned
        elif col in _REVIEW_LOCATORS:
            checked = automatic
        else:
            checked = groups
        # A few real copies can coexist with many sample conflicts. Skip
        # known conflicts for scalar fields. Keep object payloads together
        # because one unhashable value withholds the whole checked set.
        if conflict.any() and rows[col].dtype != object:
            checked = checked[~conflict[checked.to_numpy()]]
        if checked.empty:
            continue
        values = rows[col].iloc[checked.index]
        try:
            differences = values.groupby(checked, sort=False).nunique(dropna=False)
        except TypeError:
            # Nested payloads have no general exact equality convention. Keep
            # the records separate instead of comparing string renderings.
            conflict[checked.to_numpy()] = True
        else:
            conflict[differences.index[differences.gt(1)]] = True
        if conflict.all():
            break
    withheld = conflict[codes]
    return keys, groups.index[withheld], groups[~withheld]


def _observations(frame: pd.DataFrame) -> pd.DataFrame:
    if set(_ANNOTATIONS).issubset(frame):
        # A filter or a reorder may remove the original representative.
        # Recompute within the selected rows, never trust stale decisions.
        frame = frame.drop(columns=list(_ANNOTATIONS))
    if not frame.columns.is_unique or set(_ANNOTATIONS).intersection(frame):
        raise ValueError("Expected unique input columns without existing duplicate annotations")
    return frame


def annotate_measurement_duplicates(frame: pd.DataFrame) -> pd.DataFrame:
    """Return every row in order with a one-based representative row and copy count.

    A provider assay IRI, a SHA-256-scoped raw record, or a caller-reviewed
    identity with evidence is required. Supply full observations before any
    narrow projection. Unknown identities and conflicts each represent
    themselves. A different row ID alone never proves independence.
    """
    frame = _observations(frame)
    keys, conflict, groups = _measurement_groups(frame)
    keys.loc[conflict] = pd.NA
    status = pd.Series("unique", index=keys.index, dtype="string")
    status.loc[keys.isna()] = "unidentified"
    status.loc[conflict] = "conflict"
    representative = pd.Series(np.arange(1, len(frame) + 1), index=keys.index)
    counts = pd.Series(1, index=keys.index, dtype="int64")
    if not groups.empty:
        status.loc[groups.index] = "representative"
        status.loc[groups.index[groups.duplicated()]] = "duplicate"
        by_identity = representative.loc[groups.index].groupby(groups, sort=False)
        representative.loc[groups.index] = by_identity.transform("first")
        counts.loc[groups.index] = by_identity.transform("size")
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
    frame = _observations(frame)
    _, _, groups = _measurement_groups(frame)
    if groups.empty:
        return frame.copy(deep=False)
    keep = np.ones(len(frame), dtype=bool)
    keep[groups.index[groups.duplicated()]] = False
    return frame.iloc[keep]
