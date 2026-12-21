"""Reviewed MS target identities and plotted patient memberships.

An IEDB parent, a target in the source and a patient detection are different
units. Never explode a patient plot into additional ligand measurements.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from .curation_yaml import load_curation_yaml

TARGET_INPUTS = (
    "pmid",
    "source",
    "assay_iri",
    "reference_iri",
    "assay_method",
    "assay_location_in_reference",
    "peptide",
    "mhc_restriction_evidence_code",
    "mhc_class",
    "mhc_class_reported",
    "mhc_restriction",
    "reported_mhc_name_raw",
    "mhc_species",
    "iedb_modifications",
    "peptide_modifications",
    "qualitative_measurement",
)
_MARKS = {"D": "detected", "U": "unmarked", "X": "unavailable"}


@cache
def _studies():
    studies = load_curation_yaml(str(Path(__file__).with_name("data") / "ms_target_reviews.yaml"))
    for pmid, spec in studies.items():
        labels = [label for _, label, *_ in spec["targets"]]
        if len(set(labels)) != len(labels):
            raise ValueError(f"Duplicate MS target for PMID {pmid}")
        for patient, (selected, marks) in spec["patients"].items():
            targets = selected + spec["shared_targets"]
            if (
                len(selected) != len(spec["shared_targets"])
                or not selected
                or len(targets) != len(marks)
                or len(set(targets)) != len(targets)
                or set(targets) - set(labels)
                or set(marks) - _MARKS.keys()
                or ("X" in marks and set(marks) != {"X"})
            ):
                raise ValueError(f"Invalid MS selection for PMID {pmid}, {patient}")
    return studies


@cache
def target_index():
    records = {}
    for pmid, spec in _studies().items():
        for assay_id, label, cls, peptide, length in spec["targets"]:
            iri = f"http://www.iedb.org/assay/{assay_id}"
            if iri in records or cls not in spec["classes"]:
                raise ValueError(f"Invalid or duplicate MS target {iri}")
            info = spec["classes"][cls]
            records[iri] = {
                "pmid": pmid,
                "label": label,
                "peptide": peptide,
                "printed_length": length,
                "class": cls,
                "restriction": info["restriction"],
                "evidence": "Elution with MHC specific antibody - " + info["evidence"],
            }
    return records


def match_target(iri, pmid, source, reference, method, location, peptide, evidence):
    target = target_index().get(iri)
    if not target or source != "iedb" or pmid not in (target["pmid"], str(target["pmid"])):
        return None
    spec = _studies()[target["pmid"]]
    if (reference, method, location, peptide, evidence) != (
        spec["reference_iri"],
        spec["assay_method"],
        spec["figure"],
        target["peptide"],
        target["evidence"],
    ):
        return None
    return target


def corrected_target(
    iri, pmid, source, reference, method, location, peptide, evidence, reported_class, raw
):
    target = match_target(iri, pmid, source, reference, method, location, peptide, evidence)
    if target:
        spec = _studies()[target["pmid"]]
        if target["class"] != reported_class and (reported_class, raw) == (
            spec["reported_class"],
            spec["reported_restriction"],
        ):
            return target
    return None


def incoming_targets(cls=None):
    """Assays to include alongside stored predicates on a pre-review bundle."""
    return [
        iri
        for iri, target in target_index().items()
        if target["class"] != _studies()[target["pmid"]]["reported_class"]
        and (cls is None or target["class"] == cls)
    ]


def _matches(frame):
    if "assay_iri" not in frame:
        return
    pos = np.flatnonzero(frame["assay_iri"].isin(target_index()).to_numpy())
    if not len(pos):
        return
    rows = frame.iloc[pos].astype(object)
    for idx, row in zip(pos, rows.where(rows.notna(), None).to_dict("records"), strict=True):
        target = match_target(
            row["assay_iri"],
            row.get("pmid"),
            row.get("source"),
            row.get("reference_iri"),
            row.get("assay_method"),
            row.get("assay_location_in_reference"),
            row.get("peptide"),
            row.get("mhc_restriction_evidence_code"),
        )
        if (
            not target
            or row.get("peptide_modifications")
            or row.get("iedb_modifications")
            or row.get("qualitative_measurement") != "Positive"
        ):
            continue
        spec = _studies()[target["pmid"]]
        original = (spec["reported_class"], spec["reported_restriction"])
        current = (row.get("mhc_class"), row.get("mhc_restriction"))
        expected = (target["class"], target["restriction"])
        reported = (
            row.get("mhc_class_reported") or current[0],
            row.get("reported_mhc_name_raw") or original[1],
        )
        if current in (original, expected) and reported in (original, expected):
            yield idx, row, target, spec


def apply_ms_targets(frame: pd.DataFrame) -> None:
    """Apply the same reviewed class before class filters and legacy sample joins."""
    from .bundle_tables import _compute_sample_ids_with_patterns
    from .curation import _replace_ms_values

    matches = list(_matches(frame))
    if not matches:
        return
    if "reported_mhc_name_raw" not in frame:
        frame["reported_mhc_name_raw"] = pd.Series(pd.NA, index=frame.index, dtype="string")
    changed = []
    for idx, row, target, spec in matches:
        if row["mhc_class"] == target["class"]:
            if (
                not row.get("reported_mhc_name_raw")
                and row.get("mhc_class_reported") == spec["reported_class"]
            ):
                _replace_ms_values(
                    frame, [idx], "reported_mhc_name_raw", spec["reported_restriction"]
                )
            continue
        changed.append(idx)
        for field, value in (
            ("reported_mhc_name_raw", spec["reported_restriction"]),
            ("mhc_class_reported", spec["reported_class"]),
            ("mhc_class", target["class"]),
            ("mhc_restriction", target["restriction"]),
            ("mhc_class_source", "reviewed_target"),
        ):
            if field in frame:
                _replace_ms_values(frame, [idx], field, value)
    if "capture_status" in frame or "capture_clone" in frame:
        from .ms_capture import refresh_stored_captures

        refresh_stored_captures(frame, [idx for idx, *_ in matches])
    if changed:
        if "mhc_class_corrected" in frame:
            frame.iloc[changed, frame.columns.tolist().index("mhc_class_corrected")] = True
        if "sample_id" in frame:
            # Reviewed targets are unconditioned parent observations. Patient
            # identifiers belong only to the separately expanded memberships.
            ids, *_ = _compute_sample_ids_with_patterns(
                frame.iloc[changed], include_curated_conditions=False
            )
            _replace_ms_values(frame, changed, "sample_id", ids)


def expand_ms_target_memberships(observations: pd.DataFrame) -> pd.DataFrame:
    """Return one row per selected patient/target cell, including unavailable MS.

    Scope a detection to the published target. Neither a blank nor unavailable
    MS provides a negative measurement. Unselected targets have no plot cell.
    """
    columns = [
        "pmid",
        "assay_iri",
        "provenance_id",
        "sample_id",
        "mhc_class",
        "target_id",
        "target_sequence",
        "printed_length",
        "patient_id",
        "ms_performed",
        "detection_status",
        "source_figure",
        "figure_row",
        "source_table",
        "project_accession",
    ]
    records = []
    if "sample_id" in observations:
        observations = observations.copy(deep=False)
        apply_ms_targets(observations)
    for _, row, target, spec in _matches(observations):
        width = len(spec["shared_targets"])
        for block, (patient, (selected, marks)) in enumerate(spec["patients"].items()):
            labels = selected + spec["shared_targets"]
            if target["label"] not in labels:
                continue
            slot = labels.index(target["label"])
            mark = marks[slot]
            records.append(
                [
                    target["pmid"],
                    row["assay_iri"],
                    row.get("provenance_id"),
                    row.get("sample_id"),
                    target["class"],
                    target["label"],
                    target["peptide"],
                    target["printed_length"],
                    patient,
                    mark != "X",
                    _MARKS[mark],
                    spec["supplement"] + "#page=" + str(spec["figure_page"]),
                    block * width + slot % width + 1,
                    spec["supplement"] + "#page=" + str(spec["table_page"]),
                    spec["project"],
                ]
            )
    return pd.DataFrame(records, columns=columns).drop_duplicates(ignore_index=True)


def ms_acquisition_paths(pmid: int) -> pd.DataFrame:
    """Possible instrument/search paths at study and class scope, never inferred file assignments."""
    columns = [
        "pmid",
        "project_accession",
        "mhc_class",
        "instrument",
        "workflow",
        "search_engine",
        "fdr_pct",
        "source",
    ]
    records = []
    if spec := _studies().get(pmid):
        for path in spec["acquisitions"]:
            for cls, fdr in path["fdr_pct"].items():
                records.append(
                    [
                        pmid,
                        spec["project"],
                        cls,
                        path["instrument"],
                        path["workflow"],
                        path["search_engine"],
                        fdr,
                        spec["supplement"] + "#page=6",
                    ]
                )
    return pd.DataFrame(records, columns=columns)


def refresh_target_samples(samples: pd.DataFrame, observations: Path) -> pd.DataFrame:
    """Split stale class-pooled parents using the original facts, preserving context."""
    import pyarrow.parquet as pq

    from .bundle_tables import build_samples_table

    if not {"sample_id", "pmid", "mhc_class"} <= set(samples) or not observations.is_file():
        return samples
    pmids = pd.to_numeric(samples["pmid"], errors="coerce")
    affected = pmids[pmids.isin(_studies())].dropna().unique().tolist()
    if not affected:
        return samples
    schema = pq.read_schema(observations)
    if not {"pmid", "assay_iri", "sample_id"} <= set(schema.names):
        return samples
    if "string" in str(schema.field("pmid").type):
        affected = [str(int(p)) for p in affected]
    facts = pd.read_parquet(observations, filters=[("pmid", "in", affected)])
    before = facts["sample_id"].astype("string")
    apply_ms_targets(facts)
    moved = before.ne(facts["sample_id"].astype("string"))
    if not moved.any():
        return samples
    impacted = before[moved].unique()
    keep = before.isin(impacted) | facts["sample_id"].isin(facts.loc[moved, "sample_id"])
    affected_facts = facts.loc[keep]
    flanks_path = observations.with_name("primary_flanks.parquet")
    flanks = None
    if flanks_path.exists():
        flanks = pd.read_parquet(
            flanks_path, filters=[("peptide", "in", affected_facts.peptide.unique().tolist())]
        )
    rebuilt = build_samples_table(affected_facts, primary_flanks=flanks)
    # Expression and bulk availability were computed with the archived resource
    # set. The class split does not create a new biological source.
    old = samples.set_index("sample_id")
    parents = before[keep].groupby(affected_facts["sample_id"], observed=True).first()
    inherited = old.reindex(rebuilt.sample_id.map(parents)).reset_index(drop=True)
    for col in inherited:
        if col not in rebuilt or str(col).startswith(("expression_", "has_line_", "has_bulk_")):
            rebuilt[col] = inherited[col]
    rest = samples.loc[~samples.sample_id.isin([*impacted, *rebuilt.sample_id])]
    return pd.concat([rest, rebuilt.reindex(columns=samples.columns)], ignore_index=True)
