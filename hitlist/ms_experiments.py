"""Reviewed MS score cells, experiment memberships and project inventories.

A score belongs to a published row. A deposited assay can have several such
rows. A project inventory alone does not assign any raw file to an assay.
"""

from __future__ import annotations

import hashlib
import io
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from .curation_yaml import load_curation_yaml

_DATA = Path(__file__).with_name("data")
EXPERIMENT_INPUTS = (
    "source",
    "reference_iri",
    "assay_iri",
    "mhc_species",
    "mhc_class",
    "peptide",
    "peptide_modifications",
    "mhc_restriction",
)
EXPERIMENT_CHECKS = (
    "cell_name",
    "reported_mhc_name_raw",
    "restriction_evidence",
    "is_predicted_restriction",
    "assay_method",
    "qualitative_measurement",
    "mhc_restriction_evidence_code",
    "assay_location_in_reference",
)
EXPERIMENT_CONDITIONS = ("condition_status", "intervention_type", "intervention_types")


@cache
def _reviews():
    return load_curation_yaml(str(_DATA / "ms_experiment_reviews.yaml"))


def _read(spec, keys):
    name = spec["file"]
    if Path(name).name != name:
        raise ValueError("Expected a bundled MS experiment table")
    raw = (_DATA / "supplementary" / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != spec["sha256"]:
        raise ValueError(f"MS experiment checksum mismatch for {name}")
    frame = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False)
    if frame.duplicated(keys).any():
        raise ValueError(f"Duplicate MS evidence key in {name}")
    return frame


def load_ms_acquisition_files(pmid: int) -> pd.DataFrame:
    """Return source inventory rows. Count fractions separately from replicates."""
    study = _reviews()[pmid]
    spec = study["inventory"]
    key = spec.get("key", "raw_file")
    frame = _read(spec, [key])
    for col in frame.columns:
        if col.startswith("n_"):
            frame[col] = pd.to_numeric(frame[col], errors="raise").astype("int64")
    exp = spec.get("experiment")
    extra: dict[str, object] = {"pmid": pmid}
    if exp is not None:
        extra["experiment"] = exp
        extra["project"] = study["experiments"][exp]["project"]
    else:
        extra["project"] = spec["project"]
    if "project_pxd" in spec:
        extra["project_pxd"] = spec["project_pxd"]
    extra["project_url"] = spec["project_url"]
    if "proteomexchange_url" in spec:
        extra["proteomexchange_url"] = spec["proteomexchange_url"]
    extra["inventory_url"] = spec["source_url"]
    if conflict := study.get("conflicting_deposit"):
        extra["conflicting_accession"] = conflict["accession"]
        extra["conflicting_pxd"] = conflict["pxd"]
        extra["conflicting_project_url"] = conflict["project_url"]
    return frame.assign(**extra)


@cache
def _entries(pmid):
    from .ms_capture import _reviews as capture_reviews

    study = _reviews()[pmid]
    if "scores" not in study:
        raise KeyError(f"No MS experiment score table for PMID {pmid}")
    spec = study["scores"]
    examples = study["spectral_examples"]
    captures = {rule["class"]: rule for rule in capture_reviews()[pmid]["rules"]}
    entries = _read(spec, ["page", "score_row"])
    result = []
    for raw in entries.to_dict("records"):
        page, number, exp = (int(raw[k]) for k in ("page", "score_row", "experiment"))
        source = spec["pages"][page]
        run = study["experiments"][exp]
        cls = raw["mhc_class"]
        label = study["sample_aliases"].get(raw["sample_raw"], raw["sample_raw"])
        group, sep, suffix = label.rpartition(" ")
        if not sep or suffix not in {"A", "B"}:
            group, suffix = label, ""
        if cls != source["class"] or group not in run["groups"]:
            raise ValueError(f"Invalid experiment membership on page {page}, entry {number}")
        assay = int(raw["assay_iri"].rsplit("/", 1)[1])
        panel = examples["panels"].get(assay)
        result.append(
            {
                **raw,
                "pmid": pmid,
                "reference_iri": study["reference_iri"],
                "is_predicted_restriction": raw["restriction_evidence"] == "predicted",
                "source": study["source"],
                "mhc_species": study["mhc_species"],
                "assay_location_in_reference": "Table " + source["table"],
                "page": page,
                "score_row": number,
                "experiment": exp,
                "score_id": f"{pmid}:{source['table']}:p{page}:{number}",
                "score_url": f"{spec['source_url']}#page={page}",
                "score_name": study["score"],
                "score_scale": study["scale"],
                "score": float(raw["score_raw"]),
                "modification_review_hold": assay in spec["modification_holds"],
                "sample_group": group,
                "replicate": suffix or None,
                **study["groups"][group],
                "condition_reference": study["conditions"],
                "capture_clone": captures[cls]["clone"],
                "capture_locus": captures[cls]["locus"],
                "instrument": run["instrument"],
                "fragmentation": run.get("fragmentation"),
                "method_reference": study["methods"],
                "project": run.get("project"),
                "mean_peptide_fdr_pct": study["mean_peptide_fdr_pct"][cls],
                "fdr_reference": study["identification"],
                "spectral_example": f"{examples['figure']}{panel}" if panel else None,
                "evidence_kind": "ms_experiment_score",
                "training_eligible": False,
            }
        )
    return pd.DataFrame(result)


def load_ms_experiment_evidence(pmid: int, *, include_excluded: bool = False) -> pd.DataFrame:
    """Read one row per score, optionally including the historical MS exclusions.

    Count distinct assay_iri for parents. Spectral examples are illustrative
    at sequence scope. A missing example says nothing about validation.
    """
    frame = _entries(pmid)
    if not include_excluded:
        frame = frame[frame.exclusion_reason.eq("")]
    return frame.reset_index(drop=True).copy()


def _join(values):
    return ";".join(str(x) for x in values.dropna().unique())


@cache
def _parents(pmid):
    study = _reviews()[pmid]
    result = {}
    for iri, group in load_ms_experiment_evidence(pmid).groupby("assay_iri", sort=False):
        row = group.iloc[0]
        expected = {
            k: row[k] if k in row else study[k] for k in (*EXPERIMENT_INPUTS, *EXPERIMENT_CHECKS)
        }
        if any(group[k].nunique() != 1 for k in expected if k in group):
            raise ValueError(f"Inconsistent MS parent {iri}")
        complete = group.project.notna().all()
        status = "complete" if complete else "partial" if group.project.notna().any() else "outside"
        result[iri] = (
            expected,
            {
                "capture_experiments": ";".join(map(str, sorted(group.experiment.unique()))),
                "capture_material": _join(group.material.sort_values()),
                "capture_treatments": _join(group.sample_group.sort_values()),
                "capture_source_cells": _join(group.score_id),
                "capture_accession_status": status,
                "capture_accession": _join(group.project) if complete else "",
                "capture_instrument": _join(group.sort_values("experiment").instrument),
                "capture_fragmentation": _join(group.fragmentation)
                if group.fragmentation.notna().all()
                else "",
            },
        )
    return result


def _replace(frame, positions, values):
    from .curation import _replace_ms_values

    for key, value in values.items():
        if key in frame:
            series = value if isinstance(value, pd.Series) else pd.Series(value, index=positions)
            if key in {"capture_accession", "capture_fragmentation"}:
                present = series.ne("").to_numpy(dtype=bool)
                if present.any():
                    _replace_ms_values(frame, positions[present], key, series[present])
            else:
                _replace_ms_values(frame, positions, key, series)


def _summary(frame, positions, pmid, study):
    """Refresh only class-level facts, including legacy sample and arm metadata."""
    from .condition_categories import categorize_condition
    from .curation import load_pmid_overrides, parse_fdr_metadata

    # The stable condition ID describes the mixed parent. Only score rows
    # can establish the material and cytokine groups.
    (sample,) = load_pmid_overrides()[pmid]["ms_samples"]
    condition = sample["condition"]
    _replace(
        frame,
        positions,
        {
            "condition": condition,
            "perturbation": condition,
            "condition_category": categorize_condition(condition),
            "condition_reference": sample["condition_reference"],
            "condition_infection": "",
            **dict.fromkeys(EXPERIMENT_CONDITIONS, "mixed"),
        },
    )
    if "fdr" not in frame and "instrument" not in frame:
        return
    for cls, mean in study["mean_peptide_fdr_pct"].items():
        pos = positions[frame.mhc_class.iloc[positions].eq(cls).fillna(False).to_numpy(dtype=bool)]
        if not len(pos):
            continue
        fdr = f"{mean}% (class mean)"
        low, high, tier, level = parse_fdr_metadata(fdr, explicit_level="peptide")
        _replace(
            frame,
            pos,
            {
                "fdr": fdr,
                "fdr_min_pct": low,
                "fdr_max_pct": high,
                "fdr_tier": tier,
                "fdr_level": level,
                "proteomics_accessions": "",
                "genomics_accessions": "",
                "instrument": "",
                "instrument_type": "",
                "instrument_family": "unknown",
                "ms1_resolution_tier": "unknown",
                "fragmentation": "",
            },
        )


def scope_ms_experiments(
    frame: pd.DataFrame, *, samples: bool = False, export: bool = False
) -> None:
    """Overlay only attested experiment sets. Never select an arbitrary run or file."""
    from .curation import classify_instrument_family, classify_ms1_resolution_tier
    from .export import _classify_instrument

    if not {"pmid", "mhc_class"} <= set(frame):
        return
    for pmid, study in _reviews().items():
        if "scores" not in study:
            continue
        keys = [pmid] if pd.api.types.is_numeric_dtype(frame.pmid) else [pmid, str(pmid)]
        positions = np.flatnonzero(frame.pmid.isin(keys).to_numpy())
        if not len(positions):
            continue
        for key in ("source", "mhc_species", "reference_iri"):
            if key in frame:
                positions = positions[frame[key].iloc[positions].isin([study[key]]).to_numpy()]
        if not len(positions):
            continue
        _summary(frame, positions, pmid, study)
        if samples or not set(EXPERIMENT_INPUTS) <= set(frame):
            continue
        parents = _parents(pmid)
        fields = [*EXPERIMENT_INPUTS, *(k for k in EXPERIMENT_CHECKS if k in frame)]
        rows = frame.iloc[positions][fields].astype(object)
        matches = {}
        for pos, row in zip(
            positions, rows.where(rows.notna(), None).to_dict("records"), strict=True
        ):
            match = parents.get(row["assay_iri"])
            # A re-exported old bundle can have an empty raw-name placeholder.
            if row.get("reported_mhc_name_raw") is None:
                row.pop("reported_mhc_name_raw", None)
            if match and all(match[0][key] == value for key, value in row.items()):
                matches[pos] = match[1]
        if not matches:
            continue
        values = pd.DataFrame.from_dict(matches, orient="index")
        if export:
            values["proteomics_accessions"] = values.capture_accession
            values["instrument"] = values.capture_instrument
            values["instrument_type"] = values.instrument.map(_classify_instrument)
            values["instrument_family"] = values.instrument.map(classify_instrument_family)
            values["ms1_resolution_tier"] = values.instrument.map(classify_ms1_resolution_tier)
            values["fragmentation"] = values.capture_fragmentation
        _replace(frame, values.index.to_numpy(), values.to_dict("series"))
