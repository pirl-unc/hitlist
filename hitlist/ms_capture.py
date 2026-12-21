"""Observation-level immunocapture stages on pooled MS specimens (#1463)."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .curation import load_ms_acquisition, load_pmid_overrides

# The parent is sample_id. An antibody is not part of the specimen key.
_STAGE_FIELDS = (
    "stage",
    "order",
    "locus",
    "clone",
    "catalog",
    "catalog_reference",
    "accession",
    "reference",
    "pooling",
)
CAPTURE_COLUMNS = (
    "capture_id",
    *("capture_" + name for name in _STAGE_FIELDS),
    "capture_accession_status",
    "capture_treatments",
)
CAPTURE_CONTEXT = ("cell_name", "source_tissue", "assay_comments")
_EVIDENCE = "mhc_restriction_evidence_code"
_KEYS = ("mhc_species", "mhc_class", "mhc_restriction", _EVIDENCE, "source_tissue", "cell_name")
_RULE_KEYS = ("species", "mhc_class", "restriction", "evidence", "tissue", "cell")
CAPTURE_INPUTS = (*_KEYS, "assay_iri", "assay_location_in_reference", "assay_comments")
_ASSAY = re.compile(r"https?://(?:www\.)?iedb\.org/assay/([1-9]\d*)")
_DEPOSIT = re.compile(r"\b(?:MSV|PXD)\d+\b")


def validate_capture_stages(stages: list[dict]) -> None:
    """Reject ambiguous matchers or incomplete source references at load time."""
    allowed = (
        set(_RULE_KEYS)
        | set(_STAGE_FIELDS)
        | {"treatments", "conflicting_accession", "location_exceptions"}
    )
    if not isinstance(stages, list) or not stages:
        raise ValueError("Expected a nonempty ms_capture_stages list")
    seen = set()
    names = set()
    for stage in stages:
        if not isinstance(stage, dict) or set(stage) - allowed:
            raise ValueError("Invalid ms_capture_stages keys")
        key = tuple(stage.get(k) for k in _RULE_KEYS)
        if (
            not all(isinstance(v, str) and v.strip() for v in key)
            or key in seen
            or not stage.get("stage")
            or stage["stage"] in names
            or not stage.get("locus")
            or not stage.get("clone")
            or not stage["evidence"].endswith(" - " + stage["clone"])
            or not isinstance(stage.get("order"), int)
            or not 1 <= stage["order"] <= 255
            or not _DEPOSIT.fullmatch(stage.get("accession", ""))
            or not stage.get("reference", "").startswith("https://")
            or bool(stage.get("catalog")) != bool(stage.get("catalog_reference"))
            or not isinstance(stage.get("treatments", {}), dict)
            or not isinstance(stage.get("location_exceptions", {}), dict)
        ):
            raise ValueError("Ambiguous or incomplete MS capture stage")
        seen.add(key)
        names.add(stage["stage"])


def _studies(frame):
    if "pmid" not in frame:
        return
    for pmid, entry in load_pmid_overrides().items():
        if stages := entry.get("ms_capture_stages"):
            keys = [pmid] if pd.api.types.is_numeric_dtype(frame["pmid"]) else [pmid, str(pmid)]
            positions = np.flatnonzero(frame["pmid"].isin(keys).to_numpy())
            if len(positions):
                yield positions, stages


def scope_sample_captures(samples: pd.DataFrame) -> None:
    """Remove stale study-wide capture defaults even on old sample dimensions."""
    for positions, stages in _studies(samples):
        for field in ("ip_antibody", "proteomics_accessions", "mhc_capture_locus"):
            if field in samples:
                samples[field] = samples[field].astype("string")
        for pos in positions:
            row = samples.iloc[pos].dropna()
            matches = [
                s
                for s in stages
                if s["species"] == row.get("mhc_species")
                and s["mhc_class"] == row.get("mhc_class")
                and s["tissue"] == row.get("source_tissue")
            ]
            for field, attribute in (("ip_antibody", "clone"), ("mhc_capture_locus", "locus")):
                if field in samples:
                    samples.iat[pos, samples.columns.tolist().index(field)] = (
                        matches[0][attribute] if len(matches) == 1 else ""
                    )
            if "proteomics_accessions" in samples:
                acquisition = load_ms_acquisition()["pmids"].get(int(row["pmid"]), {})
                samples.iat[pos, samples.columns.tolist().index("proteomics_accessions")] = (
                    acquisition.get("proteomics_accessions", "") if matches else ""
                )


def attach_ms_captures(
    frame: pd.DataFrame, *, export: bool = False, streaming: bool = False
) -> None:
    """Match one reviewed capture to an observation. Missing evidence stays missing.

    Preserve the assay locator and evidence IRI verbatim. In particular, a
    verified project accession is not evidence of a per-file identification.
    Only process the targeted positions, including on non-unique indexes.
    """
    studies = list(_studies(frame))
    if not studies and not streaming:
        return
    records = []
    for positions, stages in studies:
        rules = {tuple(s[k] for k in _RULE_KEYS): s for s in stages}
        fields = CAPTURE_INPUTS
        subset = frame[[c for c in fields if c in frame]].iloc[positions].reindex(columns=fields)
        for pos, values in zip(
            positions,
            subset.astype("string").fillna("").itertuples(index=False, name=None),
            strict=True,
        ):
            spec = rules.get(values[:-3])
            iri, location, comment = values[-3:]
            match = _ASSAY.fullmatch(iri)
            if not spec or not match:
                continue
            number = int(match[1])
            accessions = _DEPOSIT.findall(location)
            if accessions == [spec["accession"]]:
                status = "reported"
            elif accessions == [spec.get("conflicting_accession")]:
                status = "reported_conflict"
            elif location and spec.get("location_exceptions", {}).get(number) == location:
                status = "study_only"
            else:
                continue
            records.append(
                {
                    "_position": pos,
                    "capture_id": f"iedb:assay:{number}|capture:{spec['stage']}",
                    **{"capture_" + k: spec.get(k) for k in _STAGE_FIELDS},
                    "capture_accession_status": status,
                    "capture_treatments": spec.get("treatments", {}).get(" ".join(comment.split())),
                }
            )
    # Sparse categoricals keep the full observation index compact. Streaming
    # Parquet batches need stable string types even with no matches.
    annotations = pd.DataFrame.from_records(
        records, columns=["_position", *CAPTURE_COLUMNS]
    ).set_index("_position")
    for name in CAPTURE_COLUMNS:
        dtype = "UInt8" if name == "capture_order" else ("string" if streaming else "category")
        frame[name] = annotations[name].astype(dtype).reindex(pd.RangeIndex(len(frame))).array
    if export:
        for name, child in (
            ("ip_antibody", "capture_clone"),
            ("mhc_capture_locus", "capture_locus"),
        ):
            if name not in frame:
                continue
            for positions, _ in studies:
                frame[name] = frame[name].astype("string")
                frame.iloc[positions, frame.columns.tolist().index(name)] = (
                    frame[child].iloc[positions].astype("string").fillna("").array
                )
