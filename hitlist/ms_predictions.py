"""Source-reported MS predictions, separate from measurement and genotype tables."""

from __future__ import annotations

import hashlib
import io
import re
from functools import cache
from pathlib import Path

import pandas as pd

from .curation_yaml import load_curation_yaml

_DATA = Path(__file__).with_name("data")
_IDENTITY = (
    "pmid",
    "source",
    "reference_iri",
    "assay_iri",
    "mhc_class",
    "mhc_species",
    "peptide",
    "peptide_modifications",
    "mhc_restriction",
)
_CONTEXT = ("provenance_id", "sample_id", "split_partition")
_CHECKS = (
    "reported_mhc_name_raw",
    "cell_name",
    "assay_location_in_reference",
    "assay_method",
    "qualitative_measurement",
    "mhc_restriction_evidence_code",
    "is_predicted_restriction",
    "restriction_evidence",
)
_OUTPUT = (
    *_IDENTITY,
    *_CONTEXT,
    "reported_mhc_name_raw",
    "cell_name",
    "mhc_restriction_evidence_code",
    "match_status",
    "observation_sheet",
    "observation_row",
    "source_form",
    "source_modified_sequence",
    "source_sample",
    "source_relation",
    "typing_sheet",
    "typing_row",
    "typing_raw",
    "predictor_list_raw",
    "prediction_sheet",
    "prediction_row",
    "prediction_id",
    "prediction_method",
    "prediction_raw",
    "predicted_molecule",
    "matches_reported_chain",
    "sample_compatibility",
    "sample_prediction",
    "typing_url",
    "observation_url",
    "prediction_url",
)


@cache
def _reviews():
    return load_curation_yaml(str(_DATA / "ms_prediction_reviews.yaml"))


def _table(spec, key):
    name = spec["file"]
    if Path(name).name != name:
        raise ValueError("Expected a bundled prediction table")
    raw = (_DATA / "supplementary" / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != spec["sha256"]:
        raise ValueError(f"MS prediction checksum mismatch for {name}")
    frame = pd.read_csv(
        io.BytesIO(raw),
        dtype=str,
        keep_default_na=False,
        compression="gzip" if name.endswith(".gz") else None,
    )
    if not frame[key].is_unique:
        raise ValueError(f"Duplicate {key} in {name}")
    return frame.set_index(key).to_dict("index")


def _tokens(value):
    return tuple(token.strip() for token in value.split(",") if token.strip())


def _chains(token):
    return tuple("HLA-" + part.replace("_", "*", 1).replace("_", ":") for part in token.split("__"))


def _molecule(token):
    """Only a single DR beta or an explicit DP/DQ alpha-beta pair is a prediction."""
    if not re.fullmatch(r"(?:DRB[1345]_\d+_\d+|D([PQ])A1_\d+_\d+__D\1B1_\d+_\d+)", token):
        raise ValueError(f"Invalid reported class II molecule {token!r}")
    first, *other = _chains(token)
    return first + "".join("/" + part.removeprefix("HLA-") for part in other)


@cache
def _index(pmid):
    study = _reviews()[pmid]
    samples = _table(study["samples"], "source_sample")
    for sample in samples.values():
        sample["typed"] = {c for t in _tokens(sample["typing_raw"]) for c in _chains(t)}
        # Preserve grouped names verbatim. Two alphas in one token do not
        # establish either individual alpha/beta molecule.
        sample["listed"] = set(_tokens(sample["predictor_list_raw"]))
    assays = _table(study["assays"], "assay_iri")
    for iri, assay in assays.items():
        labels = _tokens(assay["source_samples"])
        calls = _tokens(assay["predictions_raw"])
        matched = assay["match_status"] == "site_matched"
        if (
            matched != bool(labels)
            or matched != bool(assay["observation_row"])
            or not set(labels) <= samples.keys()
            or len(set(labels)) != len(labels)
            or len(set(calls)) != len(calls)
            or bool(calls) != bool(assay["prediction_row"])
            or (calls and not matched)
        ):
            raise ValueError(f"Inconsistent prediction evidence for {iri}")
        assay["labels"] = labels
        assay["calls"] = {token: _molecule(token) for token in calls}
    return samples, assays


def _matches(row, assay, study):
    """Reject drift in the submitted material, source, method or reported restriction."""
    for field in ("peptide", "peptide_modifications", "mhc_restriction"):
        if row[field] != assay[field]:
            return False
    for field in ("source", "reference_iri", "mhc_class", "mhc_species"):
        if row[field] != study[field]:
            return False
    predicted = assay["mhc_restriction_evidence_code"] == study["prediction_evidence"]
    # Legacy snapshots have no raw-name field. Re-exporting one creates a
    # nullable placeholder. The normalized restriction is always required.
    expected = {
        "is_predicted_restriction": predicted,
        "restriction_evidence": "predicted" if predicted else "unknown",
        "assay_method": study["assay_method"],
        "qualitative_measurement": study["qualitative_measurement"],
    }
    for field in _CHECKS:
        if field == "reported_mhc_name_raw" and row.get(field) is None:
            continue
        if field in row and row[field] != expected.get(field, assay.get(field)):
            return False
    return True


def _source_relation(cell, label, study):
    if not label or cell in study["nonspecific_sources"]:
        return "unspecified"
    sample = label.split("_HLA-")[0]
    if study["source_conflicts"].get(cell) == sample:
        return "name_conflict"
    return "same_name" if cell.split(" cell (")[0] == sample else "other_source"


def _links(row, pmid, assay, samples, study):
    books = study["workbooks"]
    base = {key: row.get(key) for key in (*_IDENTITY, *_CONTEXT)}
    base.update(
        pmid=pmid,
        reported_mhc_name_raw=assay["reported_mhc_name_raw"],
        cell_name=assay["cell_name"],
        mhc_restriction_evidence_code=assay["mhc_restriction_evidence_code"],
        match_status=assay["match_status"],
        observation_sheet=books["observations"]["sheet"],
        observation_row=assay["observation_row"] or None,
        source_form=assay["source_form"] or None,
        source_modified_sequence=assay["source_modified_sequence"] or None,
        prediction_sheet=books["predictions"]["sheet"],
        prediction_row=assay["prediction_row"] or None,
        typing_url=books["typing"]["url"],
        observation_url=books["observations"]["url"],
        prediction_url=books["predictions"]["url"],
    )
    for label in assay["labels"] or (None,):
        sample = samples.get(label, {})
        source = {
            key: sample.get(key)
            for key in ("typing_sheet", "typing_row", "typing_raw", "predictor_list_raw")
        }
        source["source_sample"] = label
        source["source_relation"] = _source_relation(assay["cell_name"], label, study)
        if not assay["calls"]:
            yield {
                **base,
                **source,
                "sample_compatibility": "no_prediction" if label else "unresolved",
            }
            continue
        for slot, (raw, molecule) in enumerate(assay["calls"].items(), 1):
            chains = _chains(raw)
            if not set(chains) <= sample["typed"]:
                status = "missing_chain"
            elif raw not in sample["listed"]:
                status = "typed_not_listed"
            else:
                status = "listed"
            yield {
                **base,
                **source,
                "prediction_id": f"{pmid}:S3:{assay['prediction_row']}:{slot}",
                "prediction_method": study["prediction_method"],
                "prediction_raw": raw,
                "predicted_molecule": molecule,
                "matches_reported_chain": len(chains) == 2
                and assay["reported_mhc_name_raw"] in chains,
                "sample_compatibility": status,
                "sample_prediction": molecule if status == "listed" else None,
            }


def expand_ms_prediction_evidence(observations: pd.DataFrame) -> pd.DataFrame:
    """Compare each published call with each source sample for matching MS facts.

    One output row is a comparison, never another observation. A listed
    sample_prediction belongs only to source_sample. It does not establish a
    restriction or identify the submitted sample. Count distinct prediction_id
    for source calls and distinct assay_iri for IEDB parents. Unresolved forms
    keep one parent row without a source assignment. Repeated mappings collapse.
    """
    records = []
    if set(_IDENTITY) <= set(observations):
        cols = [c for c in (*_IDENTITY, *_CONTEXT, *_CHECKS) if c in observations]
        for pmid, study in _reviews().items():
            mask = observations["pmid"].isin([pmid, str(pmid)])
            if not mask.any():
                continue
            samples, assays = _index(pmid)
            rows = observations.loc[mask, cols].drop_duplicates().astype(object)
            for row in rows.where(rows.notna(), None).to_dict("records"):
                assay = assays.get(row["assay_iri"])
                if assay and _matches(row, assay, study):
                    records.extend(_links(row, pmid, assay, samples, study))
    result = pd.DataFrame.from_records(records, columns=_OUTPUT)
    for field in ("typing_row", "observation_row", "prediction_row"):
        result[field] = result[field].astype("Int64")
    result["matches_reported_chain"] = result["matches_reported_chain"].astype("boolean")
    # This comparison table must never re-enter the measured MS selector,
    # including when the caller opts into predictions and modified peptides.
    result["evidence_kind"] = "ms_prediction_review"
    result["training_eligible"] = False
    result["is_predicted_restriction"] = result["prediction_id"].notna()
    return result.drop_duplicates(ignore_index=True)


def load_ms_prediction_evidence(
    *,
    bundle: str | Path | None = None,
    pmid: int | None = None,
) -> pd.DataFrame:
    """Read only reviewed studies and input fields from the local MS observations."""
    import pyarrow.parquet as pq

    from .dataset import bundle_path
    from .observations import observations_path

    studies = [p for p in _reviews() if pmid is None or p == pmid]
    if not studies:
        return expand_ms_prediction_evidence(pd.DataFrame())
    path = observations_path() if bundle is None else bundle_path("observations", bundle=bundle)
    schema = pq.read_schema(path)
    if not set(_IDENTITY) <= set(schema.names):
        return expand_ms_prediction_evidence(pd.DataFrame())
    if "string" in str(schema.field("pmid").type):
        studies = [str(p) for p in studies]
    cols = [c for c in (*_IDENTITY, *_CONTEXT, *_CHECKS) if c in schema.names]
    facts = pd.read_parquet(path, columns=cols, filters=[("pmid", "in", studies)])
    return expand_ms_prediction_evidence(facts)
