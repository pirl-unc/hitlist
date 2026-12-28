"""Source-reported MS predictions, separate from measurement and genotype tables."""

from __future__ import annotations

import hashlib
import io
import re
from functools import cache
from pathlib import Path

import numpy as np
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
_SCORES = ("source_pep", "source_score", "source_delta_score", "source_localization_probability")
_OUTPUT = (
    *_IDENTITY,
    *_CONTEXT,
    "reported_mhc_name_raw",
    "cell_name",
    "mhc_restriction_evidence_code",
    "match_status",
    "material_match",
    "material_mismatch_reason",
    "role",
    *_SCORES,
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
    "predictor_catalog_supported",
    "s1_grouped_token_match",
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
    path = _DATA / "supplementary" / name
    if not path.is_file():
        from .downloads import EXTERNAL_DATA_ASSETS, packaged_or_fetched

        if name in EXTERNAL_DATA_ASSETS:
            path = packaged_or_fetched(path, name)
    raw = path.read_bytes()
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


CONFIDENCE_INPUTS = (*_IDENTITY, *_CHECKS)
_CONFIDENCE_DEFAULTS = {
    "ms_pep": float("nan"),
    "ms_localization_probability": float("nan"),
    "ms_id_evidence": "unreported",
    "ms_confidence_source": "",
}
CONFIDENCE_COLUMNS = tuple(_CONFIDENCE_DEFAULTS)


@cache
def _form_index(pmid):
    forms = _table(_reviews()[pmid]["forms"], "form_id")
    for form in forms.values():
        for key in _SCORES:
            form[key] = float(form[key])
    return forms


def _origin(review, sample, label):
    """Resolve the published arm, independently of the IEDB cell description."""
    origin = review["origins"][sample["typing_sheet"]].copy()
    captures = origin.pop("captures", {})
    hold = origin.pop("inventory_holds", {}).get(label)
    resolution = origin.pop("inventory_resolutions", {}).get(label)
    if captures:
        origin.update(captures[label.rsplit("_", 1)[1]])
    if hold:
        # Keep the S1 scope, but do not borrow a clone or instrument from
        # another donor, a similarly named file or the other capture arm.
        for key in ("capture_clone", "capture_catalog", "capture_reference", "instrument"):
            origin.pop(key, None)
        origin["instrument_scope"] = hold
        origin["inventory_audit_status"] = hold
        origin["canonical_individual"] = None
    elif resolution:
        origin["inventory_audit_status"] = resolution["status"]
        origin["canonical_individual"] = resolution.get("canonical_individual")
    else:
        origin["inventory_audit_status"] = (
            "sdrf_matched" if origin.get("instrument_scope") == "arm_inventory" else "project_level"
        )
        origin["canonical_individual"] = None
    return origin


def load_ms_source_memberships(pmid: int, *, role: str = "discovery") -> pd.DataFrame:
    """Read one row per reported form and sample, including unlinked forms.

    The key is (pmid, role, observation_row, source_sample). Scores describe
    the whole published form row. An instrument at project or arm scope
    cannot establish the raw file for that form. Validation is opt-in.
    """
    if role not in {"discovery", "validation"}:
        raise ValueError("Select discovery or validation")
    study = _reviews()[pmid]
    review = study["reanalysis"]
    books = study["workbooks"]
    sheet = books["observations"]["sheet"] if role == "discovery" else review["validation_sheet"]
    typing_holds = set(review.get("validation_typing_holds", ()))
    samples, _ = _index(pmid)
    rows = []
    for key, form in _form_index(pmid).items():
        arm, number = key.split(":")
        if arm != role:
            continue
        below_delta = form["source_delta_score"] < review["delta_score_min"]
        for label in _tokens(form["source_samples"]):
            sample = samples[label]
            if (sample["typing_sheet"] == review["validation_sheet"]) != (role == "validation"):
                raise ValueError(f"Cross-role source label {label}")
            rows.append(
                {
                    "pmid": pmid,
                    "role": role,
                    "observation_sheet": sheet,
                    "observation_row": int(number),
                    **form,
                    "source_sample": label,
                    "typing_sheet": sample["typing_sheet"],
                    "typing_row": sample["typing_row"] or None,
                    "typing_raw": sample["typing_raw"] or None,
                    "typing_status": "duplicate_label_hold"
                    if label in typing_holds
                    else "resolved",
                    "typing_url": books["typing"]["url"],
                    "observation_url": books["observations"]["url"],
                    **_origin(review, sample, label),
                    "reanalysis_methods": review["methods"],
                    "reanalysis_software": review["software"],
                    "variable_modifications": review["variable_modifications"],
                    "score_min": review["score_min"],
                    "delta_score_min": review["delta_score_min"],
                    "peptide_fdr_pct": review["peptide_fdr_pct"],
                    "localization_exclusive_min": review["localization_exclusive_min"],
                    "below_delta_min": below_delta,
                    "delta_cutoff_status": (
                        "below_stated_cutoff" if below_delta else "meets_stated_cutoff"
                    ),
                    "evidence_kind": "ms_source_membership",
                    "training_eligible": False,
                }
            )
    result = pd.DataFrame(rows)
    result["typing_row"] = result["typing_row"].astype("Int64")
    return result


def refresh_reanalysis_samples(samples: pd.DataFrame) -> None:
    """Recompute the common search and remove obsolete study-wide acquisitions."""
    from .curation import _replace_ms_values, load_ms_acquisition
    from .export import _acq_record

    if "pmid" not in samples:
        return
    for pmid in _reviews():
        positions = np.flatnonzero(samples.pmid.isin([pmid, str(pmid)]).to_numpy())
        if not len(positions):
            continue
        common = _acq_record({}, load_ms_acquisition()["pmids"][pmid])
        if common is None:
            raise ValueError(f"No shared reanalysis metadata for {pmid}")
        for key, value in common.items():
            if key in samples:
                _replace_ms_values(samples, positions, key, pd.Series(value, index=positions))


def attach_ms_confidence(frame: pd.DataFrame) -> None:
    """Project reviewed discovery values in place, once per matching parent.

    Keep unrelated evidence intact. Never transfer from a base-only join,
    a partial modification match, or an external validation sheet.
    """
    from .curation import _replace_ms_values

    for col, default in _CONFIDENCE_DEFAULTS.items():
        if col not in frame:
            frame[col] = default
    if not set(_IDENTITY) <= set(frame):
        return
    fields = [field for field in CONFIDENCE_INPUTS if field in frame]
    for pmid, study in _reviews().items():
        keys = [pmid] if pd.api.types.is_numeric_dtype(frame.pmid) else [pmid, str(pmid)]
        positions = np.flatnonzero(frame.pmid.isin(keys).to_numpy())
        if not len(positions):
            continue
        _, assays = _index(pmid)
        subset = frame.iloc[positions][fields].astype(object)
        matched = []
        for pos, row in zip(
            positions, subset.where(subset.notna(), None).to_dict("records"), strict=True
        ):
            assay = assays.get(row["assay_iri"])
            if assay and assay["material_match"] == "True" and _matches(row, assay, study):
                matched.append((pos, assay))
        if not matched:
            continue
        indices, records = zip(*matched, strict=True)
        values = pd.DataFrame(
            [
                {
                    "ms_pep": record["source_pep"],
                    "ms_localization_probability": record["source_localization_probability"],
                    "ms_id_evidence": "msms",
                    "ms_confidence_source": f"{pmid}:S2:discovery:{record['observation_row']}",
                }
                for record in records
            ]
        )
        for col in CONFIDENCE_COLUMNS:
            _replace_ms_values(frame, list(indices), col, values[col])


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
        if matched:
            form = _form_index(pmid)["discovery:" + assay["observation_row"]]
            if any(
                assay[k] != form[k]
                for k in ("source_form", "source_modified_sequence", "source_samples")
            ):
                raise ValueError(f"Conflicting discovery form for {iri}")
            assay.update(form)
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


def _material_mismatch_reason(assay):
    if assay["match_status"] != "site_matched" or assay["material_match"] == "True":
        return None
    if "(ac)" in (assay.get("source_modified_sequence") or ""):
        return "unrepresented_protein_nterm_acetylation"
    return "unmatched_modification_pattern"


def _has_grouped_token_match(raw_prediction, listed_tokens):
    """Report whether an S1 3+ chain token contains all parts of a 2-chain S3 call.

    This is purely diagnostic (#1671): never split a grouped token into assumed
    heterodimers or promote sample_compatibility out of typed_not_listed.
    """
    parts = raw_prediction.split("__")
    if len(parts) != 2:
        return False
    return any(
        token.count("__") >= 2 and all(part in token.split("__") for part in parts)
        for token in listed_tokens
    )


def _links(row, pmid, assay, samples, study):
    books = study["workbooks"]
    catalog_alleles = set(study.get("predictor_catalog", {}).get("alleles", ()))
    base = {key: row.get(key) for key in (*_IDENTITY, *_CONTEXT)}
    base.update(
        pmid=pmid,
        reported_mhc_name_raw=assay["reported_mhc_name_raw"],
        cell_name=assay["cell_name"],
        mhc_restriction_evidence_code=assay["mhc_restriction_evidence_code"],
        match_status=assay["match_status"],
        material_match=assay["material_match"] == "True",
        material_mismatch_reason=_material_mismatch_reason(assay),
        role="discovery" if assay["observation_row"] else None,
        **{field: assay.get(field) for field in _SCORES},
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
                "predictor_catalog_supported": raw in catalog_alleles if catalog_alleles else None,
                "s1_grouped_token_match": (
                    status == "typed_not_listed" and _has_grouped_token_match(raw, sample["listed"])
                ),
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
    for field in (
        "matches_reported_chain",
        "predictor_catalog_supported",
        "s1_grouped_token_match",
    ):
        result[field] = result[field].astype("boolean")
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
