"""Observation-level immunocapture stages on pooled MS specimens (#1463)."""

from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .curation import load_ms_acquisition, load_pmid_overrides
from .curation_yaml import load_curation_yaml
from .ms_experiments import EXPERIMENT_CHECKS, EXPERIMENT_INPUTS, scope_ms_experiments

# The parent is sample_id. An antibody is not part of the specimen key.
_STAGE_FIELDS = (
    "stage",
    "order",
    "locus",
    "clone",
    "catalog",
    "catalog_reference",
    "accession",
    "accession_pxd",
    "reference",
    "pooling",
)
_STAGE_COLUMNS = (
    "capture_id",
    *("capture_" + name for name in _STAGE_FIELDS),
    "capture_accession_status",
    "capture_conflicting_accession",
    "capture_conflicting_pxd",
    "capture_conflicting_reference",
    "capture_treatments",
    "capture_experiments",
)
CAPTURE_CONTEXT = ("cell_name", "source_tissue", "assay_comments", "supplementary_file")
_EVIDENCE = "mhc_restriction_evidence_code"
_KEYS = ("mhc_species", "mhc_class", "mhc_restriction", _EVIDENCE, "source_tissue", "cell_name")
_RULE_KEYS = ("species", "mhc_class", "restriction", "evidence", "tissue", "cell")
_STAGE_INPUTS = (
    *_KEYS,
    "assay_iri",
    "assay_location_in_reference",
    "assay_comments",
    "source",
    "source_organism",
    "disease",
)
_ASSAY = re.compile(r"https?://(?:www\.)?iedb\.org/assay/([1-9]\d*)")
_DEPOSIT = re.compile(r"\b(?:MSV|PXD)\d+\b")


# Capture review is independent of sample attribution. A rule describes one
# preparation, never a restriction or a reason to alter the sample key.
_ROLE_FIELDS = (
    "clone",
    "locus",
    "order",
    "reference",
    "status",
    "reported_reagent",
    "matrix",
    "tag",
    "hybridoma",
    "alternatives",
    "material",
    "other_roles",
    "instrument",
    "search_engine",
    "fragmentation",
)
SAMPLE_CAPTURE_COLUMNS = tuple("capture_" + field for field in _ROLE_FIELDS)
_SELECTORS = {
    "class": "mhc_class",
    "species": "mhc_species",
    "source": "source",
    "cell": "cell_name",
    "restriction": "mhc_restriction",
    "restriction_prefix": "mhc_restriction",
    "evidence": _EVIDENCE,
    "file": "supplementary_file",
    "condition_prefix": "condition_id",
}
_DETAIL = {"cell", "restriction", "restriction_prefix", "evidence", "file"}
_ROLE_INPUTS = (
    *dict.fromkeys(_SELECTORS.values()),
    "assay_iri",
    "peptide",
    "peptide_modifications",
    "attributed_sample_label",
)
_ACQUISITION = ("instrument", "search_engine", "fragmentation")


def _validate_roles(data):
    allowed = {
        "reference",
        "other_roles",
        "rules",
        "stock_references",
        "membership",
        "material_comments",
        *_ACQUISITION,
    }
    fields = {
        "clone",
        "matrix",
        "tag",
        "hybridoma",
        "reported",
        "reference",
        "alternatives",
        "material",
        "locus",
        "order",
    }
    for pmid, entry in data.items():
        if (
            not isinstance(pmid, int)
            or not isinstance(entry, dict)
            or set(entry) - allowed
            or not entry.get("reference", "").startswith("https://")
            or not isinstance(entry.get("rules"), list)
        ):
            raise ValueError(f"Invalid MS capture review for PMID {pmid}")
        if (spec := entry.get("membership")) and (
            not isinstance(spec, dict)
            or set(spec) != {"file", "sha256", "source_sha256"}
            or not all(
                re.fullmatch("[0-9a-f]{64}", spec[name]) for name in ("sha256", "source_sha256")
            )
        ):
            raise ValueError(f"Invalid capture membership for PMID {pmid}")
        if materials := entry.get("material_comments"):
            if not all(materials.get(k) for k in ("prefix", "suffix", "groups")):
                raise ValueError(f"Invalid material comment review for PMID {pmid}")
            labels = [label for group in materials["groups"].values() for label in group]
            if len(labels) != len(set(labels)):
                raise ValueError(f"Ambiguous material label for PMID {pmid}")
        seen = set()
        for rule in entry["rules"]:
            if not isinstance(rule, dict) or set(rule) - fields - set(_SELECTORS):
                raise ValueError(f"Unknown capture fields for PMID {pmid}")
            key = tuple(rule.get(k) for k in _SELECTORS)
            if (
                rule.get("class") not in ("I", "II", "non-classical")
                or not rule.get("species")
                or key in seen
                or any(
                    not isinstance(v, str) or not v.strip() for k, v in rule.items() if k != "order"
                )
                or not isinstance(rule.get("order", 1), int)
                or not 1 <= rule.get("order", 1) <= 255
                or sum(bool(rule.get(k)) for k in ("clone", "tag", "alternatives")) != 1
                or ("tag" in rule and "matrix" not in rule)
            ):
                raise ValueError(f"Invalid or duplicate MS capture rule for PMID {pmid}")
            seen.add(key)


@lru_cache(maxsize=1)
def _reviews():
    result = load_curation_yaml(str(Path(__file__).with_name("data") / "ms_capture_roles.yaml"))
    _validate_roles(result)
    return result


@lru_cache(maxsize=4)
def _membership_table(filename, digest):
    if Path(filename).name != filename:
        raise ValueError(f"Invalid MS capture membership checksum for {filename}")
    path = Path(__file__).with_name("data") / "supplementary" / filename
    if not path.is_file():
        from .downloads import EXTERNAL_DATA_ASSETS, packaged_or_fetched

        if filename in EXTERNAL_DATA_ASSETS:
            path = packaged_or_fetched(path, filename)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Invalid MS capture membership checksum for {filename}")
    table = pd.read_csv(path, dtype="string", keep_default_na=False).set_index("assay_id")
    if not table.index.is_unique:
        raise ValueError(f"Duplicate capture assay IDs in {filename}")
    return table


def _match_memberships(rows, spec):
    """Check the deposited antibody and material before exposing workbook cells."""
    table = _membership_table(spec["file"], spec["sha256"])
    ids = rows["assay_iri"].astype("string").str.extract("^" + _ASSAY.pattern + "$", expand=False)
    receipt = table.reindex(ids).set_axis(rows.index)
    ok = (
        rows["peptide"].eq(receipt["peptide"])
        & rows["peptide_modifications"].fillna("").eq(receipt["peptide_modifications"])
        & rows[_EVIDENCE].eq("Elution with MHC specific antibody - " + receipt["antibody"])
    )
    return receipt["source_cells"].where(ok)


def _role_metadata(entry, rule):
    if rule.get("clone"):
        status = "panel" if ";" in rule["clone"] else "antibody"
    elif "alternatives" in rule:
        status = "alternatives"
    elif "tag" in rule:
        status = "tag_affinity"
    else:
        status = "unresolved"
    values = {
        **entry,
        **rule,
        "status": status,
        "reported_reagent": rule.get("reported", rule.get("clone")),
    }
    if not rule:
        # Withhold run metadata if this material did not resolve.
        values.update({field: "" for field in _ACQUISITION if field in entry})
    return {f"capture_{k}": values.get(k) for k in _ROLE_FIELDS}


def _matches(rows, rule, *, curated):
    keep = np.ones(len(rows), dtype=bool)
    for name, col in _SELECTORS.items():
        if name not in rule:
            continue
        if curated and (
            name == "source" or (name in ("file", "cell") and "condition_prefix" in rule)
        ):
            continue
        if name == "condition_prefix" and not curated and ("cell" in rule or "file" in rule):
            continue
        if col not in rows:
            return np.zeros(len(rows), dtype=bool)
        expected = rule[name]
        if name == "evidence":
            expected = "Elution with MHC specific antibody - " + expected
        if name.endswith("_prefix"):
            match = rows[col].astype("string").str.startswith(expected, na=False)
        else:
            match = rows[col].eq(expected)
        keep &= match.to_numpy(dtype=bool, na_value=False)
    return keep


def _role_codes(frame, *, curated=False):
    """Encode distinct assignments once. Use positions even on duplicated indexes."""
    reviews = _reviews()
    codes = np.full(len(frame), -1, dtype=np.int16)
    metadata = []
    cells = pd.Series(dtype="string")
    if "pmid" not in frame:
        return codes, metadata, cells
    numbers = pd.to_numeric(frame["pmid"], errors="coerce")
    positions = np.flatnonzero(numbers.isin(reviews).to_numpy())
    for pmid, idx in (
        numbers.iloc[positions].groupby(numbers.iloc[positions], sort=False).indices.items()
    ):
        entry = reviews[pmid]
        pos = positions[idx]
        codes[pos] = len(metadata)
        metadata.append(_role_metadata(entry, {}))
        if not entry["rules"]:
            continue
        inputs = {_SELECTORS[k] for rule in entry["rules"] for k in _SELECTORS if k in rule}
        if "membership" in entry:
            inputs.update(("assay_iri", "peptide", "peptide_modifications"))
        rows = frame[[c for c in inputs if c in frame]].iloc[pos].set_axis(pos)
        if "condition_id" in inputs and "attributed_sample_label" in frame and not curated:
            labels = frame["attributed_sample_label"].iloc[pos].astype("string").set_axis(pos)
            names = {
                sample["sample_label"]: sample.get("condition_id", "")
                for sample in load_pmid_overrides().get(pmid, {}).get("ms_samples", [])
            }
            direct = labels.map(names)
            if "condition_id" in rows:
                direct = direct.fillna(rows["condition_id"].astype("string"))
            rows["condition_id"] = direct
        if "membership" in entry:
            if curated or not inputs.issubset(rows.columns):
                continue
            links = _match_memberships(rows, entry["membership"]).dropna()
            rows = rows.loc[links.index]
        taken = np.zeros(len(rows), dtype=bool)
        for rule in entry["rules"]:
            matches = _matches(rows, rule, curated=curated)
            if (matches & taken).any():
                raise ValueError(f"Overlapping MS capture rules for PMID {pmid}")
            taken |= matches
            codes[rows.index.to_numpy()[matches]] = len(metadata)
            metadata.append(_role_metadata(entry, rule))
        if "membership" in entry:
            cells = pd.concat([cells, links[taken]])
    return codes, metadata, cells


def _consensus_codes(samples, observations, sample_ids, codes, metadata):
    """Resolve finer scopes only from the actual child rows, never an inferred genotype."""
    detailed = [
        pmid
        for pmid, entry in _reviews().items()
        if any(_DETAIL.intersection(rule) for rule in entry["rules"])
    ]
    if not len(detailed) or "sample_id" not in samples or observations is None:
        return
    pmids = pd.to_numeric(samples["pmid"], errors="coerce")
    detailed = pmids[pmids.isin(detailed)].dropna().unique().tolist()
    if not detailed:
        return
    from .bundle_tables import SAMPLE_KEY_COLUMNS
    from .ms_targets import TARGET_INPUTS, apply_ms_targets

    cols = list(dict.fromkeys(["sample_id", *_ROLE_INPUTS, *SAMPLE_KEY_COLUMNS, *TARGET_INPUTS]))
    if isinstance(observations, pd.DataFrame):
        if "pmid" not in observations:
            return
        pos = np.flatnonzero(pd.to_numeric(observations["pmid"], errors="coerce").isin(detailed))
        raw = observations[[k for k in cols if k in observations]].iloc[pos].copy()
        if sample_ids is not None:
            raw["sample_id"] = sample_ids.iloc[pos].array
    else:
        import pyarrow.parquet as pq

        path = Path(observations)
        if not path.is_file():
            return
        schema = pq.read_schema(path)
        if not {"pmid", "sample_id"} <= set(schema.names):
            return
        if "string" in str(schema.field("pmid").type):
            detailed = [str(int(v)) for v in detailed]
        raw = pd.read_parquet(
            path, columns=[c for c in cols if c in schema.names], filters=[("pmid", "in", detailed)]
        )
    if raw.empty or "sample_id" not in raw:
        return
    apply_ms_targets(raw)
    child, records, _ = _role_codes(raw)
    keys = ["pmid", "sample_id", "mhc_class", "mhc_species"]
    if not set(keys).issubset(raw) or not set(keys).issubset(samples):
        return

    def identity(frame):
        part = frame[keys].astype("string")
        part["pmid"] = pd.to_numeric(frame["pmid"], errors="coerce").astype("Int64")
        return pd.MultiIndex.from_frame(part)

    grouped = pd.Series(child, index=identity(raw)).groupby(level=keys, sort=False)
    first = grouped.min()
    one = first.where(first.eq(grouped.max()))
    match = one.reindex(identity(samples)).to_numpy()
    valid = match >= 0
    codes[valid] = len(metadata) + match[valid].astype(np.int16)
    metadata.extend(records)


def _project_roles(frame, codes, records, *, streaming=False, export=False):
    """Scatter the small reviewed vocabulary without duplicating strings on millions of rows."""
    if not records:
        return
    from .curation import (
        classify_instrument_family,
        classify_ms1_resolution_tier,
        classify_search_engine_family,
    )
    from .export import _classify_instrument

    meta = pd.DataFrame.from_records(records)
    for col in SAMPLE_CAPTURE_COLUMNS:
        if col == "capture_order":
            arr = meta[col].astype("UInt8").array.take(codes, allow_fill=True)
        else:
            arr = meta[col].astype("category").array.take(codes, allow_fill=True)
        if col in frame and frame[col].notna().any():
            # Keep the independently qualified sequential capture stages.
            values = frame[col].astype("UInt8" if col == "capture_order" else "string")
            pos = np.flatnonzero(codes >= 0)
            values.iloc[pos] = arr.take(pos)
            frame[col] = values
        else:
            frame[col] = arr
        if streaming and col != "capture_order":
            frame[col] = frame[col].astype("string")
    if not export:
        return
    for field, column in (("ip_antibody", "capture_clone"), ("mhc_capture_locus", "capture_locus")):
        if field in frame:
            pos = np.flatnonzero(codes >= 0)
            frame[field] = frame[field].astype("string")
            frame.iloc[pos, frame.columns.tolist().index(field)] = (
                frame[column].iloc[pos].astype("string").fillna("").array
            )
    for field in _ACQUISITION:
        for value in meta["capture_" + field].dropna().unique():
            positions = np.flatnonzero(
                np.isin(codes, meta.index[meta["capture_" + field].eq(value)])
            )
            if not len(positions):
                continue
            updates = {field: value}
            if field == "instrument":
                updates.update(
                    instrument_type=_classify_instrument(value),
                    instrument_family=classify_instrument_family(value),
                    ms1_resolution_tier=classify_ms1_resolution_tier(value),
                )
            if field == "search_engine":
                updates["search_engine_family"] = classify_search_engine_family(value)
            for col, replacement in updates.items():
                if col in frame:
                    frame[col] = frame[col].astype("string")
                    frame.iloc[positions, frame.columns.tolist().index(col)] = replacement


def _attach_materials(frame, *, streaming):
    """Keep all explicitly named materials without expanding a deposited observation."""
    materials = pd.Series(dtype="string")
    if "assay_comments" in frame and "pmid" in frame and "capture_material" in frame:
        for pmid, entry in _reviews().items():
            if not (spec := entry.get("material_comments")):
                continue
            positions = np.flatnonzero(
                pd.to_numeric(frame["pmid"], errors="coerce").eq(pmid).fillna(False)
            )
            if not len(positions):
                continue
            comments = frame.assay_comments.iloc[positions].set_axis(positions).astype("string")
            names = {name: key for key, group in spec["groups"].items() for name in group}
            labels = {}
            groups = {}
            for text in comments.dropna().unique():
                part, sep, _ = text.removeprefix(spec["prefix"]).partition(spec["suffix"])
                values = re.split(r", and | and |, ", part)
                if text.startswith(spec["prefix"]) and sep and all(s in names for s in values):
                    labels[text] = ";".join(values)
                    groups[text] = ";".join(sorted({names[s] for s in values}))
            matched = frame.capture_material.iloc[positions].notna().to_numpy()
            materials = pd.concat([materials, comments[matched].map(labels).dropna()])
            frame["capture_material"] = frame["capture_material"].astype("string")
            frame.iloc[positions[matched], frame.columns.tolist().index("capture_material")] = (
                comments[matched].map(groups).array
            )
    frame["capture_source_materials"] = (
        materials.astype("string" if streaming else "category")
        .reindex(pd.RangeIndex(len(frame)))
        .array
    )


CAPTURE_COLUMNS = tuple(
    dict.fromkeys(
        (
            *_STAGE_COLUMNS,
            *SAMPLE_CAPTURE_COLUMNS,
            "capture_source_cells",
            "capture_source_materials",
        )
    )
)
CAPTURE_INPUTS = tuple(
    dict.fromkeys((*_STAGE_INPUTS, *_ROLE_INPUTS, *EXPERIMENT_INPUTS, *EXPERIMENT_CHECKS))
)


def validate_capture_stages(stages: list[dict]) -> None:
    """Reject ambiguous matchers or incomplete source references at load time."""
    allowed = (
        set(_RULE_KEYS)
        | set(_STAGE_FIELDS)
        | {
            "treatments",
            "conflicting_accession",
            "conflicting_pxd",
            "conflicting_reference",
            "location_exceptions",
            "source",
            "source_organism",
            "diseases",
        }
    )
    if not isinstance(stages, list) or not stages:
        raise ValueError("Expected a nonempty ms_capture_stages list")
    seen = set()
    names = set()
    for stage in stages:
        if not isinstance(stage, dict) or set(stage) - allowed:
            raise ValueError("Invalid ms_capture_stages keys")
        key = tuple(stage.get(k) for k in _RULE_KEYS)
        accession = stage.get("accession", "")
        accession_pxd = stage.get("accession_pxd")
        conflict = stage.get("conflicting_accession")
        conflict_pxd = stage.get("conflicting_pxd")
        conflict_ref = stage.get("conflicting_reference")
        treatments = stage.get("treatments", {})
        diseases = stage.get("diseases")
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
            or not _DEPOSIT.fullmatch(accession)
            or (
                accession_pxd is not None
                and (
                    not isinstance(accession_pxd, str)
                    or not _DEPOSIT.fullmatch(accession_pxd)
                    or accession_pxd == accession
                )
            )
            or (
                conflict is not None
                and (
                    not isinstance(conflict, str)
                    or not _DEPOSIT.fullmatch(conflict)
                    or conflict in (accession, accession_pxd)
                    or not isinstance(conflict_ref, str)
                    or not conflict_ref.startswith("https://")
                )
            )
            or (conflict is None and (conflict_pxd is not None or conflict_ref is not None))
            or (
                conflict_pxd is not None
                and (
                    not isinstance(conflict_pxd, str)
                    or not _DEPOSIT.fullmatch(conflict_pxd)
                    or conflict_pxd in {accession, accession_pxd, conflict}
                )
            )
            or not stage.get("reference", "").startswith("https://")
            or bool(stage.get("catalog")) != bool(stage.get("catalog_reference"))
            or not isinstance(treatments, dict)
            or any(
                not isinstance(k, str) or not k.strip() or not isinstance(v, str) or not v.strip()
                for k, v in treatments.items()
            )
            or not isinstance(stage.get("location_exceptions", {}), dict)
            or any(
                stage.get(field) is not None
                and (not isinstance(stage[field], str) or not stage[field].strip())
                for field in ("source", "source_organism")
            )
            or (
                diseases is not None
                and (
                    not isinstance(diseases, list)
                    or not diseases
                    or any(not isinstance(item, str) for item in diseases)
                )
            )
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


def scope_sample_captures(
    samples: pd.DataFrame, *, observations=None, sample_ids=None, curated=False
) -> None:
    """Remove stale study-wide capture defaults even on old sample dimensions."""
    codes, metadata, _ = _role_codes(samples, curated=curated)
    if metadata:
        _consensus_codes(samples, observations, sample_ids, codes, metadata)
        _project_roles(samples, codes, metadata, export=True)
    if curated:
        for col in SAMPLE_CAPTURE_COLUMNS:
            if col not in samples:
                samples[col] = pd.NA
        return
    from .ms_predictions import refresh_reanalysis_samples

    scope_ms_experiments(samples, samples=True)
    refresh_reanalysis_samples(samples)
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


def refresh_stored_captures(frame, positions):
    """Re-evaluate stored class-dependent capture fields for reviewed parents only."""
    reviewed = frame.iloc[positions].copy()
    attach_ms_captures(reviewed, streaming=True)
    for name in SAMPLE_CAPTURE_COLUMNS:
        if name not in frame:
            continue
        values = reviewed[name]
        if isinstance(frame[name].dtype, pd.CategoricalDtype):
            extra = pd.Index(values.dropna().unique()).difference(frame[name].cat.categories)
            frame[name] = frame[name].cat.add_categories(extra).copy()
        frame.iloc[positions, frame.columns.get_loc(name)] = values.array


def attach_ms_captures(
    frame: pd.DataFrame, *, export: bool = False, streaming: bool = False
) -> None:
    """Match one reviewed capture to an observation. Missing evidence stays missing.

    Preserve the assay locator and evidence IRI verbatim. In particular, a
    verified project accession is not evidence of a per-file identification.
    Only process the targeted positions, including on non-unique indexes.
    """
    studies = list(_studies(frame))
    codes, metadata, cells = _role_codes(frame)
    if not studies and not streaming and not metadata:
        return
    records = []
    has_source = "source" in frame
    has_source_organism = "source_organism" in frame
    has_disease = "disease" in frame
    for positions, stages in studies:
        rules = {tuple(s[k] for k in _RULE_KEYS): s for s in stages}
        fields = _STAGE_INPUTS
        subset = frame[[c for c in fields if c in frame]].iloc[positions].reindex(columns=fields)
        for pos, values in zip(
            positions,
            subset.astype("string").fillna("").itertuples(index=False, name=None),
            strict=True,
        ):
            spec = rules.get(values[: len(_KEYS)])
            iri, location, comment, row_source, row_organism, row_disease = values[len(_KEYS) :]
            match = _ASSAY.fullmatch(iri)
            if not spec or not match:
                continue
            # Check source, material, and condition support before claiming a
            # study deposit or conflict reassignment (#1661).
            if has_source and spec.get("source") and row_source != spec["source"]:
                continue
            if (
                has_source_organism
                and spec.get("source_organism")
                and row_organism != spec["source_organism"]
            ):
                continue
            if has_disease and "diseases" in spec and row_disease not in spec["diseases"]:
                continue
            treatments = spec.get("treatments", {})
            treatment = treatments.get(" ".join(comment.split()))
            if treatments and not treatment:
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
            is_conflict = status == "reported_conflict"
            records.append(
                {
                    "_position": pos,
                    "capture_id": f"iedb:assay:{number}|capture:{spec['stage']}",
                    **{"capture_" + k: spec.get(k) for k in _STAGE_FIELDS},
                    "capture_accession_status": status,
                    "capture_conflicting_accession": (
                        spec.get("conflicting_accession") if is_conflict else None
                    ),
                    "capture_conflicting_pxd": (
                        spec.get("conflicting_pxd") if is_conflict else None
                    ),
                    "capture_conflicting_reference": (
                        spec.get("conflicting_reference") if is_conflict else None
                    ),
                    "capture_treatments": treatment,
                }
            )
    # Sparse categoricals keep the full observation index compact. Streaming
    # Parquet batches need stable string types even with no matches.
    annotations = pd.DataFrame.from_records(
        records, columns=["_position", *_STAGE_COLUMNS]
    ).set_index("_position")
    for name in _STAGE_COLUMNS:
        dtype = "UInt8" if name == "capture_order" else ("string" if streaming else "category")
        frame[name] = annotations[name].astype(dtype).reindex(pd.RangeIndex(len(frame))).array
    if metadata:
        _project_roles(frame, codes, metadata, streaming=streaming, export=export)
    else:
        for col in SAMPLE_CAPTURE_COLUMNS:
            if col not in frame:
                frame[col] = pd.Series(
                    pd.NA, index=frame.index, dtype="string" if streaming else "category"
                )
    if records:
        frame["capture_status"] = (
            frame["capture_status"].astype("string").mask(frame["capture_id"].notna(), "antibody")
        )
    _attach_materials(frame, streaming=streaming)
    frame["capture_source_cells"] = cells.reindex(pd.RangeIndex(len(frame))).array

    scope_ms_experiments(frame, export=export)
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
