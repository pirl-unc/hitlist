"""Source-reviewed binding protocols appended to a verified evidence generation."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter
from functools import lru_cache
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from .curation_yaml import load_curation_yaml
from .evidence_snapshot import snapshot_file
from .external_evidence import _safe_relative
from .external_successor import verify_external_successor
from .provenance import file_digest

PACKAGE_SCHEMA_VERSION = 10
CATALOG_SCHEMA_VERSION = 15
REVIEW_REVISION = "sidney_2017_binding_protocol_v1"
LEDGER_SHA256 = "966c5e54c331cb5f7865a6f4acf0ad4719c847cb67c5cce72dda8c8f5328fb13"
V4_MANIFEST_SHA256 = "2318bc53cdae228285218991d58fbcc2bd7266327cec1dd3ed9a03b1c944a5b7"
COHORT_MANIFEST_SHA256 = "b180eba804532f633a6d61bb350584dbe24f8df4b4b96f02c6ec492c60144372"
LEDGER_SOURCE = files("hitlist").joinpath("data/evidence_revisions/binding_assay_protocols.json")
REVIEW_DIRECTORY = Path("binding_review")
PARENT_MANIFEST = Path("manifests/binding_review_parent.json")
CONTEXT_TABLE = REVIEW_DIRECTORY / "binding_assay_context.parquet"
CLAIM_TABLE = REVIEW_DIRECTORY / "binding_protocol_claims.parquet"
SOURCE_XML = REVIEW_DIRECTORY / "source.xml"
LEDGER_COPY = REVIEW_DIRECTORY / "review.json"

CONTEXT_SCHEMA = pa.schema(
    [
        ("observation_id", pa.string()),
        ("source_assay_id", pa.string()),
        ("source_pmid", pa.string()),
        ("source_dataset", pa.string()),
        ("endpoint_reported", pa.string()),
        ("assay_method", pa.string()),
        ("quantitative_raw", pa.string()),
        ("measurement_unit", pa.string()),
        ("measurement_inequality", pa.string()),
        ("review_status", pa.string()),
        ("protocol_id", pa.string()),
        ("review_revision", pa.string()),
    ]
)
CLAIM_SCHEMA = pa.schema(
    [
        ("claim_id", pa.string()),
        ("protocol_id", pa.string()),
        ("assertion_predicate", pa.string()),
        ("assertion_value", pa.string()),
        ("measurement_unit", pa.string()),
        ("claim_status", pa.string()),
        ("claim_applicability", pa.string()),
        ("source_scope", pa.string()),
        ("review_revision", pa.string()),
        ("source_pmid", pa.string()),
        ("publication_url", pa.string()),
        ("source_asset_sha256", pa.string()),
        ("source_locator", pa.string()),
        ("source_excerpt", pa.string()),
    ]
)
SOURCE_COLUMNS = (
    "provenance_id",
    "assay_iri",
    "pmid",
    "source",
    "response_measured",
    "assay_method",
    "quantitative_measurement",
    "measurement_units",
    "measurement_inequality",
)
CLAIM_STATUSES = {
    "reported_study_scope",
    "reported_locus_scope",
    "reported_range_per_assay_unresolved",
    "reported_alternatives_per_assay_unresolved",
    "reported_interpretation_not_measurement",
    "unreported",
    "explicit_absence",
    "not_applicable",
}


def _load_ledger(path=LEDGER_SOURCE):
    source_path = Path(str(path))
    if file_digest(source_path)["sha256"] != LEDGER_SHA256:
        raise ValueError("Unrecognized binding protocol review ledger")
    ledger = json.loads(source_path.read_text())
    if ledger.get("schema_version") != 1 or ledger.get("revision") != REVIEW_REVISION:
        raise ValueError("Unsupported binding protocol review revision")
    if ledger.get("expected_binding_rows") != 938 or ledger.get("expected_cohort_rows") != 910:
        raise ValueError("Binding protocol source coverage changed")
    if ledger.get("source", {}).get("pmid") != 28481943:
        raise ValueError("Unexpected binding protocol PMID")
    claims = ledger.get("claims")
    if not isinstance(claims, list) or not claims:
        raise ValueError("Empty binding protocol claims")
    keys = set()
    for claim in claims:
        if set(claim) != {
            "predicate",
            "value",
            "unit",
            "status",
            "applicability",
            "source_excerpt",
        }:
            raise ValueError("Invalid binding protocol claim shape")
        if claim["status"] not in CLAIM_STATUSES:
            raise ValueError("Unknown binding protocol claim status")
        if not claim["predicate"] or not claim["applicability"]:
            raise ValueError("Incomplete binding protocol claim")
        if claim["status"] in {"unreported", "not_applicable"}:
            if claim["value"] is not None or claim["source_excerpt"] is not None:
                raise ValueError("An unreported binding protocol field has evidence or a value")
        elif claim["status"] == "explicit_absence":
            if claim["value"] is not None or not claim["source_excerpt"]:
                raise ValueError("Explicit absence requires a source excerpt and no value")
        elif claim["value"] is None or not claim["source_excerpt"]:
            raise ValueError("A reported binding protocol claim needs a value and source excerpt")
        key = claim["predicate"], claim["applicability"]
        if key in keys:
            raise ValueError("Duplicate binding protocol predicate/applicability")
        keys.add(key)
    return ledger


def _source_section(source_xml, ledger):
    if file_digest(source_xml)["sha256"] != ledger["source"]["source_xml_sha256"]:
        raise ValueError("Original binding protocol article bytes changed")
    root = ET.parse(source_xml).getroot()
    section = root.find(f".//sec[@id='{ledger['source']['section_id']}']")
    title = section.find("title") if section is not None else None
    if (
        section is None
        or title is None
        or "".join(title.itertext()) != ledger["source"]["section_title"]
    ):
        raise ValueError("Binding protocol source section changed")
    license_text = " ".join("".join(node.itertext()) for node in root.findall(".//license"))
    if "Creative Commons Attribution License" not in license_text:
        raise ValueError("Binding protocol source license is unverified")
    source_text = " ".join("".join(section.itertext()).split())
    for claim in ledger["claims"]:
        if claim["source_excerpt"] and claim["source_excerpt"] not in source_text:
            raise ValueError(f"Binding protocol source excerpt missing: {claim['predicate']}")
    return source_text


def _source_rows(directory):
    binding = pq.read_table(directory / "native/binding.parquet", columns=list(SOURCE_COLUMNS))
    if binding.num_rows != 814_268:
        raise ValueError("Pinned v4 binding assay count changed")
    source_ids = binding.column("provenance_id").to_pylist()
    if len(set(source_ids)) != len(source_ids):
        raise ValueError("Duplicate v4 binding observation ID")
    return binding.to_pylist()


def _cohort_anchors(directory, indexed, ledger):
    cohort_manifest = directory / "cohort_native/manifest.json"
    if file_digest(cohort_manifest)["sha256"] != COHORT_MANIFEST_SHA256:
        raise ValueError("Corrected human cohort manifest changed")
    columns = [*SOURCE_COLUMNS, "is_binding_assay"]
    cohort = ds.dataset(directory / "cohort_native/training.parquet", format="parquet")
    rows = cohort.to_table(columns=columns, filter=ds.field("is_binding_assay")).to_pylist()
    if len(rows) != 25_896:
        raise ValueError("Corrected human binding cohort count changed")
    cohort_ids = set()
    n_ic50_rows = 0
    n_reviewed_rows = 0
    for row in rows:
        observation_id = row["provenance_id"]
        if observation_id in cohort_ids or observation_id not in indexed:
            raise ValueError("Corrected human cohort binding identity mismatch")
        cohort_ids.add(observation_id)
        if any(row[name] != indexed[observation_id][name] for name in SOURCE_COLUMNS):
            raise ValueError(f"Corrected cohort changed source binding result: {observation_id}")
        if row["response_measured"] == ledger["required_endpoint"]:
            n_ic50_rows += 1
        if row["pmid"] == ledger["source"]["pmid"]:
            n_reviewed_rows += 1
    if n_ic50_rows != 8_084 or n_reviewed_rows != ledger["expected_cohort_rows"]:
        raise ValueError("Corrected human cohort IC50 review coverage changed")
    return {
        "n_cohort_binding_rows": len(rows),
        "n_cohort_ic50_rows": n_ic50_rows,
        "n_reviewed_cohort_rows": n_reviewed_rows,
    }


def _compile(directory, ledger):
    mhc_manifest = json.loads((directory / "manifests/mhc.json").read_text())
    if mhc_manifest.get("source_manifest", {}).get("sha256") != V4_MANIFEST_SHA256:
        raise ValueError("Unrecognized v4 source manifest")
    native_meta = json.loads((directory / "native/observations_meta.json").read_text())
    if native_meta.get("ci_corpus_manifest_version") != 2:
        raise ValueError("Unrecognized v4 source provenance")
    if native_meta.get("counts", {}).get("n_binding_rows") != 814_268:
        raise ValueError("Pinned v4 source count changed")
    source_rows = _source_rows(directory)
    indexed = {row["provenance_id"]: row for row in source_rows}
    cohort_counts = _cohort_anchors(directory, indexed, ledger)
    context_rows = []
    n_reviewed_rows = 0
    for source_row in source_rows:
        reviewed = source_row["pmid"] == ledger["source"]["pmid"]
        if reviewed:
            if any(
                source_row[name] != ledger[requirement]
                for name, requirement in (
                    ("source", "required_source"),
                    ("assay_method", "required_method"),
                    ("response_measured", "required_endpoint"),
                    ("measurement_units", "required_unit"),
                )
            ):
                raise ValueError("Reviewed PMID includes a different assay protocol or endpoint")
            n_reviewed_rows += 1
        context_rows.append(
            {
                "observation_id": source_row["provenance_id"],
                "source_assay_id": source_row["assay_iri"],
                "source_pmid": str(source_row["pmid"]) if source_row["pmid"] is not None else None,
                "source_dataset": source_row["source"],
                "endpoint_reported": source_row["response_measured"] or None,
                "assay_method": source_row["assay_method"] or None,
                "quantitative_raw": source_row["quantitative_measurement"] or None,
                "measurement_unit": source_row["measurement_units"] or None,
                "measurement_inequality": source_row["measurement_inequality"] or None,
                "review_status": "source_reviewed_study_scope"
                if reviewed
                else "not_source_reviewed",
                "protocol_id": ledger["protocol_id"] if reviewed else None,
                "review_revision": REVIEW_REVISION,
            }
        )
    if n_reviewed_rows != ledger["expected_binding_rows"]:
        raise ValueError("Reviewed source binding assay coverage changed")
    claim_rows = []
    for claim in ledger["claims"]:
        claim_rows.append(
            {
                "claim_id": f"{ledger['protocol_id']}:{claim['predicate']}:{claim['applicability']}",
                "protocol_id": ledger["protocol_id"],
                "assertion_predicate": claim["predicate"],
                "assertion_value": claim["value"],
                "measurement_unit": claim["unit"],
                "claim_status": claim["status"],
                "claim_applicability": claim["applicability"],
                "source_scope": "study_protocol",
                "review_revision": REVIEW_REVISION,
                "source_pmid": str(ledger["source"]["pmid"]),
                "publication_url": ledger["source"]["article_url"],
                "source_asset_sha256": ledger["source"]["source_xml_sha256"],
                "source_locator": f"PMC5421785/fullTextXML#{ledger['source']['section_id']}",
                "source_excerpt": claim["source_excerpt"],
            }
        )
    return (
        pa.Table.from_pylist(context_rows, schema=CONTEXT_SCHEMA),
        pa.Table.from_pylist(claim_rows, schema=CLAIM_SCHEMA),
        {
            "n_binding_assay_rows": len(context_rows),
            "n_reviewed_binding_rows": n_reviewed_rows,
            "n_protocol_claims": len(claim_rows),
            **cohort_counts,
        },
    )


def verify_binding_assay_context_package(
    directory, *, manifest_path="manifest.json", allow_additional_files=False
):
    """Verify the inherited package and independently reconstruct every new row."""
    directory = Path(directory)
    manifest = json.loads((directory / manifest_path).read_text())
    if (
        manifest.get("schema_version") != PACKAGE_SCHEMA_VERSION
        or manifest.get("catalog_schema_version") != CATALOG_SCHEMA_VERSION
        or manifest.get("parent_kind") != "external"
        or manifest.get("parent_manifest_path") != str(PARENT_MANIFEST)
        or manifest.get("review_revision") != REVIEW_REVISION
    ):
        raise ValueError("Unsupported binding assay review package")
    files = manifest.get("files", {})
    actual = {
        str(path.relative_to(directory))
        for path in directory.rglob("*")
        if path.is_file() and path != directory / "manifest.json"
    }
    if (not allow_additional_files and set(files) != actual) or (
        allow_additional_files and not set(files) <= actual
    ):
        raise ValueError("Binding assay review inventory mismatch")
    for name, digest in files.items():
        if file_digest(directory / _safe_relative(name)) != digest:
            raise ValueError(f"Binding assay review artifact mismatch: {name}")
    if files[str(PARENT_MANIFEST)]["sha256"] != manifest.get("parent_manifest_sha256"):
        raise ValueError("Binding assay review predecessor hash mismatch")
    parent = verify_external_successor(
        directory, manifest_path=PARENT_MANIFEST, allow_additional_files=True
    )
    expected_files = set(parent["files"]) | {
        str(PARENT_MANIFEST),
        str(CONTEXT_TABLE),
        str(CLAIM_TABLE),
        str(SOURCE_XML),
        str(LEDGER_COPY),
    }
    if set(files) != expected_files:
        raise ValueError("Binding assay review contains unowned artifacts")
    if any(files.get(name) != digest for name, digest in parent["files"].items()):
        raise ValueError("Binding assay review changed predecessor bytes")
    if (
        manifest.get("reference") != parent["reference"]
        or manifest.get("appended_sources") != parent["appended_sources"]
        or manifest.get("adjudication_manifest_path")
        != ("manifests/adjudication.json" if parent["parent_kind"] == "adjudication" else None)
    ):
        raise ValueError("Binding assay review changed predecessor metadata")
    ledger = _load_ledger(directory / LEDGER_COPY)
    _source_section(directory / SOURCE_XML, ledger)
    expected_context, expected_claims, counts = _compile(directory, ledger)
    for relative_path, expected in (
        (CONTEXT_TABLE, expected_context),
        (CLAIM_TABLE, expected_claims),
    ):
        actual_table = pq.read_table(directory / relative_path)
        if not actual_table.equals(expected, check_metadata=False):
            raise ValueError(f"Binding assay review rows changed: {relative_path}")
    if manifest.get("reconciliation") != counts:
        raise ValueError("Binding assay review count mismatch")
    return manifest


def write_binding_assay_context_package(predecessor_package, source_xml, destination):
    """Append source-reviewed binding protocol evidence to a verified generation."""
    predecessor_package, source_xml, destination = (
        Path(predecessor_package),
        Path(source_xml),
        Path(destination),
    )
    if destination.exists():
        raise FileExistsError(destination)
    parent = verify_external_successor(predecessor_package)
    if (parent["schema_version"], parent["catalog_schema_version"]) != (9, 14):
        raise ValueError("Binding review requires the current combined external package")
    ledger = _load_ledger()
    _source_section(source_xml, ledger)
    added = {
        str(PARENT_MANIFEST),
        str(CONTEXT_TABLE),
        str(CLAIM_TABLE),
        str(SOURCE_XML),
        str(LEDGER_COPY),
    }
    if added & set(parent["files"]):
        raise ValueError("Binding review would replace predecessor artifacts")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent))
    try:
        for name in parent["files"]:
            snapshot_file(predecessor_package / name, staging / name)
        snapshot_file(predecessor_package / "manifest.json", staging / PARENT_MANIFEST)
        snapshot_file(source_xml, staging / SOURCE_XML)
        snapshot_file(LEDGER_SOURCE, staging / LEDGER_COPY)
        context, claims, counts = _compile(staging, ledger)
        pq.write_table(context, staging / CONTEXT_TABLE, compression="zstd")
        pq.write_table(claims, staging / CLAIM_TABLE, compression="zstd")
        from .version import __version__

        files = {
            str(path.relative_to(staging)): file_digest(path)
            for path in sorted(staging.rglob("*"))
            if path.is_file()
        }
        manifest = {
            "schema_version": PACKAGE_SCHEMA_VERSION,
            "catalog_schema_version": CATALOG_SCHEMA_VERSION,
            "hitlist_version": __version__,
            "parent_kind": "external",
            "parent_manifest_path": str(PARENT_MANIFEST),
            "parent_manifest_sha256": files[str(PARENT_MANIFEST)]["sha256"],
            "adjudication_manifest_path": (
                "manifests/adjudication.json" if parent["parent_kind"] == "adjudication" else None
            ),
            "reference": parent["reference"],
            "appended_sources": parent["appended_sources"],
            "review_revision": REVIEW_REVISION,
            "reconciliation": counts,
            "files": files,
        }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        verify_binding_assay_context_package(staging)
        verify_external_successor(predecessor_package)
        if (
            file_digest(predecessor_package / "manifest.json")["sha256"]
            != manifest["parent_manifest_sha256"]
        ):
            raise ValueError("Binding review predecessor changed during generation")
        staging.rename(destination)
        return destination / "manifest.json"
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


METHOD_REVIEW_REVISION = "binding_assay_method_reviews_v2"
METHOD_REVIEW_LEDGER_SOURCE = files("hitlist").joinpath(
    "data/evidence_revisions/binding_assay_method_reviews.json"
)
METHOD_REVIEW_ADDITIONS = files("hitlist").joinpath("data/binding_method_reviews.yaml")
METHOD_REVIEW_STATUSES: frozenset[str] = frozenset(
    {
        "not_source_reviewed",
        "source_method_conflict_submission_scope",
        "source_detector_conflict_submission_scope",
        "source_detector_conflict_study_scope",
        "upstream_tag_changed_requires_rereview",
        "uncataloged_citation_requires_review",
    }
)
METHOD_REVIEW_COLUMNS: tuple[str, ...] = (
    "method_review_status",
    "method_review_protocol_id",
    "method_review_revision",
    "method_review_evidence_scope",
    "reviewed_preparation",
    "reviewed_mechanism",
    "reviewed_detector",
    "resolved_assay_mechanism",
    "assay_calibration_group",
    "method_review_cited_pmid",
    "method_review_source_locator",
    "upstream_inconsistency_status",
)


def binding_method_review_contract(path=METHOD_REVIEW_LEDGER_SOURCE) -> dict:
    """Load and validate the source-linked binding assay method review ledger (#871, #1606)."""
    contract = json.loads(Path(str(path)).read_text(encoding="utf-8"))
    if contract.get("schema_version") != 2 or contract.get("revision") != METHOD_REVIEW_REVISION:
        raise ValueError("Unsupported binding assay method review revision")
    cited = contract.get("cited_protocols")
    if not isinstance(cited, dict) or not cited:
        raise ValueError("Binding assay method review ledger missing cited_protocols")
    reviews = contract.get("reviews")
    if not isinstance(reviews, list) or not reviews:
        raise ValueError("Binding assay method review ledger missing reviews")
    if path == METHOD_REVIEW_LEDGER_SOURCE:
        additions = load_curation_yaml(METHOD_REVIEW_ADDITIONS)
        if any(additions[k] != contract[k] for k in ("schema_version", "revision")):
            raise ValueError("Incompatible binding method review additions")
        if cited.keys() & additions["cited_protocols"].keys():
            raise ValueError("Duplicate binding method citation")
        cited.update(additions["cited_protocols"])
        reviews.extend(additions["reviews"])

    seen_protocols: set[str] = set()
    seen_refs: set[str] = set()
    for review in reviews:
        protocol_id = review.get("protocol_id")
        if not protocol_id or protocol_id in seen_protocols:
            raise ValueError(f"Duplicate or missing method review protocol_id: {protocol_id!r}")
        seen_protocols.add(protocol_id)
        if review.get("method_review_status") not in METHOD_REVIEW_STATUSES:
            raise ValueError(
                f"Unknown method_review_status: {review.get('method_review_status')!r}"
            )
        if str(review.get("cited_pmid", "")) not in cited:
            raise ValueError(f"Uncataloged cited_pmid in {protocol_id!r}")
        if not review.get("resolved_assay_mechanism") or not review.get("assay_calibration_group"):
            raise ValueError(
                f"Review {protocol_id!r} missing resolved_assay_mechanism or assay_calibration_group"
            )
        refs = review.get("references")
        if not isinstance(refs, list) or not refs:
            raise ValueError(f"Review {protocol_id!r} must list at least one source reference")
        row_total = 0
        for ref in refs:
            ref_iri = ref.get("reference_iri")
            if not ref_iri or ref_iri in seen_refs:
                raise ValueError(f"Duplicate or missing reference_iri: {ref_iri!r}")
            seen_refs.add(ref_iri)
            row_total += int(ref.get("n_ci_corpus_v4_rows", 0))
        expected_rows = review.get("expected_ci_corpus_v4_rows")
        if expected_rows is not None and row_total != int(expected_rows):
            raise ValueError(
                f"Review {protocol_id!r} per-reference count sum {row_total} "
                f"!= expected_ci_corpus_v4_rows {expected_rows}"
            )
    return contract


def review_binding_assay_methods(df: pd.DataFrame, *, contract: dict | None = None) -> pd.DataFrame:
    """Attach source-scoped binding method conflict annotations without altering raw fields.

    Preserves all original assay identifiers, reported ``assay_method`` and
    ``response_measured`` strings, raw quantitative values, units, inequalities,
    and comments verbatim. Only explicitly reviewed submission/reference panels
    receive conflict annotations, and if upstream IEDB tags later change away
    from the reviewed strings, rows are flagged
    ``upstream_tag_changed_requires_rereview`` rather than double-corrected.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    ledger = binding_method_review_contract() if contract is None else contract
    result = df.copy()
    n_rows = len(result)
    if n_rows == 0:
        for col in METHOD_REVIEW_COLUMNS:
            result[col] = pd.Series(dtype="string")
        return result

    revision = str(ledger["revision"])
    empty_str = pd.Series("", index=result.index, dtype="string")
    refs = (
        result["reference_iri"].astype("string").fillna("").str.strip()
        if "reference_iri" in result.columns
        else empty_str
    )
    subs = (
        result["submission_id"].astype("string").fillna("").str.strip()
        if "submission_id" in result.columns
        else empty_str
    )
    methods = (
        result["assay_method"].astype("string").fillna("").str.strip()
        if "assay_method" in result.columns
        else empty_str
    )
    endpoints = (
        result["response_measured"].astype("string").fillna("").str.strip()
        if "response_measured" in result.columns
        else empty_str
    )
    has_comments_col = "assay_comments" in result.columns
    comments = (
        result["assay_comments"].astype("string").fillna("") if has_comments_col else empty_str
    )

    status = pd.Series("not_source_reviewed", index=result.index, dtype="string")
    protocol_id = pd.Series("", index=result.index, dtype="string")
    rev_col = pd.Series(revision, index=result.index, dtype="string")
    evidence_scope = pd.Series("unreviewed", index=result.index, dtype="string")
    reviewed_prep = pd.Series("", index=result.index, dtype="string")
    reviewed_mech = pd.Series("", index=result.index, dtype="string")
    reviewed_det = pd.Series("", index=result.index, dtype="string")
    resolved_mech = pd.Series("", index=result.index, dtype="string")
    calibration_group = methods.copy()
    cited_pmid = pd.Series("", index=result.index, dtype="string")
    source_locator = pd.Series("", index=result.index, dtype="string")
    inconsistency = pd.Series("", index=result.index, dtype="string")

    matched_any = pd.Series(False, index=result.index, dtype=bool)
    for review in ledger["reviews"]:
        ref_set = {r["reference_iri"] for r in review["references"]}
        sub_set = {r["submission_id"] for r in review["references"] if r.get("submission_id")}
        in_panel = refs.isin(ref_set)
        if sub_set:
            in_panel = in_panel | (refs.eq("") & subs.isin(sub_set))
        if not in_panel.any():
            continue
        tags_match = methods.eq(review["expected_assay_method"]) & endpoints.eq(
            review["expected_response_measured"]
        )
        if review.get("expected_pmid"):
            pmids = _pick_series(result, ("pmid",)).str.removesuffix(".0")
            in_panel &= pmids.eq(str(review["expected_pmid"]))
            if "source" in result:
                in_panel &= _pick_series(result, ("source",)).eq(review["expected_source_dataset"])
            tags_match &= _pick_series(result, ("measurement_units", "measurement_unit")).eq(
                review["expected_measurement_unit"]
            )
        matched_any = matched_any | in_panel
        expected_substr = review.get("expected_comment_substring") or ""
        if has_comments_col and expected_substr:
            non_empty_comment = comments.str.strip().ne("")
            comment_mismatch = non_empty_comment & ~comments.str.contains(
                expected_substr, regex=False
            )
            tags_match = tags_match & ~comment_mismatch

        exact_mask = in_panel & tags_match
        drift_mask = in_panel & ~tags_match

        if exact_mask.any():
            status.loc[exact_mask] = review["method_review_status"]
            protocol_id.loc[exact_mask] = review["protocol_id"]
            evidence_scope.loc[exact_mask] = review["evidence_scope"]
            reviewed_prep.loc[exact_mask] = review["reviewed_preparation"]
            reviewed_mech.loc[exact_mask] = review["reviewed_mechanism"]
            reviewed_det.loc[exact_mask] = review["reviewed_detector"]
            resolved_mech.loc[exact_mask] = review["resolved_assay_mechanism"]
            calibration_group.loc[exact_mask] = review["assay_calibration_group"]
            cited_pmid.loc[exact_mask] = str(review["cited_pmid"])
            source_locator.loc[exact_mask] = review["source_locator"]
            inconsistency.loc[exact_mask] = review["upstream_inconsistency_status"]

        if drift_mask.any():
            status.loc[drift_mask] = "upstream_tag_changed_requires_rereview"
            protocol_id.loc[drift_mask] = review["protocol_id"]
            evidence_scope.loc[drift_mask] = "requires_rereview"
            resolved_mech.loc[drift_mask] = ""
            calibration_group.loc[drift_mask] = ""
            cited_pmid.loc[drift_mask] = str(review["cited_pmid"])
            source_locator.loc[drift_mask] = review["source_locator"]
            inconsistency.loc[drift_mask] = "upstream_tag_changed_requires_rereview"

    # Detect newly appearing uncataloged fluorescence rows citing a reviewed ELISA protocol
    # (excluding explicit LOCI assays, which are a distinct luminescent readout).
    if has_comments_col:
        is_fluor = methods.str.contains("fluorescence", case=False, regex=False)
        is_loci = comments.str.contains("LOCI", case=False, regex=False)
        for pmid_key, proto in ledger["cited_protocols"].items():
            if proto.get("detector") != "elisa":
                continue
            uncataloged = (
                ~matched_any
                & is_fluor
                & ~is_loci
                & comments.str.contains(str(pmid_key), regex=False)
            )
            if uncataloged.any():
                status.loc[uncataloged] = "uncataloged_citation_requires_review"
                evidence_scope.loc[uncataloged] = "requires_review"
                resolved_mech.loc[uncataloged] = ""
                calibration_group.loc[uncataloged] = ""
                cited_pmid.loc[uncataloged] = str(pmid_key)
                source_locator.loc[uncataloged] = str(proto.get("source_locator", ""))
                inconsistency.loc[uncataloged] = "uncataloged_fluorescence_elisa_citation"

    result["method_review_status"] = status
    result["method_review_protocol_id"] = protocol_id
    result["method_review_revision"] = rev_col
    result["method_review_evidence_scope"] = evidence_scope
    result["reviewed_preparation"] = reviewed_prep
    result["reviewed_mechanism"] = reviewed_mech
    result["reviewed_detector"] = reviewed_det
    result["resolved_assay_mechanism"] = resolved_mech
    result["assay_calibration_group"] = calibration_group
    result["method_review_cited_pmid"] = cited_pmid
    result["method_review_source_locator"] = source_locator
    result["upstream_inconsistency_status"] = inconsistency
    return result


def summarize_binding_method_reviews(df: pd.DataFrame) -> dict:
    """Summarize binding method review counts across a reviewed or raw binding frame."""
    reviewed = df if "method_review_status" in df.columns else review_binding_assay_methods(df)
    summary = {
        "review_revision": METHOD_REVIEW_REVISION,
        "n_rows": len(reviewed),
        "by_status": dict(
            sorted(Counter(reviewed["method_review_status"].astype("string")).items())
        ),
        "by_protocol_id": dict(
            sorted(
                Counter(
                    val for val in reviewed["method_review_protocol_id"].astype("string") if val
                ).items()
            )
        ),
        "by_upstream_inconsistency_status": dict(
            sorted(
                Counter(
                    val for val in reviewed["upstream_inconsistency_status"].astype("string") if val
                ).items()
            )
        ),
    }
    if "resolved_assay_mechanism" in reviewed.columns:
        summary["by_resolved_assay_mechanism"] = dict(
            sorted(
                Counter(
                    val for val in reviewed["resolved_assay_mechanism"].astype("string") if val
                ).items()
            )
        )
    if "assay_calibration_group" in reviewed.columns:
        summary["by_assay_calibration_group"] = dict(
            sorted(
                Counter(
                    val for val in reviewed["assay_calibration_group"].astype("string") if val
                ).items()
            )
        )
    return summary


PROTOCOL_REGISTRY_REVISION = "binding_assay_protocol_registry_v1"
PROTOCOL_REGISTRY_LEDGER_SOURCE = files("hitlist").joinpath(
    "data/evidence_revisions/binding_assay_protocol_registry.json"
)
CONTEXT_AVAILABILITY_FIELDS: tuple[str, ...] = (
    "assay_format_status",
    "temperature_status",
    "ph_status",
    "tracer_status",
    "competitor_status",
    "incubation_status",
    "range_status",
    "replicate_status",
    "uncertainty_status",
)
VALID_AVAILABILITY_STATUSES: frozenset[str] = frozenset(
    {
        "study_scope_only",
        "unresolved",
        "unreported",
        "explicit_absence",
        "not_applicable",
        "conflicting",
        "unreviewed",
    }
)


def binding_protocol_registry_contract(path=PROTOCOL_REGISTRY_LEDGER_SOURCE) -> dict:
    """Load and validate the multi-study source-reviewed binding protocol registry (#721, #785)."""
    contract = json.loads(Path(str(path)).read_text(encoding="utf-8"))
    if (
        contract.get("schema_version") != 1
        or contract.get("revision") != PROTOCOL_REGISTRY_REVISION
    ):
        raise ValueError("Unsupported binding assay protocol registry revision")
    policy = contract.get("policy") or {}
    if (
        policy.get("project_study_conditions_onto_rows") is not False
        or policy.get("convert_ic50_to_kd_without_evidenced_derivation") is not False
        or policy.get("relabel_exact_values_to_censored") is not False
    ):
        raise ValueError("Binding protocol registry policy invariant violated")

    protocols = contract.get("protocols")
    if not isinstance(protocols, list) or not protocols:
        raise ValueError("Binding protocol registry missing protocols")

    seen_ids: set[str] = set()
    for proto in protocols:
        pid = proto.get("protocol_id")
        if not pid or pid in seen_ids:
            raise ValueError(f"Duplicate or missing protocol_id: {pid!r}")
        seen_ids.add(pid)
        src = proto.get("source") or {}
        if not isinstance(src.get("pmid"), int) or not src.get("source_xml_sha256"):
            raise ValueError(f"Protocol {pid!r} missing verified source pmid/sha256")
        avail = proto.get("field_availability") or {}
        if set(avail) != set(CONTEXT_AVAILABILITY_FIELDS):
            raise ValueError(f"Protocol {pid!r} field_availability keys mismatch")
        for field_name, val in avail.items():
            if val not in VALID_AVAILABILITY_STATUSES:
                raise ValueError(f"Invalid availability status {val!r} for {pid!r}.{field_name}")
        claims = proto.get("claims")
        if not isinstance(claims, list) or not claims:
            raise ValueError(f"Protocol {pid!r} missing source-linked claims")
    return contract


CENSOR_REVIEW_REVISION = "binding_censor_review_v1"
CENSOR_REVIEW_STATUSES: frozenset[str] = frozenset(
    {
        "explicit_right_censored",
        "explicit_left_censored",
        "explicit_exact_unflagged",
        "blank_inequality_unreviewed",
        "suspected_upper_limit_heap_same_value_bound",
        "suspected_upper_limit_heap_negative_max",
        "suspected_upper_limit_heap_study_negative_max",
        "non_quantitative",
    }
)
MEASUREMENT_GRANULARITY_STATUSES: frozenset[str] = frozenset(
    {
        "continuous_or_unflagged",
        "binned_decade_scale_unreviewed",
        "interval_range_comment_unreviewed",
        "non_quantitative",
    }
)
_DECADE_BIN_VALUES: frozenset[float] = frozenset(
    {100.0, 1_000.0, 10_000.0, 100_000.0, 1_000_000.0, 10_000_000.0}
)
_RANGE_COMMENT_RE = re.compile(
    r"\b(?:range|ranging)\s+between\s+\d|IC50\s+(?:was\s+)?between\s+\d",
    re.IGNORECASE,
)
LIMIT_APPLICABILITY_STATUSES: frozenset[str] = frozenset(
    {
        "not_applicable",
        "explicit_reported_bound",
        "suspected_limit_unconfirmed",
        "source_confirmed_study_limit",
        "suspected_limit_matching_study_ceiling",
    }
)
CENSOR_REVIEW_COLUMNS: tuple[str, ...] = (
    "censor_review_status",
    "censor_heap_cell_id",
    "censor_heap_n_rows",
    "censor_heap_negative_fraction",
    "limit_applicability_status",
    "measurement_granularity_status",
)


def _pick_series(df: pd.DataFrame, candidates: tuple[str, ...], default: str = "") -> pd.Series:
    for col in candidates:
        if col in df.columns:
            return df[col].astype("string").fillna(default).str.strip()
    return pd.Series(default, index=df.index, dtype="string")


def _pick_numeric_series(df: pd.DataFrame, candidates: tuple[str, ...]) -> pd.Series:
    for col in candidates:
        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce").astype("float64")
    return pd.Series(np.nan, index=df.index, dtype="float64")


def _build_study_key_series(df: pd.DataFrame) -> pd.Series:
    refs = _pick_series(df, ("reference_iri",))
    subs = _pick_series(df, ("submission_id",))
    pmids = _pick_series(df, ("pmid", "source_pmid"))
    sources = _pick_series(df, ("source", "source_dataset", "measurement_source"))
    key = refs.copy()
    blank = key.eq("")
    if blank.any():
        has_pmid = blank & pmids.ne("") & ~pmids.str.casefold().isin({"nan", "none", "<na>"})
        key.loc[has_pmid] = "pmid:" + pmids.loc[has_pmid]
    blank = key.eq("")
    if blank.any():
        has_sub = blank & subs.ne("")
        key.loc[has_sub] = "submission:" + subs.loc[has_sub]
    blank = key.eq("")
    if blank.any():
        key.loc[blank] = "source:" + sources.loc[blank].replace("", "unknown")
    return key


def _cell_digest(parts: tuple[str, ...]) -> str:
    joined = "|".join(parts).encode("utf-8")
    return "heap:" + hashlib.sha256(joined).hexdigest()[:16]


def review_binding_censoring(
    df: pd.DataFrame,
    *,
    min_heap_size: int = 3,
    min_negative_fraction: float = 0.5,
    protocol_registry: dict | None = None,
) -> pd.DataFrame:
    """Attach censoring and suspected-upper-limit heap review state without altering raw values.

    Implements the non-destructive censoring review requested in #721 across
    both binding affinity and stability assay frames (accepting either raw
    ``quantitative_value``/``measurement_units``/``measurement_inequality`` or
    canonical ``measurement_value``/``measurement_unit``/``raw_measurement_inequality``
    columns symmetrically).

    Invariants:
    - Never converts exact (``=``) or blank-inequality rows into right-censored
      bounds (``>`` / ``>=``).
    - Separates blank raw inequalities (``blank_inequality_unreviewed``) from
      explicit exact equalities (``explicit_exact_unflagged``).
    - Screens within-``(study, mhc, method, endpoint, unit)`` cells for
      suspected upper-limit heaps where exact/blank rows either share a value
      with an explicit right bound (``suspected_upper_limit_heap_same_value_bound``)
      or sit at the cell's maximum value with ``n_rows >= min_heap_size`` and
      qualitative negative fraction ``>= min_negative_fraction``
      (``suspected_upper_limit_heap_negative_max``).
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    if min_heap_size < 2:
        raise ValueError("min_heap_size must be >= 2")
    if not (0.0 <= min_negative_fraction <= 1.0):
        raise ValueError("min_negative_fraction must be in [0.0, 1.0]")

    registry = (
        binding_protocol_registry_contract() if protocol_registry is None else protocol_registry
    )
    result = df.copy()
    if len(result) == 0:
        result["censor_review_status"] = pd.Series(dtype="string")
        result["censor_heap_cell_id"] = pd.Series(dtype="string")
        result["censor_heap_n_rows"] = pd.Series(dtype="Int64")
        result["censor_heap_negative_fraction"] = pd.Series(dtype="float64")
        result["limit_applicability_status"] = pd.Series(dtype="string")
        result["measurement_granularity_status"] = pd.Series(dtype="string")
        return result

    # The heap screen selects subsets by row label. Nonunique labels make
    # those lookups many-to-many and can expand even a tiny panel (#1650).
    result.index = pd.RangeIndex(len(result))
    raw_ineq = _pick_series(result, ("raw_measurement_inequality", "measurement_inequality"))
    # Reviewed signs supersede the raw token for the limit screen only.
    reviewed = _pick_series(result, ("reviewed_measurement_inequality",))
    raw_ineq = raw_ineq.where(reviewed.eq(""), reviewed).replace({"≤": "<=", "≥": ">="})
    vals = _pick_numeric_series(result, ("measurement_value", "quantitative_value"))
    units = _pick_series(result, ("measurement_unit", "measurement_units"))
    mhcs = _pick_series(result, ("mhc_restriction", "reported_mhc_restriction", "allele"))
    methods = _pick_series(result, ("assay_method",))
    endpoints = _pick_series(result, ("response_measured", "endpoint_reported", "measurement_kind"))
    quals = _pick_series(result, ("qualitative_measurement", "qualitative_result")).str.casefold()
    pmids = _pick_series(result, ("pmid", "source_pmid"))
    mhc_classes = _pick_series(result, ("mhc_class",))
    study_keys = _build_study_key_series(result)

    finite_mask = np.isfinite(vals.to_numpy(dtype="float64", na_value=np.nan))
    finite = pd.Series(finite_mask, index=result.index, dtype=bool)
    right_mask = finite & raw_ineq.isin({">", ">="})
    left_mask = finite & raw_ineq.isin({"<", "<="})
    explicit_eq_mask = finite & raw_ineq.eq("=")
    blank_mask = finite & raw_ineq.eq("")
    exact_or_blank = explicit_eq_mask | blank_mask
    is_neg = quals.eq("negative")

    status = pd.Series("non_quantitative", index=result.index, dtype="string")
    status.loc[right_mask] = "explicit_right_censored"
    status.loc[left_mask] = "explicit_left_censored"
    status.loc[explicit_eq_mask] = "explicit_exact_unflagged"
    status.loc[blank_mask] = "blank_inequality_unreviewed"

    heap_cell_id = pd.Series("", index=result.index, dtype="string")
    heap_n_rows = pd.Series(0, index=result.index, dtype="Int64")
    heap_neg_frac = pd.Series(np.nan, index=result.index, dtype="float64")
    limit_status = pd.Series("not_applicable", index=result.index, dtype="string")
    limit_status.loc[right_mask | left_mask] = "explicit_reported_bound"
    granularity = pd.Series("non_quantitative", index=result.index, dtype="string")
    granularity.loc[finite] = "continuous_or_unflagged"

    # Build study-level documented upper ceilings (nM) from source-reviewed protocols.
    study_ceilings: dict[tuple[str, str], float] = {}
    for proto in registry.get("protocols", []):
        ceiling = proto.get("upper_measurement_limit_nm")
        if ceiling is None:
            continue
        pmid_str = str(proto["source"]["pmid"])
        classes = proto.get("scope", {}).get("allowed_mhc_classes") or [""]
        for cls_tok in classes:
            study_ceilings[(pmid_str, str(cls_tok))] = float(ceiling)

    if exact_or_blank.any():
        work = pd.DataFrame(
            {
                "_study": study_keys,
                "_mhc": mhcs,
                "_method": methods,
                "_endpoint": endpoints,
                "_unit": units,
                "_val": vals,
                "_exact_or_blank": exact_or_blank,
                "_right": right_mask,
                "_neg": is_neg,
            },
            index=result.index,
        )
        fin = work[finite]
        cell_cols = ["_study", "_mhc", "_method", "_endpoint", "_unit"]
        val_cols = [*cell_cols, "_val"]

        cell_max = fin.groupby(cell_cols, sort=False, observed=True)["_val"].transform("max")
        has_right_same_val = fin.groupby(val_cols, sort=False, observed=True)["_right"].transform(
            "any"
        )
        eb = fin[fin["_exact_or_blank"]]
        if not eb.empty:
            eb_grp = eb.groupby(val_cols, sort=False, observed=True)
            eb_count = eb_grp["_val"].transform("size")
            eb_neg_frac = eb_grp["_neg"].transform("mean")
            same_val_mask = has_right_same_val.loc[eb.index]
            neg_max_mask = (
                ~same_val_mask
                & eb["_val"].eq(cell_max.loc[eb.index])
                & eb_count.ge(min_heap_size)
                & eb_neg_frac.ge(min_negative_fraction)
            )
            flagged_mask = same_val_mask | neg_max_mask
            if flagged_mask.any():
                flagged_idx = eb.index[flagged_mask]
                same_idx = eb.index[same_val_mask]
                neg_idx = eb.index[neg_max_mask]
                if len(same_idx):
                    status.loc[same_idx] = "suspected_upper_limit_heap_same_value_bound"
                if len(neg_idx):
                    status.loc[neg_idx] = "suspected_upper_limit_heap_negative_max"
                cell_tuples = eb.loc[flagged_idx, cell_cols].itertuples(index=False, name=None)
                unique_digests: dict[tuple[str, ...], str] = {}
                digests = []
                for tup in cell_tuples:
                    str_tup = tuple(str(part) for part in tup)
                    digest = unique_digests.get(str_tup)
                    if digest is None:
                        digest = _cell_digest(str_tup)
                        unique_digests[str_tup] = digest
                    digests.append(digest)
                heap_cell_id.loc[flagged_idx] = pd.Series(
                    digests, index=flagged_idx, dtype="string"
                )
                heap_n_rows.loc[flagged_idx] = eb_count.loc[flagged_idx].astype("Int64")
                heap_neg_frac.loc[flagged_idx] = eb_neg_frac.loc[flagged_idx].astype("float64")
                limit_status.loc[flagged_idx] = "suspected_limit_unconfirmed"

        # Study-level negative-max ceiling screen (#1708): catches cross-allele
        # assay ceilings (e.g. PMID 22786768 at 50,000 nM across ~30 alleles)
        # where per-allele count < min_heap_size but the study max (>= 10,000 nM)
        # has >= 5 exact/blank rows that are >= 90% qualitatively Negative.
        study_cell_cols = ["_study", "_method", "_endpoint", "_unit"]
        is_nm_fin = finite & units.str.casefold().eq("nm")
        fin_nm = work[is_nm_fin]
        if not fin_nm.empty:
            st_size = fin_nm.groupby(study_cell_cols, sort=False, observed=True)["_val"].transform(
                "size"
            )
            st_max = fin_nm.groupby(study_cell_cols, sort=False, observed=True)["_val"].transform(
                "max"
            )
            st_n_below = (
                fin_nm["_val"]
                .lt(st_max)
                .groupby([fin_nm[c] for c in study_cell_cols], sort=False, observed=True)
                .transform("sum")
            )
            at_st_max_eb = (
                fin_nm["_exact_or_blank"]
                & fin_nm["_val"].eq(st_max)
                & st_max.ge(10_000.0)
                & st_size.ge(20)
                & st_n_below.ge(5)
                & status.loc[fin_nm.index].isin(
                    {"explicit_exact_unflagged", "blank_inequality_unreviewed"}
                )
            )
            if at_st_max_eb.any():
                cand = fin_nm[at_st_max_eb]
                c_grp = cand.groupby(study_cell_cols, sort=False, observed=True)
                c_count = c_grp["_val"].transform("size")
                c_neg_frac = c_grp["_neg"].transform("mean")
                study_neg_mask = c_count.ge(5) & c_neg_frac.ge(0.90)
                if study_neg_mask.any():
                    s_idx = cand.index[study_neg_mask]
                    status.loc[s_idx] = "suspected_upper_limit_heap_study_negative_max"
                    s_digests: dict[tuple[str, ...], str] = {}
                    s_ids = []
                    for tup in cand.loc[s_idx, study_cell_cols].itertuples(index=False, name=None):
                        key = ("study_max", *(str(p) for p in tup))
                        if key not in s_digests:
                            s_digests[key] = _cell_digest(key)
                        s_ids.append(s_digests[key])
                    heap_cell_id.loc[s_idx] = pd.Series(s_ids, index=s_idx, dtype="string")
                    heap_n_rows.loc[s_idx] = c_count.loc[s_idx].astype("Int64")
                    heap_neg_frac.loc[s_idx] = c_neg_frac.loc[s_idx].astype("float64")
                    limit_status.loc[s_idx] = "suspected_limit_unconfirmed"

    # Non-destructive granularity screen (#1708): separate decade-binned upper
    # endpoints (e.g. {100, 1000, 10000, 100000}) and explicit range-comment rows
    # from continuous IC50/KD measurements without modifying raw values.
    is_nm_finite = finite & units.str.casefold().eq("nm")
    if is_nm_finite.any():
        nm_work = pd.DataFrame(
            {
                "_study": study_keys.loc[is_nm_finite],
                "_method": methods.loc[is_nm_finite],
                "_endpoint": endpoints.loc[is_nm_finite],
                "_is_p10": vals.loc[is_nm_finite].isin(_DECADE_BIN_VALUES),
            },
            index=result.index[is_nm_finite],
        )
        nm_grp = nm_work.groupby(["_study", "_method", "_endpoint"], sort=False, observed=True)
        nm_n = nm_grp["_is_p10"].transform("size")
        nm_p10_frac = nm_grp["_is_p10"].transform("mean")
        binned_idx = nm_work.index[nm_n.ge(10) & nm_p10_frac.ge(0.90)]
        if len(binned_idx):
            granularity.loc[binned_idx] = "binned_decade_scale_unreviewed"

    comments = _pick_series(result, ("assay_comments",))
    if finite.any() and comments.ne("").any():
        range_mask = finite & comments.str.contains(_RANGE_COMMENT_RE, na=False)
        if range_mask.any():
            granularity.loc[range_mask] = "interval_range_comment_unreviewed"

    # Annotate source-confirmed study ceilings where unit is nM (without mutating inequalities).
    if study_ceilings:
        is_nm = units.str.casefold().eq("nm")
        for (pmid_str, cls_tok), ceiling_nm in study_ceilings.items():
            in_study = finite & is_nm & pmids.eq(pmid_str)
            if cls_tok:
                in_study = in_study & mhc_classes.eq(cls_tok)
            if not in_study.any():
                continue
            confirmed_right = in_study & right_mask & vals.ge(ceiling_nm)
            if confirmed_right.any():
                limit_status.loc[confirmed_right] = "source_confirmed_study_limit"
            exact_at_ceiling = in_study & exact_or_blank & vals.ge(ceiling_nm)
            if exact_at_ceiling.any():
                limit_status.loc[exact_at_ceiling] = "suspected_limit_matching_study_ceiling"

    result["censor_review_status"] = status
    result["censor_heap_cell_id"] = heap_cell_id
    result["censor_heap_n_rows"] = heap_n_rows
    result["censor_heap_negative_fraction"] = heap_neg_frac
    result["limit_applicability_status"] = limit_status
    result["measurement_granularity_status"] = granularity
    result.index = df.index
    return result


def summarize_binding_censoring_reviews(df: pd.DataFrame) -> dict:
    """Summarize censoring and suspected-limit heap review counts across a binding/stability frame."""
    reviewed = df if "censor_review_status" in df.columns else review_binding_censoring(df)
    statuses = reviewed["censor_review_status"].astype("string")
    limits = reviewed["limit_applicability_status"].astype("string")
    gran = (
        reviewed["measurement_granularity_status"].astype("string")
        if "measurement_granularity_status" in reviewed.columns
        else pd.Series("continuous_or_unflagged", index=reviewed.index, dtype="string")
    )
    suspected_mask = statuses.isin(
        {
            "suspected_upper_limit_heap_same_value_bound",
            "suspected_upper_limit_heap_negative_max",
            "suspected_upper_limit_heap_study_negative_max",
        }
    )
    cells = {
        val for val in reviewed.loc[suspected_mask, "censor_heap_cell_id"].astype("string") if val
    }
    return {
        "review_revision": CENSOR_REVIEW_REVISION,
        "n_rows": len(reviewed),
        "n_explicit_right_censored_rows": int(statuses.eq("explicit_right_censored").sum()),
        "n_explicit_left_censored_rows": int(statuses.eq("explicit_left_censored").sum()),
        "n_explicit_exact_unflagged_rows": int(statuses.eq("explicit_exact_unflagged").sum()),
        "n_blank_inequality_unreviewed_rows": int(statuses.eq("blank_inequality_unreviewed").sum()),
        "n_suspected_heap_rows": int(suspected_mask.sum()),
        "n_suspected_heap_cells": len(cells),
        "by_censor_review_status": dict(sorted(Counter(statuses).items())),
        "by_limit_applicability_status": dict(sorted(Counter(limits).items())),
        "by_measurement_granularity_status": dict(sorted(Counter(gran).items())),
    }


UNIT_REVIEW_REVISION = "binding_unit_reviews_v1"
UNIT_REVIEW_YAML_SOURCE = files("hitlist").joinpath("data/binding_unit_reviews.yaml")
UNIT_QC_FLAGS: frozenset[str] = frozenset(
    {
        "",
        "unit_suspect_hours_as_minutes",
        "unit_suspect_header_vs_deposit_conflict",
        "unit_suspect_rate_scale_conflict",
        "unit_suspect_10x_scale_conflict",
        "unit_prefix_unverified",
        "reciprocal_scale_conflict",
        "upstream_unit_changed_requires_rereview",
    }
)
UNIT_REVIEW_STATUSES: frozenset[str] = frozenset(
    {
        "not_unit_reviewed",
        "unit_suspect_hours_as_minutes",
        "unit_suspect_header_vs_deposit_conflict",
        "unit_suspect_rate_scale_conflict",
        "unit_suspect_10x_scale_conflict",
        "unit_prefix_unverified",
        "reciprocal_scale_conflict",
        "upstream_unit_changed_requires_rereview",
    }
)
UNIT_REVIEW_COLUMNS: tuple[str, ...] = (
    "unit_qc_flag",
    "unit_review_status",
    "unit_review_id",
    "unit_review_note",
)

_IEDB_REF_ID_RE = re.compile(r"^https?://(?:www\.)?iedb\.org/reference/(\d+)/?$", re.IGNORECASE)
_PUBMED_URL_ID_RE = re.compile(r"^https?://pubmed\.ncbi\.nlm\.nih\.gov/(\d+)/?$", re.IGNORECASE)


def _load_and_validate_unit_reviews(path=UNIT_REVIEW_YAML_SOURCE) -> dict:
    doc = load_curation_yaml(path)
    if not isinstance(doc, dict):
        raise ValueError("Binding unit review YAML must be a mapping")
    if doc.get("schema_version") != 1 or doc.get("revision") != UNIT_REVIEW_REVISION:
        raise ValueError("Unsupported binding unit review revision")
    reviews = doc.get("reviews")
    if not isinstance(reviews, list) or not reviews:
        raise ValueError("Binding unit review YAML missing reviews list")
    seen_ids: set[str] = set()
    for review in reviews:
        if not isinstance(review, dict):
            raise ValueError("Each binding unit review entry must be a mapping")
        review_id = str(review.get("review_id") or "").strip()
        if not review_id or review_id in seen_ids:
            raise ValueError(f"Duplicate or missing unit review_id: {review_id!r}")
        seen_ids.add(review_id)
        flag = str(review.get("unit_qc_flag") or "").strip()
        if not flag or flag not in UNIT_QC_FLAGS:
            raise ValueError(f"Unknown unit_qc_flag {flag!r} in {review_id!r}")
        status = str(review.get("unit_review_status") or "").strip()
        if status not in UNIT_REVIEW_STATUSES:
            raise ValueError(f"Unknown unit_review_status {status!r} in {review_id!r}")
        if not str(review.get("reference_iri") or "").strip():
            raise ValueError(f"Unit review {review_id!r} missing reference_iri")
        if not str(review.get("expected_measurement_unit") or "").strip():
            raise ValueError(f"Unit review {review_id!r} missing expected_measurement_unit")
    return doc


@lru_cache(maxsize=1)
def _cached_default_unit_reviews() -> dict:
    return _load_and_validate_unit_reviews(UNIT_REVIEW_YAML_SOURCE)


def binding_unit_review_registry(path=None) -> dict:
    """Load and validate the declarative binding/stability unit-QC review registry (#1142)."""
    if path is None:
        return _cached_default_unit_reviews()
    return _load_and_validate_unit_reviews(path)


def review_binding_units(df: pd.DataFrame, *, registry: dict | None = None) -> pd.DataFrame:
    """Attach unit-QC review flags without mutating raw values or reported units (#1142).

    Matches reviewed references (e.g., IEDB direct submissions ``reference/1014192``
    and ``reference/1014194`` where hours-scale iTopia EDS half-lives are tagged as
    ``min``) strictly on the reviewed endpoint so other endpoints in the same
    submission (such as ``IC50`` in ``nM``) remain unflagged. If upstream IEDB later
    changes the reported unit away from the reviewed string, rows are tagged
    ``upstream_unit_changed_requires_rereview``.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    doc = binding_unit_review_registry() if registry is None else registry
    result = df.copy()
    if len(result) == 0:
        for col in UNIT_REVIEW_COLUMNS:
            result[col] = pd.Series(dtype="string")
        return result

    refs = _pick_series(result, ("reference_iri",))
    subs = _pick_series(result, ("submission_id",))
    responses = _pick_series(result, ("response_measured",)).str.casefold()
    kinds = _pick_series(result, ("binding_endpoint_family", "measurement_kind")).str.casefold()
    units = _pick_series(
        result,
        ("raw_measurement_unit", "raw_measurement_units", "measurement_units", "measurement_unit"),
    ).str.casefold()
    has_comments_col = "assay_comments" in result.columns
    comments = _pick_series(result, ("assay_comments",)) if has_comments_col else None

    qc_flag = pd.Series("", index=result.index, dtype="string")
    review_status = pd.Series("not_unit_reviewed", index=result.index, dtype="string")
    review_id_col = pd.Series("", index=result.index, dtype="string")
    review_note = pd.Series("", index=result.index, dtype="string")

    for review in doc["reviews"]:
        ref_iri = str(review["reference_iri"]).strip()
        sub_id = str(review.get("submission_id") or "").strip()
        in_ref = refs.eq(ref_iri)
        if sub_id:
            in_ref = in_ref | (refs.eq("") & subs.eq(sub_id))
        if not in_ref.any():
            continue

        exp_resp = str(review.get("expected_response_measured") or "").strip().casefold()
        exp_kind = str(review.get("expected_measurement_kind") or "").strip().casefold()
        endpoint_match = pd.Series(False, index=result.index, dtype=bool)
        if exp_resp:
            endpoint_match = endpoint_match | responses.eq(exp_resp)
        if exp_kind:
            endpoint_match = endpoint_match | kinds.eq(exp_kind)
        if not exp_resp and not exp_kind:
            endpoint_match = pd.Series(True, index=result.index, dtype=bool)

        in_scope = in_ref & endpoint_match
        if ids := review.get("assay_ids"):
            iris = [f"http://www.iedb.org/assay/{i}" for i in ids]
            in_scope &= _pick_series(result, ("assay_iri",)).isin(iris)
            if "source" in result:
                in_scope &= _pick_series(result, ("source",)).eq("iedb")
        if not in_scope.any():
            continue

        exp_unit = str(review["expected_measurement_unit"]).strip().casefold()
        unit_matches = units.eq(exp_unit)
        comment_ok = pd.Series(True, index=result.index, dtype=bool)
        exp_substr = str(review.get("expected_comment_substring") or "").strip()
        if comments is not None and exp_substr:
            non_empty_comment = comments.ne("")
            comment_ok = ~(
                non_empty_comment & ~comments.str.contains(exp_substr, case=False, regex=False)
            )

        exact_mask = in_scope & unit_matches & comment_ok
        drift_mask = in_scope & (~unit_matches) & units.ne("")
        note_text = " ".join(str(review.get("rationale") or "").split())

        if exact_mask.any():
            qc_flag.loc[exact_mask] = str(review["unit_qc_flag"])
            review_status.loc[exact_mask] = str(review["unit_review_status"])
            review_id_col.loc[exact_mask] = str(review["review_id"])
            review_note.loc[exact_mask] = note_text

        if drift_mask.any():
            qc_flag.loc[drift_mask] = "upstream_unit_changed_requires_rereview"
            review_status.loc[drift_mask] = "upstream_unit_changed_requires_rereview"
            review_id_col.loc[drift_mask] = str(review["review_id"])
            review_note.loc[drift_mask] = (
                f"Upstream unit drifted away from reviewed {exp_unit!r}; re-verify primary source."
            )

    result["unit_qc_flag"] = qc_flag
    result["unit_review_status"] = review_status
    result["unit_review_id"] = review_id_col
    result["unit_review_note"] = review_note
    return result


def refresh_binding_units(df: pd.DataFrame) -> pd.DataFrame:
    """Recheck assay-specific holds even on previously qualified inputs."""
    if "unit_qc_flag" not in df:
        return review_binding_units(df)
    if "assay_iri" not in df:
        return df
    ids = [
        f"http://www.iedb.org/assay/{aid}"
        for review in binding_unit_review_registry()["reviews"]
        for aid in review.get("assay_ids", ())
    ]
    positions = np.flatnonzero(df.assay_iri.isin(ids))
    if len(positions):
        reviewed = review_binding_units(df.iloc[positions])
        matched = reviewed.unit_review_id.ne("").to_numpy()
        if not matched.any():
            return df
        positions = positions[matched]
        reviewed = reviewed.iloc[matched]
        for field in UNIT_REVIEW_COLUMNS:
            if field not in df:
                df[field] = pd.Series("", index=df.index, dtype="string")
            df[field] = df[field].astype("string")
            df.iloc[positions, df.columns.tolist().index(field)] = reviewed[field].array
    return df


def summarize_binding_unit_reviews(df: pd.DataFrame) -> dict:
    """Summarize unit-QC review counts across a binding/stability DataFrame (#1142)."""
    reviewed = df if "unit_qc_flag" in df.columns else review_binding_units(df)
    flags = reviewed["unit_qc_flag"].astype("string").fillna("")
    statuses = reviewed["unit_review_status"].astype("string").fillna("")
    return {
        "review_revision": UNIT_REVIEW_REVISION,
        "n_rows": len(reviewed),
        "n_flagged_rows": int(flags.ne("").sum()),
        "by_unit_qc_flag": dict(sorted(Counter(val for val in flags if val).items())),
        "by_unit_review_status": dict(sorted(Counter(statuses).items())),
    }


TARGET_REVIEW_REVISION = "binding_target_reviews_v1"
TARGET_REVIEW_YAML_SOURCE = files("hitlist").joinpath("data/binding_target_reviews.yaml")
TARGET_REVIEW_STATUSES: frozenset[str] = frozenset(
    {
        "not_target_reviewed",
        "non_pmhc_stability_target_excluded",
        "upstream_target_changed_requires_rereview",
    }
)
TARGET_REVIEW_COLUMNS: tuple[str, ...] = (
    "measured_complex_target",
    "target_review_status",
    "target_review_id",
    "target_review_note",
)

_IEDB_ASSAY_ID_RE = re.compile(r"^https?://(?:www\.)?iedb\.org/assay/(\d+)/?$", re.IGNORECASE)


def _normalize_assay_key(value: str) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    m = _IEDB_ASSAY_ID_RE.match(text)
    if m:
        return f"iedb_assay:{m.group(1)}"
    return text.casefold()


@lru_cache(maxsize=1)
def _binding_peptide_reviews() -> dict[tuple[int, str, str], tuple[str, str]]:
    """Validate the reviewed IEDB binding table transcription corrections."""
    doc = load_curation_yaml(files("hitlist").joinpath("data/binding_peptide_reviews.yaml"))
    if doc.get("schema_version") != 1:
        raise ValueError("Unsupported binding peptide review schema")
    reviews = {}
    for row in doc["reviews"]:
        assay = _normalize_assay_key(row["assay_iri"])
        original = row["deposited_peptide"]
        reviewed = row["reviewed_peptide"]
        key = (int(row["pmid"]), assay, original)
        if (
            not assay.startswith("iedb_assay:")
            or not row["evidence"].strip()
            or not re.fullmatch("[A-Z]+", reviewed)
            or original == reviewed
            or original.replace(" ", "") != reviewed
            or key in reviews
        ):
            raise ValueError(f"Invalid or duplicate binding peptide review for {assay}")
        reviews[key] = (reviewed, row["review_id"])
    return reviews


def reviewed_binding_peptide(
    source: str, pmid: int | None, assay_iri: str, peptide: str
) -> tuple[str, str] | None:
    """Look up one exact IEDB transcription correction.

    Returns
    -------
    tuple or None
        Reviewed peptide and review identifier when the deposit matches.
    """
    if source != "iedb" or pmid is None:
        return None
    return _binding_peptide_reviews().get((pmid, _normalize_assay_key(assay_iri), peptide))


def _load_and_validate_target_reviews(path=TARGET_REVIEW_YAML_SOURCE) -> dict:
    doc = load_curation_yaml(path)
    if not isinstance(doc, dict):
        raise ValueError("Binding target review YAML must be a mapping")
    if doc.get("schema_version") != 1 or doc.get("revision") != TARGET_REVIEW_REVISION:
        raise ValueError("Unsupported binding target review revision")
    reviews = doc.get("reviews")
    if not isinstance(reviews, list) or not reviews:
        raise ValueError("Binding target review YAML missing reviews list")
    seen_ids: set[str] = set()
    for review in reviews:
        if not isinstance(review, dict):
            raise ValueError("Each binding target review entry must be a mapping")
        review_id = str(review.get("review_id") or "").strip()
        if not review_id or review_id in seen_ids:
            raise ValueError(f"Duplicate or missing target review_id: {review_id!r}")
        seen_ids.add(review_id)
        status = str(review.get("target_review_status") or "").strip()
        if status not in TARGET_REVIEW_STATUSES:
            raise ValueError(f"Unknown target_review_status {status!r} in {review_id!r}")
        if not str(review.get("measured_complex_target") or "").strip():
            raise ValueError(f"Target review {review_id!r} missing measured_complex_target")
        iris = review.get("assay_iris")
        ref_iri = str(review.get("reference_iri") or "").strip()
        has_iris = isinstance(iris, list) and bool(iris)
        if not has_iris and not ref_iri:
            raise ValueError(
                f"Target review {review_id!r} missing assay_iris list or reference_iri"
            )
    return doc


@lru_cache(maxsize=1)
def _cached_default_target_reviews() -> dict:
    return _load_and_validate_target_reviews(TARGET_REVIEW_YAML_SOURCE)


def binding_target_review_registry(path=None) -> dict:
    """Load and validate the declarative binding/stability target-review registry (#1223)."""
    if path is None:
        return _cached_default_target_reviews()
    return _load_and_validate_target_reviews(path)


def review_binding_targets(df: pd.DataFrame, *, registry: dict | None = None) -> pd.DataFrame:
    """Annotate reviewed non-pMHC stability targets without mutating raw source fields (#1223).

    Specifically identifies assays such as PMID 22737070 IEDB assays 2372143-2372148
    (pentamer-staining TCR avidity decay on patient CD8+ T cells) while leaving
    purified IC50 rows in the same PMID and genuine scTCR-probed pMHC stability
    assays (e.g. PMID 19755422 assay 3477337) untouched as ``pmhc_complex``.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    doc = binding_target_review_registry() if registry is None else registry
    result = df.copy()
    if len(result) == 0:
        for col in TARGET_REVIEW_COLUMNS:
            result[col] = pd.Series(dtype="string")
        return result

    raw_iris = _pick_series(result, ("assay_iri", "source_assay_id"))
    assay_keys = raw_iris.map(_normalize_assay_key)
    refs = _pick_series(result, ("reference_iri",))
    pmids = _pick_numeric_series(result, ("pmid", "source_pmid"))
    responses = _pick_series(result, ("response_measured",)).str.casefold()
    kinds = _pick_series(result, ("binding_endpoint_family", "measurement_kind")).str.casefold()
    methods = _pick_series(result, ("assay_method",)).str.casefold()

    target_col = pd.Series("pmhc_complex", index=result.index, dtype="string")
    status_col = pd.Series("not_target_reviewed", index=result.index, dtype="string")
    review_id_col = pd.Series("", index=result.index, dtype="string")
    note_col = pd.Series("", index=result.index, dtype="string")

    for review in doc["reviews"]:
        iris = review.get("assay_iris")
        if isinstance(iris, list) and iris:
            expected_keys = {_normalize_assay_key(iri) for iri in iris}
            in_assays = assay_keys.isin(expected_keys)
        else:
            ref_iri = str(review.get("reference_iri") or "").strip()
            in_assays = refs.eq(ref_iri)
            exp_pmid = review.get("expected_pmid")
            if exp_pmid is not None and pmids.notna().any():
                in_assays = in_assays | (refs.eq("") & pmids.eq(float(exp_pmid)))
        if not in_assays.any():
            continue

        exp_resp = str(review.get("expected_response_measured") or "").strip().casefold()
        exp_kind = str(review.get("expected_measurement_kind") or "").strip().casefold()
        exp_method = str(review.get("expected_assay_method") or "").strip().casefold()

        endpoint_ok = pd.Series(False, index=result.index, dtype=bool)
        if exp_resp:
            endpoint_ok = endpoint_ok | responses.eq(exp_resp)
        if exp_kind:
            endpoint_ok = endpoint_ok | kinds.eq(exp_kind)
        if not exp_resp and not exp_kind:
            endpoint_ok = pd.Series(True, index=result.index, dtype=bool)

        method_ok = (
            methods.eq(exp_method) | methods.eq("")
            if exp_method
            else pd.Series(True, index=result.index, dtype=bool)
        )
        exact_mask = in_assays & endpoint_ok & method_ok
        # Reference-scoped reviews (without assay_iris) only target matching endpoints
        # so other endpoints in the same paper (e.g. IC50) are left untouched (#1718).
        if isinstance(iris, list) and iris:
            drift_mask = in_assays & ~exact_mask
        else:
            drift_mask = in_assays & endpoint_ok & ~method_ok
        note_text = " ".join(str(review.get("rationale") or "").split())

        if exact_mask.any():
            target_col.loc[exact_mask] = str(review["measured_complex_target"])
            status_col.loc[exact_mask] = str(review["target_review_status"])
            review_id_col.loc[exact_mask] = str(review["review_id"])
            note_col.loc[exact_mask] = note_text
        if drift_mask.any():
            status_col.loc[drift_mask] = "upstream_target_changed_requires_rereview"
            review_id_col.loc[drift_mask] = str(review["review_id"])
            note_col.loc[drift_mask] = (
                "Upstream assay endpoint/method drifted away from reviewed target scope; re-verify primary source."
            )

    result["measured_complex_target"] = target_col
    result["target_review_status"] = status_col
    result["target_review_id"] = review_id_col
    result["target_review_note"] = note_col
    return result


def refresh_binding_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Recheck assay- and reference-scoped target reviews on pre-qualified frames (#1718)."""
    if "target_review_status" not in df.columns:
        return review_binding_targets(df)
    doc = binding_target_review_registry()
    assay_keys_wanted = {
        _normalize_assay_key(iri)
        for review in doc["reviews"]
        for iri in (review.get("assay_iris") or ())
    }
    refs_wanted = {
        str(review.get("reference_iri") or "").strip()
        for review in doc["reviews"]
        if not review.get("assay_iris") and review.get("reference_iri")
    }
    pmids_wanted = {
        float(review["expected_pmid"])
        for review in doc["reviews"]
        if not review.get("assay_iris") and review.get("expected_pmid") is not None
    }
    mask = pd.Series(False, index=df.index, dtype=bool)
    if assay_keys_wanted and ("assay_iri" in df.columns or "source_assay_id" in df.columns):
        mask = mask | _pick_series(df, ("assay_iri", "source_assay_id")).map(
            _normalize_assay_key
        ).isin(assay_keys_wanted)
    if refs_wanted and "reference_iri" in df.columns:
        mask = mask | _pick_series(df, ("reference_iri",)).isin(refs_wanted)
    if pmids_wanted and ("pmid" in df.columns or "source_pmid" in df.columns):
        mask = mask | _pick_numeric_series(df, ("pmid", "source_pmid")).isin(pmids_wanted)
    positions = np.flatnonzero(mask.to_numpy(dtype=bool, na_value=False))
    if not len(positions):
        return df
    reviewed = review_binding_targets(df.iloc[positions])
    matched = reviewed["target_review_id"].ne("").to_numpy()
    if not matched.any():
        return df
    positions = positions[matched]
    reviewed = reviewed.iloc[matched]
    for field in TARGET_REVIEW_COLUMNS:
        if field not in df.columns:
            df[field] = pd.Series("", index=df.index, dtype="string")
        df[field] = df[field].astype("string")
        df.iloc[positions, df.columns.tolist().index(field)] = reviewed[field].array
    return df


def _canonical_study_id_from_ref(ref_iri: str) -> str:
    m = _IEDB_REF_ID_RE.match(ref_iri)
    if m:
        return f"iedb_ref:{m.group(1)}"
    m = _PUBMED_URL_ID_RE.match(ref_iri)
    if m:
        return f"pmid:{int(m.group(1))}"
    return f"ref:{ref_iri}"


def canonical_binding_study_id(df: pd.DataFrame) -> pd.Series:
    """Derive a guaranteed non-empty canonical ``study_id`` for every binding/stability row (#1142).

    Priority order:
    1. Valid integer ``pmid`` (or ``source_pmid``) -> ``"pmid:<int>"``.
    2. Non-empty ``reference_iri`` -> ``"iedb_ref:<id>"`` for IEDB reference URLs,
       ``"pmid:<int>"`` for PubMed URLs, or ``"ref:<iri>"`` otherwise.
    3. Non-empty ``submission_id`` -> ``"iedb_submission:<id>"``.
    4. Non-empty ``source`` / ``source_dataset`` -> ``"source:<name>"``.
    5. Fallback -> ``"unknown_study"``.

    Guarantees distinct null-PMID IEDB direct submissions (such as ``reference/1014192``
    and ``reference/1014194``) never collapse into a single study bucket.
    """
    if len(df) == 0:
        return pd.Series(dtype="string")

    n_rows = len(df)
    pmid_num = _pick_numeric_series(df, ("pmid", "source_pmid"))
    pmid_arr = pmid_num.to_numpy(dtype=np.float64, na_value=np.nan)
    valid_pmid = np.isfinite(pmid_arr) & (pmid_arr > 0)

    out_arr = np.full(n_rows, "", dtype=object)
    if valid_pmid.any():
        p_ints = pmid_arr[valid_pmid].astype(np.int64)
        p_codes, p_uniq = pd.factorize(p_ints, sort=False)
        p_labels = np.array([f"pmid:{int(v)}" for v in p_uniq.tolist()], dtype=object)
        out_arr[valid_pmid] = p_labels[p_codes]

    need_mask = ~valid_pmid
    if need_mask.any():
        refs = _pick_series(df, ("reference_iri",))
        need_pos = np.flatnonzero(need_mask)
        sub_refs = refs.iloc[need_pos]
        has_ref = sub_refs.ne("").to_numpy(dtype=bool)
        if has_ref.any():
            ref_pos = need_pos[has_ref]
            r_codes, r_uniq = pd.factorize(sub_refs.iloc[np.flatnonzero(has_ref)], sort=False)
            r_labels = np.array(
                [_canonical_study_id_from_ref(str(r)) for r in r_uniq.tolist()], dtype=object
            )
            out_arr[ref_pos] = r_labels[r_codes]
            need_mask[ref_pos] = out_arr[ref_pos] == ""

    if need_mask.any():
        subs = _pick_series(df, ("submission_id",))
        need_pos = np.flatnonzero(need_mask)
        sub_vals = subs.iloc[need_pos]
        has_sub = sub_vals.ne("").to_numpy(dtype=bool)
        if has_sub.any():
            sub_pos = need_pos[has_sub]
            s_codes, s_uniq = pd.factorize(sub_vals.iloc[np.flatnonzero(has_sub)], sort=False)
            s_labels = np.array([f"iedb_submission:{s}" for s in s_uniq.tolist()], dtype=object)
            out_arr[sub_pos] = s_labels[s_codes]
            need_mask[sub_pos] = False

    if need_mask.any():
        sources = _pick_series(df, ("source", "source_dataset"))
        need_pos = np.flatnonzero(need_mask)
        src_vals = sources.iloc[need_pos]
        has_src = src_vals.ne("").to_numpy(dtype=bool)
        if has_src.any():
            src_pos = need_pos[has_src]
            sc_codes, sc_uniq = pd.factorize(src_vals.iloc[np.flatnonzero(has_src)], sort=False)
            sc_labels = np.array([f"source:{s}" for s in sc_uniq.tolist()], dtype=object)
            out_arr[src_pos] = sc_labels[sc_codes]
            need_mask[src_pos] = False

    if need_mask.any():
        out_arr[need_mask] = "unknown_study"

    return pd.Series(out_arr, index=df.index, dtype="string")


CONDITION_REVIEW_REVISION = "binding_condition_reviews_v1"
CONDITION_REVIEW_YAML_SOURCE = files("hitlist").joinpath("data/binding_condition_reviews.yaml")
CONDITION_REVIEW_STATUSES: frozenset[str] = frozenset(
    {
        "not_condition_reviewed",
        "resolved_opposite_calls",
        "ambiguous_unresolved",
        "upstream_comment_changed_requires_rereview",
    }
)
CONDITION_REVIEW_COLUMNS: tuple[str, ...] = (
    "published_aggregate_qualitative_measurement",
    "condition_call_status",
    "condition_call_scope",
    "condition_review_id",
    "condition_pattern_id",
    "condition_parameter",
    "condition_label",
    "condition_value",
    "condition_unit",
    "condition_qualitative_measurement",
    "baseline_condition_status",
)


def _normalize_comment_whitespace(value: object) -> str:
    return " ".join(str(value or "").split()).strip()


def _normalize_reference_key(value: object) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    m = _IEDB_REF_ID_RE.match(text)
    if m:
        return f"iedb_ref:{m.group(1)}"
    return text.casefold()


def _load_and_validate_condition_reviews(path=CONDITION_REVIEW_YAML_SOURCE) -> dict:
    doc = load_curation_yaml(path)
    if not isinstance(doc, dict):
        raise ValueError("Binding condition review YAML must be a mapping")
    if doc.get("schema_version") != 1 or doc.get("revision") != CONDITION_REVIEW_REVISION:
        raise ValueError("Unsupported binding condition review revision")
    reviews = doc.get("reviews")
    if not isinstance(reviews, list) or not reviews:
        raise ValueError("Binding condition review YAML missing reviews list")
    seen_ids: set[str] = set()
    for review in reviews:
        if not isinstance(review, dict):
            raise ValueError("Each binding condition review entry must be a mapping")
        review_id = str(review.get("review_id") or "").strip()
        if not review_id or review_id in seen_ids:
            raise ValueError(f"Duplicate or missing condition review_id: {review_id!r}")
        seen_ids.add(review_id)
        if review.get("pmid") in (None, "") and not str(review.get("reference_iri") or "").strip():
            raise ValueError(f"Condition review {review_id!r} must specify pmid or reference_iri")
        patterns = review.get("comment_patterns")
        if not isinstance(patterns, list) or not patterns:
            raise ValueError(f"Condition review {review_id!r} missing comment_patterns list")
        seen_patterns: set[str] = set()
        for pat in patterns:
            pat_id = str(pat.get("pattern_id") or "").strip()
            if not pat_id or pat_id in seen_patterns:
                raise ValueError(f"Duplicate or missing pattern_id {pat_id!r} in {review_id!r}")
            seen_patterns.add(pat_id)
            status = str(pat.get("status") or "").strip()
            if status not in CONDITION_REVIEW_STATUSES:
                raise ValueError(f"Unknown condition_call_status {status!r} in {pat_id!r}")
            if not _normalize_comment_whitespace(pat.get("exact_comment")):
                raise ValueError(f"Condition pattern {pat_id!r} missing exact_comment")
    return doc


@lru_cache(maxsize=1)
def _cached_default_condition_reviews() -> dict:
    return _load_and_validate_condition_reviews(CONDITION_REVIEW_YAML_SOURCE)


def binding_condition_review_registry(path=None) -> dict:
    """Load and validate the declarative binding condition-level review registry (#1580)."""
    if path is None:
        return _cached_default_condition_reviews()
    return _load_and_validate_condition_reviews(path)


def expand_binding_condition_calls(
    df: pd.DataFrame,
    *,
    registry: dict | None = None,
) -> pd.DataFrame:
    """Expose condition-specific calls hidden behind aggregate binding summaries (#1580).

    For reviewed studies such as ``PMID 39890694`` (``iedb_ref:1047082``):
    - Preserves the published aggregate ``qualitative_measurement`` and original
      source scope (``assay_iri``, ``pmid``, ``reference_iri``, ``assay_comments``)
      on every emitted row without adding the aggregate as a third independent
      experiment row.
    - Expands resolved opposite-call comments (130 lower-only at 1 ug/ml such as
      assay ``23005167``; 153 higher-only at 10 ug/ml such as assay ``23005162``)
      into paired condition-specific Positive / Negative rows while leaving the
      unreported baseline (0 ug/ml) ``unresolved``.
    - Leaves ambiguous comments (332 ``1 or 10 ug/ml`` records such as assay
      ``23005160``) unexpanded as ``ambiguous_unresolved`` with
      ``condition_call_scope='published_aggregate_only'``.
    - Aggregating by source ``assay_iri`` still yields all 615 published
      positives.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    doc = binding_condition_review_registry() if registry is None else registry

    if df.empty:
        out = df.copy()
        for col in CONDITION_REVIEW_COLUMNS:
            out[col] = pd.Series(dtype="float64" if col == "condition_value" else "string")
        return out

    pmids_num = _pick_numeric_series(df, ("pmid", "source_pmid"))
    refs_norm = _pick_series(df, ("reference_iri",)).map(_normalize_reference_key)
    comments_norm = _pick_series(df, ("assay_comments", "comments")).map(
        _normalize_comment_whitespace
    )
    quals_raw = _pick_series(df, ("qualitative_measurement", "source_qualitative_result"))

    # Pre-index reviews by pmid and normalized reference_iri.
    reviews_list: list[dict] = list(doc["reviews"])
    review_indexes: list[tuple[int | None, str, dict, dict[str, dict]]] = []
    for rev in reviews_list:
        rev_pmid = int(rev["pmid"]) if rev.get("pmid") not in (None, "") else None
        rev_ref = _normalize_reference_key(rev.get("reference_iri"))
        pat_map = {
            _normalize_comment_whitespace(p["exact_comment"]): p
            for p in rev.get("comment_patterns") or ()
        }
        review_indexes.append((rev_pmid, rev_ref, rev, pat_map))

    base_records = df.to_dict("records")
    out_rows: list[dict] = []
    for idx, rec in enumerate(base_records):
        row_pmid_val = pmids_num.iloc[idx]
        row_pmid = int(row_pmid_val) if pd.notna(row_pmid_val) else None
        row_ref = str(refs_norm.iloc[idx])
        row_comment = str(comments_norm.iloc[idx])
        pub_qual = str(quals_raw.iloc[idx])

        matched_review: dict | None = None
        matched_pat_map: dict[str, dict] = {}
        for rev_pmid, rev_ref, rev, pat_map in review_indexes:
            pmid_ok = rev_pmid is not None and row_pmid == rev_pmid
            ref_ok = bool(rev_ref) and row_ref == rev_ref
            if pmid_ok or ref_ok:
                matched_review = rev
                matched_pat_map = pat_map
                break

        if matched_review is None:
            out_rows.append(
                {
                    **rec,
                    "published_aggregate_qualitative_measurement": pub_qual,
                    "condition_call_status": "not_condition_reviewed",
                    "condition_call_scope": "published_aggregate_only",
                    "condition_review_id": "",
                    "condition_pattern_id": "",
                    "condition_parameter": "",
                    "condition_label": "",
                    "condition_value": float("nan"),
                    "condition_unit": "",
                    "condition_qualitative_measurement": pub_qual,
                    "baseline_condition_status": "",
                }
            )
            continue

        rev_id = str(matched_review["review_id"])
        cond_param = str(matched_review.get("condition_parameter") or "")
        baseline_status = str(matched_review.get("baseline_condition_status") or "unresolved")
        pat = matched_pat_map.get(row_comment)
        if pat is None:
            out_rows.append(
                {
                    **rec,
                    "published_aggregate_qualitative_measurement": pub_qual,
                    "condition_call_status": "upstream_comment_changed_requires_rereview",
                    "condition_call_scope": "published_aggregate_only",
                    "condition_review_id": rev_id,
                    "condition_pattern_id": "",
                    "condition_parameter": cond_param,
                    "condition_label": "",
                    "condition_value": float("nan"),
                    "condition_unit": "",
                    "condition_qualitative_measurement": pub_qual,
                    "baseline_condition_status": baseline_status,
                }
            )
            continue

        pat_id = str(pat["pattern_id"])
        pat_status = str(pat["status"])
        calls = pat.get("condition_calls") or []
        if not calls:
            out_rows.append(
                {
                    **rec,
                    "published_aggregate_qualitative_measurement": pub_qual,
                    "condition_call_status": pat_status,
                    "condition_call_scope": "published_aggregate_only",
                    "condition_review_id": rev_id,
                    "condition_pattern_id": pat_id,
                    "condition_parameter": cond_param,
                    "condition_label": "",
                    "condition_value": float("nan"),
                    "condition_unit": "",
                    "condition_qualitative_measurement": pub_qual,
                    "baseline_condition_status": baseline_status,
                }
            )
            continue

        for call in calls:
            cval = call.get("condition_value")
            out_rows.append(
                {
                    **rec,
                    "published_aggregate_qualitative_measurement": pub_qual,
                    "condition_call_status": pat_status,
                    "condition_call_scope": "condition_specific",
                    "condition_review_id": rev_id,
                    "condition_pattern_id": pat_id,
                    "condition_parameter": cond_param,
                    "condition_label": str(call.get("condition_label") or ""),
                    "condition_value": float(cval) if cval is not None else float("nan"),
                    "condition_unit": str(call.get("condition_unit") or ""),
                    "condition_qualitative_measurement": str(
                        call.get("condition_qualitative_measurement") or ""
                    ),
                    "baseline_condition_status": baseline_status,
                }
            )

    out = pd.DataFrame(out_rows)
    for col in CONDITION_REVIEW_COLUMNS:
        if col == "condition_value":
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
        else:
            out[col] = out[col].astype("string")
    return out
