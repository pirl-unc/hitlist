"""Assay modality is positive evidence, not the complement of binding (#644)."""

import importlib
import re
from functools import lru_cache
from typing import Any

import pandas as pd

ASSAY_COLUMNS = (
    "qualitative_measurement",
    "assay_comments",
    "assay_method",
    "response_measured",
    "source",
)
ANNOTATION_COLUMNS = (
    "assay_modality",
    "assay_modality_source",
    "is_binding_assay",
    "is_ms_observation",
    "ms_outcome_status",
)
ASSAY_TYPE_COLUMNS = ("assay_type_iri", "assay_ontology_code")
MS_POLICY_VERSION = 3
_POSITIVE_OUTCOME = r"^positive(?:-high|-intermediate|-low)?$"
_MS_METHOD = r"mass[ -]+spectrometry"
_LIGAND_RESPONSE = r"^(?:ligand presentation|mhc ligand elution|elution)?$"
_STRUCTURE = r"3d structure|crystallograph|electron microscopy|nuclear magnetic resonance"
_BINDING_RESPONSE = (
    r"binding|inhibitory concentration|effective concentration|dissociation constant|"
    r"association constant|half[ -]?life|dissociation temperature|melting temperature|"
    r"^(?:on|off|association|dissociation) rate$"
)
_BINDING_METHOD = r"binding assay|mhc/(?:direct|competitive)|refolding|microarray|phage display"
_NON_MS_LIGAND_METHOD = r"edman|coelution|t cell recognition"
_OBI_IRI = re.compile(r"https?://purl\.obolibrary\.org/obo/OBI_([0-9]+)")


def can_filter_assay_iris(schema) -> bool:
    """All-missing assay IDs can have Arrow null type in archived subsets."""
    import pyarrow as pa

    if "assay_iri" not in schema.names:
        return False
    dtype = schema.field("assay_iri").type
    if pa.types.is_dictionary(dtype):
        dtype = dtype.value_type
    return pa.types.is_string(dtype) or pa.types.is_large_string(dtype)


@lru_cache(maxsize=256)
def assay_type_fields(raw: str) -> tuple[str | None, str | None]:
    """Keep the reported IRI and abbreviate only explicit OBI identifiers.

    Unknown IRIs remain distinct descriptor keys. No method or response
    implies an identifier, even when a pair has only one known mapping.
    """
    iri = raw.strip()
    if not iri:
        return None, None
    match = _OBI_IRI.fullmatch(iri)
    return iri, f"OBI:{match[1]}" if match else iri


def review_supporting_ms_mentions(frame: pd.DataFrame) -> pd.DataFrame:
    """Flag source comment evidence for review on non-MS ligand records.

    A mention can concern a standard, a fraction or a different panel.
    Return the original evidence with separate flags, without reclassification.
    """
    method = frame["assay_method"].astype("string").fillna("").str.strip().str.lower()
    review = frame.loc[
        method.str.contains(_NON_MS_LIGAND_METHOD) & ~method.str.contains(_MS_METHOD)
    ].copy()
    for key in ("assay_comments", "antigen_processing_comments"):
        comments = review.get(key, pd.Series(index=review.index, dtype="string"))
        review[f"ms_mentioned_in_{key}"] = comments.astype("string").str.contains(
            r"mass[ -]+spectrom|\bms\b|\bmaldi\b", case=False, na=False
        )
    return review


def _text(value):
    if isinstance(value, str):
        return value.strip().lower()
    return "" if pd.isna(value) else str(value).strip().lower()


def _matches(value, pattern, *, negate=False):
    """The same predicates operate on scanner strings and Arrow expressions."""
    if isinstance(value, str):
        result = re.search(pattern, value) is not None
        return not result if negate else result
    pc: Any = importlib.import_module("pyarrow.compute")

    result = pc.match_substring_regex(value, pattern)
    return ~result if negate else result


def _structured_rules(method, response, source):
    ms = _matches(method, _MS_METHOD)
    compatible = _matches(response, _LIGAND_RESPONSE)
    return (
        (ms & _matches(response, _LIGAND_RESPONSE, negate=True), "unknown", "conflicting_fields"),
        (
            _matches(method, _STRUCTURE) | _matches(response, _STRUCTURE),
            "structural",
            "structured_method_or_response",
        ),
        (ms & compatible, "ms", "assay_method"),
        (
            _matches(method, _NON_MS_LIGAND_METHOD) & compatible,
            "non_ms_ligand",
            "assay_method",
        ),
        (
            _matches(response, _BINDING_RESPONSE) | _matches(method, _BINDING_METHOD),
            "binding",
            "structured_method_or_response",
        ),
        (
            _matches(method, r"^$") & compatible & _matches(source, r"^supplement$"),
            "ms",
            "curated_ms_supplement",
        ),
    )


@lru_cache(maxsize=16384)
def _classify(outcome, comments, method, response, source):
    for matched, modality, basis in _structured_rules(method, response, source):
        if matched:
            return modality, basis
    # Older deposits can identify a binding format only in comments/tier.
    # This fallback never supplies positive evidence of MS presentation.
    from .curation import _legacy_is_binding_assay

    if _legacy_is_binding_assay(outcome.title(), comments):
        return "binding", "legacy_binding_heuristic"
    return ("other", "unrecognized_fields") if method or response else ("unknown", "missing_fields")


def assay_annotations(
    qualitative_measurement="", assay_comments="", assay_method="", response_measured="", source=""
):
    """Preserve modality independently of result tier, polarity and HLA evidence."""
    outcome, comments, method, response, source = map(
        _text, (qualitative_measurement, assay_comments, assay_method, response_measured, source)
    )
    modality, basis = _classify(outcome, comments, method, response, source)
    status = "unestablished"
    if outcome.startswith("negative"):
        status = "negative"
    elif _matches(outcome, _POSITIVE_OUTCOME):
        status = "positive_result"
    elif not outcome and basis == "curated_ms_supplement":
        status = "curated_ligand_table"
    return {
        "assay_modality": modality,
        "assay_modality_source": basis,
        "is_binding_assay": modality == "binding",
        "is_ms_observation": modality == "ms"
        and status in ("positive_result", "curated_ligand_table"),
        "ms_outcome_status": status,
    }


def annotate_assays(frame):
    """Refresh assay annotations in place; keep every original evidence field."""
    values = [
        frame.get(column, pd.Series("", index=frame.index)).astype("string").fillna("")
        for column in ASSAY_COLUMNS
    ]
    # Cache the small modality vocabulary, never an unbounded corpus of comments.
    modalities, bases, binding, ms, outcomes = [], [], [], [], []
    for row in zip(*values):
        record = assay_annotations(*row)
        modalities.append(record["assay_modality"])
        bases.append(record["assay_modality_source"])
        binding.append(record["is_binding_assay"])
        ms.append(record["is_ms_observation"])
        outcomes.append(record["ms_outcome_status"])
    frame["assay_modality"] = pd.Categorical(modalities)
    frame["assay_modality_source"] = pd.Categorical(bases)
    frame["is_binding_assay"] = pd.Series(binding, index=frame.index, dtype=bool)
    frame["is_ms_observation"] = pd.Series(ms, index=frame.index, dtype=bool)
    frame["ms_outcome_status"] = pd.Series(outcomes, index=frame.index, dtype=str)
    return frame


def positive_ms_mask(frame):
    """Recompute admission from source evidence, including on legacy exports."""
    inputs = frame.reindex(columns=ASSAY_COLUMNS)
    return annotate_assays(inputs)["is_ms_observation"]


def ms_exclusion_reasons(frame):
    """Explain admission failures using freshly computed annotations."""
    reasons = pd.Series("not_positive_ms", index=frame.index)
    reasons.loc[frame.is_ms_observation] = ""
    for status in ("negative", "unestablished"):
        reasons.loc[frame.assay_modality.eq("ms") & frame.ms_outcome_status.eq(status)] = (
            f"{status}_ms_outcome"
        )
    return reasons


def assay_expression(columns, kind):
    """Filter before pandas materialization, even on legacy projected reads."""
    import pyarrow as pa
    import pyarrow.dataset as ds

    pc: Any = importlib.import_module("pyarrow.compute")

    def field(name):
        value = ds.field(name).cast(pa.string()) if name in columns else ds.scalar("")
        return pc.utf8_lower(pc.utf8_trim_whitespace(pc.coalesce(value, ds.scalar(""))))

    rules = _structured_rules(field("assay_method"), field("response_measured"), field("source"))
    accepted = (
        field("is_binding_assay").isin(["true", "1"])
        if kind == "binding" and "is_binding_assay" in columns
        else ds.scalar(False)
    )
    outcome = field("qualitative_measurement")
    for condition, modality, basis in reversed(rules):
        qualifies = ds.scalar(modality == kind)
        if kind == "ms":
            qualifies = qualifies & (
                _matches(outcome, _POSITIVE_OUTCOME)
                | (_matches(outcome, r"^$") & ds.scalar(basis == "curated_ms_supplement"))
            )
        accepted = pc.if_else(condition, qualifies, accepted)
    return accepted


def positive_ms_expression(columns):
    return assay_expression(columns, "ms")


def positive_ms_dataset_expression(parquet_schema, *, excluded_pmids=None):
    """Combined Arrow predicate for positive MS admission and optional excluded PMIDs."""
    import pyarrow as pa
    import pyarrow.dataset as ds

    columns = set(parquet_schema.names)
    predicate = positive_ms_expression(columns)
    if excluded_pmids and "pmid" in columns:
        pmid_type = parquet_schema.field("pmid").type
        if pa.types.is_dictionary(pmid_type):
            pmid_type = pmid_type.value_type
        if pa.types.is_integer(pmid_type):
            excluded_vals = sorted(excluded_pmids)
        elif pa.types.is_floating(pmid_type):
            excluded_vals = [float(p) for p in sorted(excluded_pmids)]
        elif pa.types.is_string(pmid_type) or pa.types.is_large_string(pmid_type):
            excluded_vals = [str(p) for p in sorted(excluded_pmids)]
        else:
            excluded_vals = []
        if excluded_vals:
            pmid_field = ds.field("pmid")
            predicate = predicate & (pmid_field.is_null() | ~pmid_field.isin(excluded_vals))
    return predicate
