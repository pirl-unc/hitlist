"""Exact observations, one-sided limits and versioned binding operator evidence (#1392, #1837, #1838)."""

from __future__ import annotations

import hashlib
import io
import math
import re
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .curation_yaml import load_curation_yaml

# The symbol carries inclusivity. Direction refers to the measured quantity, even
# for endpoints where a smaller number indicates stronger binding.
OPERATOR_STATUS = {
    "=": "exact",
    "<": "left_censored_lt",
    "<=": "left_censored_lte",
    ">": "right_censored_gt",
    ">=": "right_censored_gte",
    "": "unreported_operator_numeric",
}
_RELATION = {
    "=": "exact",
    "<": "upper_bound",
    "<=": "upper_bound",
    ">": "lower_bound",
    ">=": "lower_bound",
    "": "unreported",
}
_UNICODE_OP_REPLACEMENTS = {
    "≤": "<=",
    "≥": ">=",
    "==": "=",
}
_RESPONSE_TO_MEASUREMENT_KIND: dict[str, str] = {
    "half maximal inhibitory concentration (ic50)": "ic50",
    "dissociation constant kd (~ic50)": "kd_approx_ic50",
    "dissociation constant kd (~ec50)": "kd_approx_ec50",
    "dissociation constant kd": "kd",
    "half maximal effective concentration (ec50)": "ec50",
    "molar binding affinity (mixed ic50/ec50/kd)": "mixed_molar_affinity",
    "association constant ka": "ka",
    "half life": "half_life",
    "half-life": "half_life",
    "50% dissociation temperature": "thermal_stability",
    "melting temperature": "thermal_stability",
    "on rate": "on_rate",
    "association rate": "on_rate",
    "off rate": "off_rate",
    "dissociation rate": "off_rate",
    "sds dimer stability": "sds_dimer_stability",
    "sds-page dimer stability": "sds_dimer_stability",
    "sds stability": "sds_dimer_stability",
    "qualitative binding": "qualitative_binding",
    "mhc binding": "mhc_binding_unspecified",
}
_IEDB_ASSAY_ID_RE = re.compile(r"^https?://(?:www\.)?iedb\.org/assay/(\d+)/?$")
_IEDB_REF_ID_RE = re.compile(r"^https?://(?:www\.)?iedb\.org/reference/(\d+)/?$")
_VALID_INTERVAL_RELATIONS: frozenset[str] = frozenset(
    {"exact", "upper_bound", "lower_bound", "interval", "ordinal"}
)
_VALID_INTERVAL_QUALIFIERS: frozenset[str] = frozenset(
    {"=", "<", "<=", ">", ">=", "interval", "ordinal"}
)
OPERATOR_COLUMNS = (
    "measurement_relation",
    "provider_measurement_inequality",
    "provider_measurement_value",
    "provider_measurement_unit",
    "reviewed_measurement_inequality",
    "operator_review_status",
    "operator_review_revision",
    "operator_evidence",
)
_DATA = Path(__file__).with_name("data")


def _normalize_operator_symbol(raw: object) -> str:
    if raw is None:
        return ""
    try:
        if pd.isna(raw):
            return ""
    except (TypeError, ValueError):
        pass
    text = str(raw).strip()
    if not text:
        return ""
    return _UNICODE_OP_REPLACEMENTS.get(text, text)


def _normalize_mhc_class_token(raw: object) -> str:
    if raw is None:
        return ""
    text = str(raw).strip().upper()
    if text in {"I", "1", "CLASS I", "CLASS_I", "MHC-I", "MHC I"}:
        return "I"
    if text in {"II", "2", "CLASS II", "CLASS_II", "MHC-II", "MHC II"}:
        return "II"
    return text


def _extract_iedb_id(raw: object, pattern: re.Pattern[str]) -> str:
    if raw is None:
        return ""
    text = str(raw).strip()
    if not text:
        return ""
    m = pattern.match(text)
    return m.group(1) if m else ""


@cache
def load_binding_interval_curations() -> tuple[str, tuple[dict[str, Any], ...]]:
    """Load and validate primary-source-verified interval/band curations (#1837, #1838, #1352)."""
    doc = load_curation_yaml(_DATA / "binding_interval_curations.yaml")
    if doc.get("schema_version") != 1:
        raise ValueError("Unsupported binding_interval_curations.yaml schema_version")
    revision = str(doc.get("revision") or "").strip()
    if not revision:
        raise ValueError("binding_interval_curations.yaml missing revision")
    panels = doc.get("panels")
    if not isinstance(panels, list) or not panels:
        raise ValueError("binding_interval_curations.yaml missing panels")

    validated: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for panel in panels:
        pid = str(panel.get("panel_id") or "").strip()
        if not pid or pid in seen_ids:
            raise ValueError(f"Duplicate or missing panel_id: {pid!r}")
        seen_ids.add(pid)
        pmid = str(panel.get("pmid") or "").strip()
        ref_id = str(panel.get("reference_id") or "").strip()
        evidence = str(panel.get("evidence") or "").strip()
        source_unit = str(panel.get("source_unit") or "").strip()
        if not pmid or not ref_id or not evidence or not source_unit:
            raise ValueError(f"Panel {pid!r} missing pmid, reference_id, source_unit, or evidence")
        locations = tuple(str(x).strip() for x in (panel.get("locations") or []) if str(x).strip())
        assay_ids = frozenset(
            str(x).strip() for x in (panel.get("assay_ids") or []) if str(x).strip()
        )
        if not locations and not assay_ids:
            raise ValueError(f"Panel {pid!r} must specify locations or assay_ids")
        mhc_classes = frozenset(
            _normalize_mhc_class_token(x)
            for x in (panel.get("mhc_classes") or [])
            if str(x).strip()
        )
        rules_in = panel.get("rules")
        if not isinstance(rules_in, list) or not rules_in:
            raise ValueError(f"Panel {pid!r} missing rules")
        norm_rules: list[dict[str, Any]] = []
        for rule in rules_in:
            raw_op = _normalize_operator_symbol(rule.get("raw_operator", ""))
            if raw_op not in OPERATOR_STATUS:
                raise ValueError(f"Panel {pid!r} invalid raw_operator: {raw_op!r}")
            raw_val = float(rule["raw_value"])
            if not math.isfinite(raw_val):
                raise ValueError(f"Panel {pid!r} non-finite raw_value: {raw_val!r}")
            rel = str(rule.get("measurement_relation") or "").strip()
            qual = str(rule.get("qualifier") or "").strip()
            if rel not in _VALID_INTERVAL_RELATIONS:
                raise ValueError(f"Panel {pid!r} invalid measurement_relation: {rel!r}")
            if qual not in _VALID_INTERVAL_QUALIFIERS:
                raise ValueError(f"Panel {pid!r} invalid qualifier: {qual!r}")
            v_lo = None if rule.get("value_lower") is None else float(rule["value_lower"])
            v_hi = None if rule.get("value_upper") is None else float(rule["value_upper"])
            if v_lo is not None and not math.isfinite(v_lo):
                raise ValueError(f"Panel {pid!r} non-finite value_lower")
            if v_hi is not None and not math.isfinite(v_hi):
                raise ValueError(f"Panel {pid!r} non-finite value_upper")
            if v_lo is not None and v_hi is not None and v_lo > v_hi:
                raise ValueError(f"Panel {pid!r} inverted interval: {v_lo} > {v_hi}")
            if rel == "interval" and (v_lo is None or v_hi is None or qual != "interval"):
                raise ValueError(
                    f"Panel {pid!r} interval rule must set finite value_lower, value_upper, "
                    "and qualifier='interval'"
                )
            lo_inc = rule.get("lower_inclusive")
            hi_inc = rule.get("upper_inclusive")
            if lo_inc is not None and not isinstance(lo_inc, bool):
                raise ValueError(f"Panel {pid!r} lower_inclusive must be bool or null")
            if hi_inc is not None and not isinstance(hi_inc, bool):
                raise ValueError(f"Panel {pid!r} upper_inclusive must be bool or null")
            norm_rules.append(
                {
                    "raw_operator": raw_op,
                    "raw_value": raw_val,
                    "measurement_relation": rel,
                    "qualifier": qual,
                    "value_lower": v_lo,
                    "value_upper": v_hi,
                    "lower_inclusive": lo_inc,
                    "upper_inclusive": hi_inc,
                    "source_category": str(rule.get("source_category") or "").strip(),
                }
            )
        validated.append(
            {
                "panel_id": pid,
                "pmid": pmid,
                "reference_id": ref_id,
                "locations": frozenset(locations),
                "assay_ids": assay_ids,
                "mhc_classes": mhc_classes,
                "source_unit": source_unit,
                "endpoint_override": str(panel.get("endpoint_override") or "").strip(),
                "evidence": evidence,
                "rules": tuple(norm_rules),
            }
        )
    return revision, tuple(validated)


@cache
def _interval_panels_by_pmid() -> tuple[str, dict[str, tuple[dict[str, Any], ...]]]:
    revision, panels = load_binding_interval_curations()
    by_pmid: dict[str, list[dict[str, Any]]] = {}
    for panel in panels:
        by_pmid.setdefault(panel["pmid"], []).append(panel)
    return revision, {k: tuple(v) for k, v in by_pmid.items()}


def _match_interval_panel(
    *,
    pmid_str: str,
    ref_id: str,
    assay_id: str,
    location: str,
    mhc_class: str,
    unit: str,
    raw_op: str,
    quant_val: float,
    panels_by_pmid: dict[str, tuple[dict[str, Any], ...]],
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    candidates = panels_by_pmid.get(pmid_str)
    if not candidates:
        return None
    loc_clean = location.strip()
    unit_clean = unit.strip()
    cls_clean = _normalize_mhc_class_token(mhc_class)
    for panel in candidates:
        if ref_id and ref_id != panel["reference_id"]:
            continue
        if panel["mhc_classes"] and cls_clean not in panel["mhc_classes"]:
            continue
        if unit_clean != panel["source_unit"]:
            continue
        if panel["assay_ids"]:
            if assay_id not in panel["assay_ids"]:
                continue
        elif loc_clean not in panel["locations"]:
            continue
        for rule in panel["rules"]:
            if rule["raw_operator"] != raw_op:
                continue
            target = rule["raw_value"]
            if math.isclose(quant_val, target, rel_tol=1e-6, abs_tol=1e-9):
                return panel, rule
    return None


def resolve_release_binding_operators(df: pd.DataFrame) -> dict[str, list[Any]]:
    """Reconcile a ``binding.parquet`` batch against versioned operator & interval curations (#1837, #1838).

    Returns per-row lists aligned to ``df`` (in submitted units, before release unit conversion):
    - ``raw_qualifier``: normalized verbatim submitted operator (``""`` if blank)
    - ``resolved_qualifier``: effective operator (``"="``, ``"<"``, ``"<="``, ``">"``, ``">="``,
      ``"interval"``, ``"ordinal"``, or ``""`` on provider-only / conflict / unavailable)
    - ``measurement_relation``: controlled enum (``exact``, ``upper_bound``, ``lower_bound``,
      ``interval``, ``ordinal``, ``unreported``, ``conflict``, ``unavailable``)
    - ``value_lower_raw`` / ``value_upper_raw``: nullable numeric bounds in submitted units
    - ``lower_inclusive`` / ``upper_inclusive``: nullable booleans for endpoint inclusivity
    - ``provider_qualifier``: provider API operator kept distinct from reviewed sign
    - ``operator_review_status``: ``reviewed`` | ``provider_only`` | ``control`` | ``conflict`` |
      ``comparison_mismatch`` | ``unreviewed``
    - ``operator_review_revision`` / ``operator_evidence``
    - ``source_category``: author/source band or qualitative category label when available
    - ``endpoint_override``: optional reviewed endpoint override (e.g. unifying outcome-split panels)
    """
    n = len(df)
    if n == 0:
        return {
            "raw_qualifier": [],
            "resolved_qualifier": [],
            "measurement_relation": [],
            "value_lower_raw": [],
            "value_upper_raw": [],
            "lower_inclusive": [],
            "upper_inclusive": [],
            "provider_qualifier": [],
            "operator_review_status": [],
            "operator_review_revision": [],
            "operator_evidence": [],
            "source_category": [],
            "endpoint_override": [],
        }

    op_revision, op_reviews = _operator_reviews()
    iv_revision, panels_by_pmid = _interval_panels_by_pmid()

    def _str_list(col: str, default: str = "") -> list[str]:
        if col not in df.columns:
            return [default] * n
        return df[col].astype("string").fillna(default).tolist()

    srcs = [s.strip().lower() for s in _str_list("source", "iedb")]
    iris = _str_list("assay_iri")
    ref_iris = _str_list("reference_iri")
    pmids_raw = df["pmid"].tolist() if "pmid" in df.columns else [None] * n
    mclss = _str_list("mhc_class")
    locs = _str_list("assay_location_in_reference")
    resps = _str_list("response_measured")
    munits = _str_list("measurement_units")
    ineqs = _str_list("measurement_inequality")
    raw_quals = _str_list("raw_qualifier")
    quals_cat = _str_list("qualitative_measurement")
    qvals_col = (
        df["quantitative_value"].tolist() if "quantitative_value" in df.columns else [None] * n
    )
    stab_col = (
        df["raw_stability_hours"].tolist() if "raw_stability_hours" in df.columns else [None] * n
    )

    # Pre-extract review lookup dicts for O(1) inner-loop access over 1M+ rows.
    op_index_set = set(op_reviews.index)
    op_records = op_reviews.to_dict("index")

    out_raw_q: list[str] = [""] * n
    out_res_q: list[str] = [""] * n
    out_rel: list[str] = ["unavailable"] * n
    out_vlo: list[float | None] = [None] * n
    out_vhi: list[float | None] = [None] * n
    out_lo_inc: list[bool | None] = [None] * n
    out_hi_inc: list[bool | None] = [None] * n
    out_prov_q: list[str] = [""] * n
    out_status: list[str] = ["unreviewed"] * n
    out_rev: list[str] = [""] * n
    out_ev: list[str] = [""] * n
    out_cat: list[str] = [""] * n
    out_ep_ovr: list[str] = [""] * n

    for i in range(n):
        src = srcs[i] or "iedb"
        is_iedb = src in {"", "iedb"}
        raw_op = _normalize_operator_symbol(ineqs[i] if is_iedb else (ineqs[i] or raw_quals[i]))
        out_raw_q[i] = raw_op

        qv_obj = qvals_col[i]
        qv: float | None = None
        if qv_obj is not None:
            try:
                f = float(qv_obj)
                if math.isfinite(f):
                    qv = f
            except (TypeError, ValueError):
                qv = None
        stab_obj = stab_col[i]
        if qv is None and stab_obj is not None:
            try:
                f = float(stab_obj)
                if math.isfinite(f):
                    qv = f
            except (TypeError, ValueError):
                qv = None

        cat_default = quals_cat[i].strip()
        out_cat[i] = cat_default

        pmid_obj = pmids_raw[i]
        pmid_str = ""
        if pmid_obj is not None:
            try:
                if not pd.isna(pmid_obj):
                    pmid_str = str(pmid_obj).strip().removesuffix(".0")
            except (TypeError, ValueError):
                pmid_str = str(pmid_obj).strip().removesuffix(".0")

        assay_id = _extract_iedb_id(iris[i], _IEDB_ASSAY_ID_RE) if is_iedb else ""
        ref_id = _extract_iedb_id(ref_iris[i], _IEDB_REF_ID_RE) if is_iedb else ""
        unit_clean = munits[i].strip()
        mkind = _RESPONSE_TO_MEASUREMENT_KIND.get(resps[i].strip().casefold(), "other_binding")

        # 1. Reconcile against versioned IEDB operator comparison table (#1392, #1837).
        op_status = "unreviewed"
        op_reviewed_sign = ""
        op_provider_sign = ""
        op_ev_text = ""
        op_rev_text = ""
        if is_iedb and assay_id and assay_id in op_index_set and mkind != "not_binding":
            rec = op_records[assay_id]
            csv_val = float(rec["csv_value"])
            api_val = float(rec["api_value"])
            valid = (
                mkind == rec["measurement_kind"]
                and rec["csv_unit"] == rec["api_unit"]
                and math.isclose(csv_val, api_val, rel_tol=1e-9, abs_tol=1e-12)
                and unit_clean == rec["csv_unit"]
                and raw_op == rec["csv_operator"]
                and qv is not None
                and math.isclose(qv, csv_val, rel_tol=1e-9, abs_tol=1e-12)
                and (not ref_id or ref_id == rec["reference_id"])
                and (not pmid_str or pmid_str == rec["pmid"])
            )
            op_rev_text = op_revision
            if not valid:
                op_status = "comparison_mismatch"
                out_status[i] = "comparison_mismatch"
                out_rev[i] = op_revision
                out_rel[i] = "conflict"
                out_res_q[i] = ""
                continue
            op_status = str(rec["review_status"])
            op_provider_sign = str(rec["api_operator"])
            op_reviewed_sign = str(rec["reviewed_operator"])
            op_ev_text = str(rec["evidence"])
            out_prov_q[i] = op_provider_sign
            out_rev[i] = op_rev_text
            out_ev[i] = op_ev_text
            if op_status == "conflict":
                out_status[i] = "conflict"
                out_rel[i] = "conflict"
                out_res_q[i] = ""
                continue

        # 2. Check primary-source-verified interval/band panels (#1838, #1352).
        if is_iedb and qv is not None and pmid_str:
            iv_hit = _match_interval_panel(
                pmid_str=pmid_str,
                ref_id=ref_id,
                assay_id=assay_id,
                location=locs[i],
                mhc_class=mclss[i],
                unit=unit_clean,
                raw_op=raw_op,
                quant_val=qv,
                panels_by_pmid=panels_by_pmid,
            )
            if iv_hit is not None:
                panel, rule = iv_hit
                out_status[i] = "reviewed"
                out_rev[i] = iv_revision
                out_ev[i] = panel["evidence"]
                out_rel[i] = rule["measurement_relation"]
                out_res_q[i] = rule["qualifier"]
                out_vlo[i] = rule["value_lower"]
                out_vhi[i] = rule["value_upper"]
                out_lo_inc[i] = rule["lower_inclusive"]
                out_hi_inc[i] = rule["upper_inclusive"]
                if rule["source_category"]:
                    out_cat[i] = rule["source_category"]
                if panel["endpoint_override"]:
                    out_ep_ovr[i] = panel["endpoint_override"]
                continue

        # 3. Apply operator-review statuses not handled by interval panels.
        if op_status == "interval":
            # Marked interval in CSV without explicit numeric bounds yet: never score as point!
            out_status[i] = "reviewed"
            out_rel[i] = "ordinal"
            out_res_q[i] = "ordinal"
            continue

        if op_status == "provider_only":
            # Keep provider-only evidence strictly distinct: neither certify '=' nor auto-promote '<'.
            out_status[i] = "provider_only"
            out_rel[i] = "unreported"
            out_res_q[i] = ""
            continue

        if op_status == "reviewed":
            out_status[i] = "reviewed"
            eff_q = op_reviewed_sign
        elif op_status == "control":
            out_status[i] = "control"
            eff_q = raw_op
        else:
            out_status[i] = "unreviewed"
            eff_q = raw_op

        # 4. Derive relation and one-sided bounds from effective operator and numeric value.
        if qv is None:
            out_rel[i] = "unavailable"
            out_res_q[i] = "=" if cat_default else ""
            continue

        if eff_q == "=":
            out_rel[i] = "exact"
            out_res_q[i] = "="
        elif eff_q == "<":
            out_rel[i] = "upper_bound"
            out_res_q[i] = "<"
            out_vhi[i] = qv
            out_hi_inc[i] = False
        elif eff_q == "<=":
            out_rel[i] = "upper_bound"
            out_res_q[i] = "<="
            out_vhi[i] = qv
            out_hi_inc[i] = True
        elif eff_q == ">":
            out_rel[i] = "lower_bound"
            out_res_q[i] = ">"
            out_vlo[i] = qv
            out_lo_inc[i] = False
        elif eff_q == ">=":
            out_rel[i] = "lower_bound"
            out_res_q[i] = ">="
            out_vlo[i] = qv
            out_lo_inc[i] = True
        else:
            # Blank submitted operator on a numeric measurement neither certifies equality
            # nor justifies an inequality; preserve measurement_relation="unreported".
            out_rel[i] = "unreported"
            out_res_q[i] = "="

    return {
        "raw_qualifier": out_raw_q,
        "resolved_qualifier": out_res_q,
        "measurement_relation": out_rel,
        "value_lower_raw": out_vlo,
        "value_upper_raw": out_vhi,
        "lower_inclusive": out_lo_inc,
        "upper_inclusive": out_hi_inc,
        "provider_qualifier": out_prov_q,
        "operator_review_status": out_status,
        "operator_review_revision": out_rev,
        "operator_evidence": out_ev,
        "source_category": out_cat,
        "endpoint_override": out_ep_ovr,
    }


@cache
def _operator_reviews() -> tuple[str, pd.DataFrame]:
    manifest = load_curation_yaml(_DATA / "binding_operator_reviews.yaml")
    raw = (_DATA / "supplementary/iedb_measurement_operators.csv").read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest["comparison_sha256"]:
        raise ValueError("Binding operator comparison checksum mismatch")
    rows = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False)
    rows = rows.set_index("assay_id")
    reviewed = rows["review_status"].eq("reviewed")
    if not (
        rows.index.is_unique
        and rows["reviewed_operator"].isin(OPERATOR_STATUS).all()
        and reviewed.equals(rows["reviewed_operator"].ne(""))
        and rows.loc[reviewed, "evidence"].ne("").all()
        and rows.loc[reviewed, "pmid"].isin(manifest["papers"]).all()
        and rows["api_operator"].isin(OPERATOR_STATUS).all()
        and rows["review_status"]
        .isin(["control", "reviewed", "provider_only", "interval", "conflict"])
        .all()
    ):
        raise ValueError("Inconsistent binding operator evidence")
    return manifest["revision"], rows


def resolve_binding_operators(result: pd.DataFrame) -> None:
    """Annotate a newly qualified frame in place without modifying submitted fields."""
    for col in OPERATOR_COLUMNS:
        if col == "provider_measurement_value":
            result[col] = np.nan
        else:
            result[col] = pd.Series("", index=result.index, dtype="string")

    if "assay_iri" in result and not result.empty:
        revision, reviews = _operator_reviews()
        ids = (
            result["assay_iri"]
            .astype("string")
            .str.extract(r"^https?://(?:www\.)?iedb\.org/assay/(\d+)/?$", expand=False)
        )
        matches = ids.isin(reviews.index) & result["binding_endpoint_family"].ne("not_binding")
        if "source" in result:
            matches &= result["source"].astype("string").fillna("").str.lower().isin(["", "iedb"])
        positions = np.flatnonzero(matches)
        if positions.size:
            # Positional indexing also handles multiple observations sharing a frame index.
            subset = result.iloc[positions].reset_index(drop=True)
            evidence = reviews.loc[ids.iloc[positions].tolist()].reset_index(drop=True)
            _apply_comparison(subset, evidence, revision)
            for col in (*OPERATOR_COLUMNS, "normalized_inequality", "censoring_status"):
                result.loc[matches, col] = subset[col].to_numpy()

    relation = result["normalized_inequality"].map(_RELATION).astype("string")
    missing = result["normalized_inequality"].eq("") & result["censoring_status"].ne(
        "unreported_operator_numeric"
    )
    relation.loc[missing] = "unavailable"
    status = result["operator_review_status"]
    relation.loc[status.isin(["conflict", "comparison_mismatch"])] = "conflict"
    relation.loc[status.eq("interval")] = "interval"
    result["measurement_relation"] = relation


def _apply_comparison(rows: pd.DataFrame, evidence: pd.DataFrame, revision: str) -> None:
    """Only select a reviewed sign for the same raw measurement in the pinned snapshot."""
    valid = rows["binding_endpoint_family"].eq(evidence["measurement_kind"])
    valid &= evidence["csv_unit"].eq(evidence["api_unit"])
    valid &= evidence["csv_value"].astype(float).eq(evidence["api_value"].astype(float))
    for field, expected in (
        ("measurement_units", "csv_unit"),
        ("measurement_inequality", "csv_operator"),
    ):
        raw = rows.get(field, pd.Series("", index=rows.index, dtype="string"))
        valid &= raw.astype("string").fillna("").str.strip().eq(evidence[expected])
    numbers = pd.to_numeric(
        rows.get("quantitative_value", pd.Series(np.nan, index=rows.index)), errors="coerce"
    )
    valid &= numbers.eq(evidence["csv_value"].astype(float)).fillna(False)
    if "reference_iri" in rows:
        ref = rows["reference_iri"].astype("string").fillna("")
        ref_ids = ref.str.extract(r"^https?://(?:www\.)?iedb\.org/reference/(\d+)/?$", expand=False)
        valid &= ref.eq("") | ref_ids.eq(evidence["reference_id"]).fillna(False)
    if "pmid" in rows:
        pmid = rows["pmid"].astype("string").fillna("").str.removesuffix(".0")
        valid &= pmid.eq("") | pmid.eq(evidence["pmid"])

    rows["operator_review_revision"] = revision
    rows["operator_review_status"] = evidence["review_status"].where(valid, "comparison_mismatch")
    rows["provider_measurement_inequality"] = evidence["api_operator"].where(valid, "")
    rows["provider_measurement_value"] = evidence["api_value"].astype(float).where(valid)
    rows["provider_measurement_unit"] = evidence["api_unit"].where(valid, "")
    rows["operator_evidence"] = evidence["evidence"].where(valid, "")
    reviewed = evidence["reviewed_operator"].where(valid, "")
    rows["reviewed_measurement_inequality"] = reviewed
    use = reviewed.ne("")
    rows.loc[use, "normalized_inequality"] = reviewed[use]
    rows.loc[use, "censoring_status"] = reviewed[use].map(OPERATOR_STATUS)
    # A changed deposit or conflicting sign needs a fresh review, even if the
    # new raw operator is "=". Never silently impute a point from these rows.
    unresolved = rows["operator_review_status"].isin(
        ["conflict", "interval", "comparison_mismatch"]
    )
    rows.loc[unresolved, "normalized_inequality"] = ""
    rows.loc[unresolved, "censoring_status"] = "unresolved_operator"
