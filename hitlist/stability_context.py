"""Structured biophysical physical assay covariates and stability normalization audit (#946, #1192, #1252, #1615).

Extracts evidence-backed physical assay covariates (``assay_temperature_c``,
``assay_ph``, ``incubation_time_min``, ``salt_mm``, ``peptide_conc_um``) with
explicit provenance status columns distinguishing reported single-condition
measurements from protocol defaults, ambiguous multi-condition mentions, and
thermal endpoints, and distinguishes direct melting temperatures (``tm_dsf``,
``tm_cd``, ``tm_dsc``, ``tm_fluorescence``) from thermal-exchange ``td50``.
"""

from __future__ import annotations

import html
import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files

import pandas as pd

from .curation_yaml import load_curation_yaml

ASSAY_PROTOCOLS: tuple[str, ...] = (
    "spa_37c",
    "dsf_tm",
    "cd_tm",
    "dsc_tm",
    "thermal_ip_ms_tm",
    "bfa_cell_surface_decay",
    "fluorescent_peptide_exchange",
    "spr_kinetics",
    "bli_kinetics",
    "t2_rmas_stabilization",
    "radiolabeled_dissociation",
    "other_stability_protocol",
)

CATALYST_CONTEXTS: tuple[str, ...] = (
    "none",
    "hla_dm",
    "hla_dm_do",
    "tapbpr",
    "tapasin",
    "ambiguous",
    "unknown",
)

COVARIATE_EVIDENCE_STATUSES: tuple[str, ...] = (
    "reported",
    "reported_study_scope",
    "reported_intrinsic_with_comparator",
    "protocol_default",
    "ambiguous_multiple",
    "thermal_endpoint_not_condition",
    "unreported",
)

THERMAL_ENDPOINT_SUBTYPES: tuple[str, ...] = (
    "tm_dsf",
    "tm_cd",
    "tm_dsc",
    "tm_fluorescence",
    "tm_thermal_ip_ms",
    "td50",
)

STUDY_COVARIATES_REVISION = "stability_study_covariates_v1"
STUDY_COVARIATES_YAML_SOURCE = files("hitlist").joinpath("data/stability_study_covariates.yaml")

PHYSICAL_COVARIATE_COLUMNS: tuple[str, ...] = (
    "assay_temperature_c",
    "assay_temperature_status",
    "assay_ph",
    "assay_ph_status",
    "incubation_time_min",
    "incubation_time_status",
    "salt_mm",
    "salt_mm_status",
    "peptide_conc_um",
    "peptide_conc_status",
)

STABILITY_COVARIATE_COLUMNS: tuple[str, ...] = (
    "assay_protocol",
    "thermal_endpoint_subtype",
    "assay_temperature_c",
    "assay_temperature_status",
    "assay_ph",
    "assay_ph_status",
    "incubation_time_min",
    "incubation_time_status",
    "salt_mm",
    "salt_mm_status",
    "peptide_conc_um",
    "peptide_conc_status",
    "catalyst_context",
    "catalyst_context_status",
    "catalyst_conc_um",
    "catalyst_conc_status",
    "assay_floor_value",
    "assay_floor_status",
    "assay_ceiling_value",
)

_FLOAT_COVARIATE_COLUMNS: frozenset[str] = frozenset(
    {
        "assay_temperature_c",
        "assay_ph",
        "incubation_time_min",
        "salt_mm",
        "peptide_conc_um",
        "catalyst_conc_um",
        "assay_floor_value",
        "assay_ceiling_value",
    }
)

_THERMAL_RESPONSE_RE = re.compile(
    r"50%\s*dissociation\s*temperature|melting\s*temperature|\bthermal_stability\b",
    re.IGNORECASE,
)

# Temperature token patterns (after _normalize_condition_text converts º / &#186; / 4oC -> °C).
_TEMP_RANGE_RE = re.compile(
    r"(?<!\d)(\d+(?:\.\d+)?)\s*(?:°\s*C\s*)?(?:-|to|or|and)\s*(\d+(?:\.\d+)?)\s*(?:°\s*C|deg(?:rees?)?\s*C)",
    re.IGNORECASE,
)
_TEMP_TOKEN_RE = re.compile(
    r"(?<!\d)(\d+(?:\.\d+)?)\s*(?:°\s*C|deg(?:rees?)?\s*C|\bC\b(?![-\w]|\s*termin))",
    re.IGNORECASE,
)
_UNCERTAINTY_BEFORE_RE = re.compile(r"(?:±|\+/-|\+\s*/\s*-|plus\s+or\s+minus)\s*$", re.IGNORECASE)
_DELTA_BEFORE_RE = re.compile(
    r"(?:\b(?:by|delta|difference\s+of|shift\s+of|change\s+of|higher\s+by|lower\s+by|"
    r"increased?\s+(?:[^.;]{0,30}\s+)?by|decreased?\s+(?:[^.;]{0,30}\s+)?by|"
    r"reduced?\s+(?:[^.;]{0,35}\s+)?by|lowered?\s+(?:[^.;]{0,35}\s+)?by)|Δ\s*T\w*\s*[=:]?)\s*$",
    re.IGNORECASE,
)
_EXPLICIT_TEMP_CONDITION_RE = re.compile(
    r"(?<!transition\s)(?<!unfolding\s)(?<!melting\s)(?<!denaturation\s)(?<!midpoint\s)(?<!peak\s)"
    r"(?:\b(?:at|incubat\w*\s+at|performed\s+at|measured\s+at|analyzed\s+at|assessed\s+at|"
    r"determined\s+at|conducted\s+at|carried\s+out\s+at|folded\s+at|refolded\s+at|"
    r"temperature\s*(?:of|=|:))\s*$)",
    re.IGNORECASE,
)
_TRANSITION_AT_RE = re.compile(
    r"\b(?:transition|unfolding|melting|denaturation|midpoint|inflection|peak)\s+at\s*$",
    re.IGNORECASE,
)
_THERMAL_ENDPOINT_CONTEXT_RE = re.compile(
    r"\b(?:tm|td50|t_?m|melting|denaturation|transition\s+temperature|unfolding|"
    r"thermal\s+stability|thermostability|50%\s+dissociation\s+temperature)\b",
    re.IGNORECASE,
)

# pH patterns.
_PH_RANGE_OR_LIST_RE = re.compile(
    r"\bpH\s*[=:]?\s*(\d+(?:\.\d+)?)(?:\s*\([^)]*\))?\s*"
    r"(?:-|to|and|or|vs\.?|versus|/)\s*(?:pH\s*[=:]?\s*)?(\d+(?:\.\d+)?)\b",
    re.IGNORECASE,
)
_PH_TOKEN_RE = re.compile(r"\bpH\s*[=:]?\s*(\d+(?:\.\d+)?)\b", re.IGNORECASE)

# Catalyst ambiguity pattern (#1252).
_CATALYST_AMBIGUOUS_RE = re.compile(
    r"(?:\b(?:in\s+the\s+presence\s+or\s+absence|presence\s+or\s+absence|with\s+or\s+without|"
    r"either\s+with\s+or\s+without)\s+(?:of\s+)?(?:soluble\s+)?|\+/\-\s*)"
    r"(?:hla-?dm|h2-?dm|\bdm\b|hla-?do|h2-?do|tapbpr|tapasin)\b",
    re.IGNORECASE,
)

# Comparator-arm mention pattern (#1242): e.g., "The dissociation rate changed to 109 in the
# presence of HLA-DM" describes a comparator arm while the primary stored measurement is intrinsic.
_CATALYST_COMPARATOR_RE = re.compile(
    r"(?:\b(?:changed|reduced|decreased|increased|shifted|dropped|accelerated)\s+to\s+[^.;]{0,45}?"
    r"|\bcompared\s+(?:to|with)\s+[^.;]{0,45}?)"
    r"\bin\s+the\s+presence\s+of\s+(?:soluble\s+)?(?:\d+(?:\.\d+)?\s*(?:nM|uM|mM)\s+)?"
    r"(?:hla-?dm|h2-?dm|\bdm\b)(?:\s*\([^)]*\))?(?:,\s*[^.;]{0,120})?",
    re.IGNORECASE,
)

# Catalyst concentration pattern: e.g., "1.0 uM HLA-DM", "150 nM DM", "+1 uM HLA-DM".
_CATALYST_CONC_RE = re.compile(
    r"(?<!\d)(\d+(?:\.\d+)?)\s*(nM|uM|mM)\s+(?:soluble\s+)?(?:hla-?dm|h2-?dm|\bdm\b|tapbpr|tapasin)\b",
    re.IGNORECASE,
)

# Incubation duration patterns.
_INCUB_RANGE_RE = re.compile(
    r"\b(?:for|after(?:\s+a)?)\s+(\d+(?:\.\d+)?)\s*(?:-|to|or)\s*(\d+(?:\.\d+)?)\s*"
    r"(min(?:ute)?s?|hrs?|hours?|h|days?)\b",
    re.IGNORECASE,
)
_INCUB_CLAUSE_RE = re.compile(
    r"(?:\b(?:incubat(?:ed|ion|ing)|assessed|performed|equilibrat\w*|stabiliz\w*|"
    r"validated|measured|tested)\b[^.;]{0,70}?\b(?:for|after(?:\s+a)?)\s+"
    r"|\bafter\s+(?:a\s+)?)"
    r"(\d+(?:\.\d+)?)\s*(min(?:ute)?s?|hrs?|hours?|h|days?)\b",
    re.IGNORECASE,
)
_INCUB_PRE_MOD_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*[-]?\s*(min(?:ute)?s?|hrs?|hours?|h|days?)\s+incubation\b",
    re.IGNORECASE,
)
_DURATION_BOUND_OR_HALFLIFE_RE = re.compile(
    r"(?:\bt\s*1/2\b|\bhalf[\s-]life\b|\bup\s+to\s+$|\bat\s+least\s+$|[<>]=?\s*$)",
    re.IGNORECASE,
)

# Salt concentration patterns (ionic salts NaCl/KCl/salt only).
_SALT_RANGE_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(?:-|to|or)\s*(\d+(?:\.\d+)?)\s*(mM|M)\s*(?:NaCl|KCl|salt)\b",
    re.IGNORECASE,
)
_SALT_TOKEN_RE = re.compile(
    r"(?<!\d)(\d+(?:\.\d+)?)\s*(mM|M)\s*(?:NaCl|KCl|salt)\b",
    re.IGNORECASE,
)

# Fixed peptide concentration patterns (strictly excluding IC50/KD thresholds).
_PEP_CONC_RANGE_RE = re.compile(
    r"(?:\b(?:incubated|pulsed|loaded|cultured|treated|mixed|tested|added)\s+with\s+"
    r"|\bpeptide\s*\(\s*|\bconcentration\s+(?:of|range\s+of)\s+)"
    r"(\d+(?:\.\d+)?)\s*(?:-|to|or)\s*(\d+(?:\.\d+)?)\s*(nM|uM|mM)\b",
    re.IGNORECASE,
)
_PEP_CONC_INCUB_RE = re.compile(
    r"\b(?:incubated|pulsed|loaded|cultured|treated|mixed)\s+with\s+"
    r"(\d+(?:\.\d+)?)\s*(nM|uM|mM)\s+(?:of\s+)?(?:the\s+)?"
    r"(?:indicated\s+|synthetic\s+|test\s+|competitor\s+|labeled\s+|biotinylated\s+)?"
    r"(?:peptide|epitope)s?\b",
    re.IGNORECASE,
)
_PEP_CONC_PAREN_RE = re.compile(
    r"\b(?:peptide|epitope)\s*\(\s*(\d+(?:\.\d+)?)\s*(nM|uM|mM)\s*\)",
    re.IGNORECASE,
)
_PEP_CONC_EXPLICIT_RE = re.compile(
    r"\bat\s+(?:a\s+(?:fixed\s+|final\s+)?)?(?:peptide|epitope)\s+concentration\s+of\s+"
    r"(\d+(?:\.\d+)?)\s*(nM|uM|mM)\b",
    re.IGNORECASE,
)
_THRESHOLD_CONTEXT_RE = re.compile(
    r"\b(?:ic50|ec50|kd|threshold|cutoff|cut-off|upper\s+limit|non-?binder|active\s+versus\s+inactive)\b",
    re.IGNORECASE,
)


def _normalize_condition_text(text: str) -> str:
    if not text:
        return ""
    norm = html.unescape(text)
    norm = norm.replace("\u00ba", "°").replace("\u02da", "°")
    norm = norm.replace("\u00b5", "u").replace("\u03bc", "u")
    norm = norm.replace("\u2013", "-").replace("\u2014", "-")
    norm = re.sub(r"(?<!\d)(\d+(?:\.\d+)?)\s*oC\b", r"\1°C", norm)
    return norm


@dataclass(frozen=True)
class BiophysicalCovariates:
    """Extracted biophysical assay covariates and evidence statuses for a binding/stability row."""

    assay_protocol: str
    assay_temperature_c: float | None
    assay_ph: float | None
    catalyst_context: str
    assay_floor_value: float | None
    assay_ceiling_value: float | None
    assay_temperature_status: str = "unreported"
    assay_ph_status: str = "unreported"
    incubation_time_min: float | None = None
    incubation_time_status: str = "unreported"
    salt_mm: float | None = None
    salt_mm_status: str = "unreported"
    peptide_conc_um: float | None = None
    peptide_conc_status: str = "unreported"
    catalyst_context_status: str = "unreported"
    catalyst_conc_um: float | None = None
    catalyst_conc_status: str = "unreported"
    assay_floor_status: str = "unreported"
    thermal_endpoint_subtype: str = ""


def _extract_temperature_c(
    text: str,
    protocol: str,
    *,
    is_thermal_endpoint: bool = False,
    allow_protocol_default: bool = True,
) -> tuple[float | None, str]:
    norm = _normalize_condition_text(text)
    if norm:
        # Ranges / explicit alternatives like "4-37°C" or "26°C or 32°C" are ambiguous.
        for rmatch in _TEMP_RANGE_RE.finditer(norm):
            prefix = norm[max(0, rmatch.start() - 60) : rmatch.start()]
            if _UNCERTAINTY_BEFORE_RE.search(prefix) or _DELTA_BEFORE_RE.search(prefix):
                continue
            v1, v2 = float(rmatch.group(1)), float(rmatch.group(2))
            if 0.0 <= v1 <= 100.0 and 0.0 <= v2 <= 100.0 and not math.isclose(v1, v2):
                if is_thermal_endpoint and not _EXPLICIT_TEMP_CONDITION_RE.search(prefix):
                    continue
                return None, "ambiguous_multiple"

        condition_vals: list[float] = []
        saw_thermal_or_delta = False
        for match in _TEMP_TOKEN_RE.finditer(norm):
            val = float(match.group(1))
            if not (0.0 <= val <= 100.0):
                continue
            prefix = norm[max(0, match.start() - 80) : match.start()]
            if (
                _UNCERTAINTY_BEFORE_RE.search(prefix)
                or _DELTA_BEFORE_RE.search(prefix)
                or _TRANSITION_AT_RE.search(prefix)
            ):
                saw_thermal_or_delta = True
                continue
            explicit_cond = bool(_EXPLICIT_TEMP_CONDITION_RE.search(prefix))
            if is_thermal_endpoint:
                # On thermal Tm/Td50 rows, reject endpoint/comparison numbers and
                # only accept an explicitly scoped assay/incubation condition (<=55°C).
                if not explicit_cond or val > 55.0:
                    saw_thermal_or_delta = True
                    continue
            else:
                if _THERMAL_ENDPOINT_CONTEXT_RE.search(prefix) and not explicit_cond:
                    saw_thermal_or_delta = True
                    continue
                # Values > 55°C without an explicit condition preposition are melting points.
                if val > 55.0 and not explicit_cond:
                    saw_thermal_or_delta = True
                    continue
            condition_vals.append(val)

        distinct = sorted({round(v, 4) for v in condition_vals})
        if len(distinct) > 1:
            return None, "ambiguous_multiple"
        if len(distinct) == 1:
            return distinct[0], "reported"
        if saw_thermal_or_delta:
            return None, "thermal_endpoint_not_condition"

    if (
        allow_protocol_default
        and not is_thermal_endpoint
        and protocol in {"spa_37c", "bfa_cell_surface_decay"}
    ):
        return 37.0, "protocol_default"
    return None, "unreported"


def _extract_ph(text: str) -> tuple[float | None, str]:
    norm = _normalize_condition_text(text)
    if not norm:
        return None, "unreported"
    for rmatch in _PH_RANGE_OR_LIST_RE.finditer(norm):
        v1, v2 = float(rmatch.group(1)), float(rmatch.group(2))
        if 2.0 <= v1 <= 11.0 and 2.0 <= v2 <= 11.0 and not math.isclose(v1, v2):
            return None, "ambiguous_multiple"
    vals = [
        float(m.group(1)) for m in _PH_TOKEN_RE.finditer(norm) if 2.0 <= float(m.group(1)) <= 11.0
    ]
    distinct = sorted({round(v, 4) for v in vals})
    if len(distinct) > 1:
        return None, "ambiguous_multiple"
    if len(distinct) == 1:
        return distinct[0], "reported"
    return None, "unreported"


def _unit_to_minutes(value: float, unit: str) -> float | None:
    u = unit.casefold()
    if u.startswith("min"):
        mins = value
    elif u.startswith("h"):
        mins = value * 60.0
    elif u.startswith("day"):
        mins = value * 1440.0
    else:
        return None
    if not (0.0 < mins <= 14.0 * 1440.0):
        return None
    return mins


def _extract_incubation_time_min(text: str) -> tuple[float | None, str]:
    norm = _normalize_condition_text(text)
    if not norm:
        return None, "unreported"
    for rmatch in _INCUB_RANGE_RE.finditer(norm):
        v1, v2 = float(rmatch.group(1)), float(rmatch.group(2))
        if not math.isclose(v1, v2):
            return None, "ambiguous_multiple"
    vals: list[float] = []
    for pat in (_INCUB_CLAUSE_RE, _INCUB_PRE_MOD_RE):
        for match in pat.finditer(norm):
            prefix = norm[max(0, match.start() - 40) : match.start(1)]
            if _DURATION_BOUND_OR_HALFLIFE_RE.search(prefix):
                continue
            mins = _unit_to_minutes(float(match.group(1)), match.group(2))
            if mins is not None:
                vals.append(mins)
    distinct = sorted({round(v, 4) for v in vals})
    if len(distinct) > 1:
        return None, "ambiguous_multiple"
    if len(distinct) == 1:
        return distinct[0], "reported"
    return None, "unreported"


def _extract_salt_mm(text: str) -> tuple[float | None, str]:
    norm = _normalize_condition_text(text)
    if not norm:
        return None, "unreported"
    for rmatch in _SALT_RANGE_RE.finditer(norm):
        v1, v2 = float(rmatch.group(1)), float(rmatch.group(2))
        if not math.isclose(v1, v2):
            return None, "ambiguous_multiple"
    vals: list[float] = []
    for match in _SALT_TOKEN_RE.finditer(norm):
        val = float(match.group(1))
        unit = match.group(2)
        mm = val * 1000.0 if unit == "M" else val
        if 0.0 < mm <= 5000.0:
            vals.append(mm)
    distinct = sorted({round(v, 4) for v in vals})
    if len(distinct) > 1:
        return None, "ambiguous_multiple"
    if len(distinct) == 1:
        return distinct[0], "reported"
    return None, "unreported"


def _conc_to_um(value: float, unit: str) -> float | None:
    u = unit.casefold()
    if u == "um":
        um = value
    elif u == "nm":
        um = value * 1e-3
    elif u == "mm":
        um = value * 1e3
    else:
        return None
    if not (0.0 < um <= 1e6):
        return None
    return um


def _extract_peptide_conc_um(text: str) -> tuple[float | None, str]:
    norm = _normalize_condition_text(text)
    if not norm:
        return None, "unreported"
    for rmatch in _PEP_CONC_RANGE_RE.finditer(norm):
        prefix = norm[max(0, rmatch.start() - 50) : rmatch.end() + 40]
        if _THRESHOLD_CONTEXT_RE.search(prefix):
            continue
        v1, v2 = float(rmatch.group(1)), float(rmatch.group(2))
        if not math.isclose(v1, v2):
            return None, "ambiguous_multiple"
    vals: list[float] = []
    for pat in (_PEP_CONC_INCUB_RE, _PEP_CONC_PAREN_RE, _PEP_CONC_EXPLICIT_RE):
        for match in pat.finditer(norm):
            window = norm[max(0, match.start() - 50) : min(len(norm), match.end() + 40)]
            if _THRESHOLD_CONTEXT_RE.search(window):
                continue
            um = _conc_to_um(float(match.group(1)), match.group(2))
            if um is not None:
                vals.append(um)
    distinct = sorted({round(v, 6) for v in vals})
    if len(distinct) > 1:
        return None, "ambiguous_multiple"
    if len(distinct) == 1:
        return distinct[0], "reported"
    return None, "unreported"


def _extract_catalyst_context(
    text: str,
    *,
    mhc_class: str = "",
    allow_protocol_default: bool = True,
) -> tuple[str, str]:
    norm = _normalize_condition_text(text)
    lowered = norm.casefold()
    if _CATALYST_AMBIGUOUS_RE.search(lowered):
        return "ambiguous", "ambiguous_multiple"
    # Disambiguate comparator-arm mentions (#1242): e.g. "The dissociation rate changed to 109
    # in the presence of HLA-DM" means the primary stored value is intrinsic (-HLA-DM).
    comp_match = _CATALYST_COMPARATOR_RE.search(lowered)
    if comp_match is not None:
        stripped = (lowered[: comp_match.start()] + " " + lowered[comp_match.end() :]).strip()
        if not re.search(
            r"\b(?:hla-?dm|h2-?dm|\bdm\b|hla-?do|h2-?do|tapbpr|tapbpl|tapasin|tapbp)\b",
            stripped,
        ):
            return "none", "reported_intrinsic_with_comparator"
    has_dm = bool(re.search(r"\b(hla-?dm|h2-?dm|\bdm\b)\b", lowered))
    has_do = bool(re.search(r"\b(hla-?do|h2-?do|\bdo\b)\b", lowered))
    # Comments describing equivalence across both arms (e.g. Yin 2014 IC50:
    # "Equilibrium levels were similar in the absence or presence of HLA-DM")
    # must stay unknown rather than being mislabeled as +HLA-DM (#1783).
    if re.search(
        r"\b(?:absence\s+or\s+presence|presence\s+or\s+absence|with\s+or\s+without)\s+"
        r"(?:of\s+)?(?:hla-?dm|h2-?dm|\bdm\b)",
        lowered,
    ):
        return "unknown", "ambiguous_both_arms"
    without_dm = bool(
        re.search(
            r"(?:\b(?:without|no|minus)\s+|(?:^|[\s,(])-\s*)(?:hla-?dm|h2-?dm|\bdm\b)",
            lowered,
        )
    )
    if without_dm:
        return "none", "reported"
    if has_dm and has_do:
        return "hla_dm_do", "reported"
    if has_dm:
        return "hla_dm", "reported"
    if "tapbpr" in lowered or "tapbpl" in lowered:
        return "tapbpr", "reported"
    if "tapasin" in lowered or "tapbp" in lowered:
        return "tapasin", "reported"
    if (
        allow_protocol_default
        and mhc_class.strip().upper() == "I"
        and any(
            tok in lowered
            for tok in (
                "scintillation proximity",
                "spa",
                "dsf",
                "circular dichroism",
                "differential scanning",
                "thermal ip/dia-ms",
            )
        )
    ):
        return "none", "protocol_default"
    return "unknown", "unreported"


def _extract_catalyst_conc_um(text: str, *, catalyst_context: str) -> tuple[float | None, str]:
    if catalyst_context not in {"hla_dm", "hla_dm_do", "tapbpr", "tapasin"}:
        return None, "unreported"
    norm = _normalize_condition_text(text)
    if not norm:
        return None, "unreported"
    vals: list[float] = []
    for match in _CATALYST_CONC_RE.finditer(norm):
        um = _conc_to_um(float(match.group(1)), match.group(2))
        if um is not None:
            vals.append(um)
    distinct = sorted({round(v, 6) for v in vals})
    if len(distinct) > 1:
        return None, "ambiguous_multiple"
    if len(distinct) == 1:
        return distinct[0], "reported"
    return None, "unreported"


def _extract_thermal_endpoint_subtype(
    *,
    assay_method: str,
    response_measured: str,
    assay_comments: str,
) -> str:
    if not _THERMAL_RESPONSE_RE.search(response_measured or ""):
        return ""
    combined = " ".join(s for s in (assay_method, response_measured, assay_comments) if s)
    lowered = combined.casefold()
    if any(
        tok in lowered
        for tok in (
            "thermal ip/dia-ms",
            "thermal_ip_ms",
            "thermostability profiling",
        )
    ):
        return "tm_thermal_ip_ms"
    if "differential scanning calorimetry" in lowered or re.search(r"\bdsc\b", lowered):
        return "tm_dsc"
    if any(
        tok in lowered
        for tok in (
            "differential scanning fluorimetry",
            "nanodsf",
            "sypro orange",
            "sypro",
            "thermofluor",
            "thermal shift",
            "fluorescence intensity as the protein unfolds",
            "prometheus",
            "tycho",
        )
    ) or re.search(r"\bdsf\b", lowered):
        return "tm_dsf"
    if (
        "circular dichroism" in lowered
        or "spectropolarimetr" in lowered
        or re.search(r"\bcd\s+(?:spectro|melt|thermal|analysis)", lowered)
    ):
        return "tm_cd"
    if any(
        tok in lowered
        for tok in (
            "barycentric mean fluorescence",
            "intrinsic tryptophan fluorescence",
            "tryptophan fluorescence",
            "intrinsic fluorescence",
        )
    ) or re.search(r"\bbcm\b", lowered):
        return "tm_fluorescence"
    return "td50"


def _extract_protocol(
    *,
    assay_method: str,
    response_measured: str,
    assay_comments: str,
    source: str,
) -> str:
    combined = " ".join(s for s in (assay_method, response_measured, assay_comments, source) if s)
    lowered = combined.casefold()
    if any(
        tok in lowered
        for tok in ("thermal ip/dia-ms", "thermal_ip_ms", "thermostability profiling")
    ):
        return "thermal_ip_ms_tm"
    if (
        "scintillation proximity" in lowered
        or re.search(r"\bspa\b", lowered)
        or "netmhcstabpan" in lowered
    ):
        return "spa_37c"
    if "differential scanning calorimetry" in lowered or re.search(r"\bdsc\b", lowered):
        return "dsc_tm"
    if any(
        tok in lowered
        for tok in (
            "differential scanning fluorimetry",
            "nanodsf",
            "sypro orange",
            "sypro",
            "thermofluor",
            "thermal shift",
            "fluorescence intensity as the protein unfolds",
        )
    ) or re.search(r"\bdsf\b", lowered):
        return "dsf_tm"
    if (
        "circular dichroism" in lowered
        or "spectropolarimetr" in lowered
        or re.search(r"\bcd\b.*(melt|tm|thermal|spectro)", lowered)
    ):
        return "cd_tm"
    if "brefeldin" in lowered or re.search(r"\bbfa\b", lowered) or "cell surface decay" in lowered:
        return "bfa_cell_surface_decay"
    if (
        "surface plasmon resonance" in lowered
        or re.search(r"\bspr\b", lowered)
        or "biacore" in lowered
    ):
        return "spr_kinetics"
    if (
        "biolayer interferometry" in lowered
        or "bio-layer interferometry" in lowered
        or re.search(r"\bbli\b", lowered)
    ):
        return "bli_kinetics"
    if any(
        tok in lowered
        for tok in ("rma-s", "rmas", "t2 stabilization", "t2 binding", "cellular mhc")
    ):
        return "t2_rmas_stabilization"
    if "50% dissociation temperature" in lowered or "melting temperature" in lowered:
        return "other_stability_protocol"
    if "fluorescence" in lowered or "fluorescent" in lowered or "peptide exchange" in lowered:
        return "fluorescent_peptide_exchange"
    if "radioactivity" in lowered or "radiolabeled" in lowered or "125i" in lowered:
        return "radiolabeled_dissociation"
    return "other_stability_protocol"


def extract_biophysical_covariates(
    *,
    assay_method: str = "",
    response_measured: str = "",
    assay_comments: str = "",
    source: str = "",
    mhc_class: str = "",
    allow_protocol_defaults: bool = True,
) -> BiophysicalCovariates:
    """Extract structured biophysical covariates and evidence statuses for a binding/stability row."""
    protocol = _extract_protocol(
        assay_method=assay_method,
        response_measured=response_measured,
        assay_comments=assay_comments,
        source=source,
    )
    is_thermal = bool(_THERMAL_RESPONSE_RE.search(response_measured or ""))
    thermal_subtype = _extract_thermal_endpoint_subtype(
        assay_method=assay_method,
        response_measured=response_measured,
        assay_comments=assay_comments,
    )
    # Only scan condition text (assay_comments + assay_method) for numeric conditions,
    # keeping source/response_measured out of numeric condition parsing.
    condition_text = " ".join(s for s in (assay_method, assay_comments) if s)
    catalyst_text = " ".join(
        s for s in (assay_method, response_measured, assay_comments, source) if s
    )

    temp_c, temp_status = _extract_temperature_c(
        condition_text,
        protocol,
        is_thermal_endpoint=is_thermal,
        allow_protocol_default=allow_protocol_defaults,
    )
    ph, ph_status = _extract_ph(condition_text)
    incub_min, incub_status = _extract_incubation_time_min(condition_text)
    salt_mm, salt_status = _extract_salt_mm(condition_text)
    pep_conc_um, pep_conc_status = _extract_peptide_conc_um(condition_text)
    catalyst, catalyst_status = _extract_catalyst_context(
        catalyst_text,
        mhc_class=mhc_class,
        allow_protocol_default=allow_protocol_defaults,
    )
    catalyst_conc_um, catalyst_conc_status = _extract_catalyst_conc_um(
        condition_text, catalyst_context=catalyst
    )
    if allow_protocol_defaults and protocol == "spa_37c":
        floor_val: float | None = 0.0
        floor_status = "protocol_default"
    else:
        floor_val = None
        floor_status = "unreported"
    return BiophysicalCovariates(
        assay_protocol=protocol,
        assay_temperature_c=temp_c,
        assay_ph=ph,
        catalyst_context=catalyst,
        assay_floor_value=floor_val,
        assay_ceiling_value=None,
        assay_temperature_status=temp_status,
        assay_ph_status=ph_status,
        incubation_time_min=incub_min,
        incubation_time_status=incub_status,
        salt_mm=salt_mm,
        salt_mm_status=salt_status,
        peptide_conc_um=pep_conc_um,
        peptide_conc_status=pep_conc_status,
        catalyst_context_status=catalyst_status,
        catalyst_conc_um=catalyst_conc_um,
        catalyst_conc_status=catalyst_conc_status,
        assay_floor_status=floor_status,
        thermal_endpoint_subtype=thermal_subtype,
    )


def _load_and_validate_study_covariates(path=STUDY_COVARIATES_YAML_SOURCE) -> dict:
    doc = load_curation_yaml(path)
    if not isinstance(doc, dict):
        raise ValueError("Stability study covariates YAML must be a mapping")
    if doc.get("schema_version") != 1 or doc.get("revision") != STUDY_COVARIATES_REVISION:
        raise ValueError("Unsupported stability study covariates revision")
    studies = doc.get("studies")
    if not isinstance(studies, list) or not studies:
        raise ValueError("Stability study covariates YAML missing studies list")
    for entry in studies:
        if not isinstance(entry, dict) or not entry.get("study_key"):
            raise ValueError("Each stability study covariate entry requires study_key")
        if entry.get("pmid") is None and not entry.get("reference_iri"):
            raise ValueError(f"Study covariate {entry['study_key']!r} missing pmid/reference_iri")
        if not entry.get("source_locator") or not entry.get("source_excerpt"):
            raise ValueError(
                f"Study covariate {entry['study_key']!r} requires source_locator and source_excerpt"
            )
    return doc


@lru_cache(maxsize=1)
def _cached_stability_study_covariates() -> dict:
    return _load_and_validate_study_covariates(STUDY_COVARIATES_YAML_SOURCE)


def stability_study_covariates_registry(path=None) -> dict:
    """Load and validate primary-source study-level stability physical covariates (#1709)."""
    if path is None:
        return _cached_stability_study_covariates()
    return _load_and_validate_study_covariates(path)


def _endpoint_family_series(df: pd.DataFrame) -> pd.Series:
    if "binding_endpoint_family" in df.columns:
        fam = df["binding_endpoint_family"].astype("string").fillna("").str.casefold()
        if fam.ne("").any():
            return fam
    if "measurement_kind" in df.columns:
        mk = df["measurement_kind"].astype("string").fillna("").str.casefold()
        if mk.ne("").any():
            return mk
    resp = (
        df["response_measured"].astype("string").fillna("").str.casefold()
        if "response_measured" in df.columns
        else pd.Series("", index=df.index, dtype="string")
    )
    out = pd.Series("", index=df.index, dtype="string")
    out = out.mask(resp.eq("half life"), "half_life")
    out = out.mask(resp.eq("off rate"), "off_rate")
    out = out.mask(resp.eq("on rate"), "on_rate")
    out = out.mask(resp.str.contains(_THERMAL_RESPONSE_RE, na=False), "thermal_stability")
    return out


def _apply_stability_study_covariates(out: pd.DataFrame) -> None:
    """Backfill verified primary-source study covariates on unreported stability rows (#1709)."""
    doc = _cached_stability_study_covariates()
    pmid_num = (
        pd.to_numeric(out["pmid"], errors="coerce")
        if "pmid" in out.columns
        else pd.Series(math.nan, index=out.index, dtype="float64")
    )
    refs = (
        out["reference_iri"].astype("string").fillna("").str.strip()
        if "reference_iri" in out.columns
        else pd.Series("", index=out.index, dtype="string")
    )
    srcs = (
        out["source"].astype("string").fillna("").str.strip().str.casefold()
        if "source" in out.columns
        else pd.Series("", index=out.index, dtype="string")
    )
    families = _endpoint_family_series(out)

    for entry in doc["studies"]:
        mask = pd.Series(False, index=out.index, dtype=bool)
        if entry.get("pmid") is not None:
            mask = mask | pmid_num.eq(float(entry["pmid"]))
        ref_iri = str(entry.get("reference_iri") or "").strip()
        if ref_iri:
            mask = mask | refs.eq(ref_iri)
        if not mask.any():
            continue
        expected_src = str(entry.get("expected_source") or "").strip().casefold()
        if expected_src and "source" in out.columns:
            mask = mask & srcs.eq(expected_src)
        if not mask.any():
            continue
        endpoints = {str(ep).casefold() for ep in (entry.get("endpoints") or ())}
        if endpoints:
            mask = mask & families.isin(endpoints)
        if not mask.any():
            continue

        override_ambig = bool(entry.get("override_ambiguous_primary", False))
        eligible_statuses = (
            ["unreported", "ambiguous_multiple"] if override_ambig else ["unreported"]
        )
        for val_col, status_col in (
            ("assay_ph", "assay_ph_status"),
            ("assay_temperature_c", "assay_temperature_status"),
            ("salt_mm", "salt_mm_status"),
            ("incubation_time_min", "incubation_time_status"),
            ("catalyst_conc_um", "catalyst_conc_status"),
        ):
            if entry.get(val_col) is None or val_col not in out.columns:
                continue
            unrep = mask & out[status_col].astype("string").isin(eligible_statuses)
            if unrep.any():
                out.loc[unrep, val_col] = float(entry[val_col])
                out.loc[unrep, status_col] = "reported_study_scope"

        if entry.get("catalyst_context") and "catalyst_context" in out.columns:
            cat_eligible = (
                ["unreported", "ambiguous_multiple", "reported"]
                if override_ambig
                else ["unreported"]
            )
            unrep_cat = mask & out["catalyst_context_status"].astype("string").isin(cat_eligible)
            if unrep_cat.any():
                out.loc[unrep_cat, "catalyst_context"] = str(entry["catalyst_context"])
                out.loc[unrep_cat, "catalyst_context_status"] = "reported_study_scope"

        if entry.get("thermal_endpoint_subtype") and "thermal_endpoint_subtype" in out.columns:
            default_td = mask & out["thermal_endpoint_subtype"].astype("string").isin(["", "td50"])
            if default_td.any():
                out.loc[default_td, "thermal_endpoint_subtype"] = str(
                    entry["thermal_endpoint_subtype"]
                )
        if entry.get("assay_protocol") and "assay_protocol" in out.columns:
            default_proto = mask & out["assay_protocol"].astype("string").isin(
                ["", "other_stability_protocol", "fluorescent_peptide_exchange"]
            )
            if default_proto.any():
                out.loc[default_proto, "assay_protocol"] = str(entry["assay_protocol"])


def attach_physical_assay_covariates(
    frame: pd.DataFrame,
    *,
    is_stability: bool = False,
    raw_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Attach verified physical assay covariates onto a binding or stability DataFrame (#1615).

    When ``is_stability=False`` (binding affinity tables), attaches the 10
    :data:`PHYSICAL_COVARIATE_COLUMNS` with ``allow_protocol_defaults=False`` so
    affinity rows never inherit stability SPA/BFA defaults. When
    ``is_stability=True``, attaches all :data:`STABILITY_COVARIATE_COLUMNS`
    (including ``thermal_endpoint_subtype`` and explicit ``*_status`` columns).
    """
    out = frame.copy()
    target_cols = STABILITY_COVARIATE_COLUMNS if is_stability else PHYSICAL_COVARIATE_COLUMNS
    if out.empty:
        for col in target_cols:
            out[col] = pd.Series(dtype="float64" if col in _FLOAT_COVARIATE_COLUMNS else "string")
        return out

    raw_lookup: dict[str, tuple[str, str]] = {}
    if (
        raw_df is not None
        and "evidence_row_id" in raw_df.columns
        and "evidence_row_id" in out.columns
    ):
        wanted_ids = set(out["evidence_row_id"].astype("string").fillna("").tolist()) - {""}
        raw_ids_s = raw_df["evidence_row_id"].astype("string").fillna("")
        hit_mask = raw_ids_s.isin(wanted_ids)
        if hit_mask.any():
            raw_sub = raw_df.loc[hit_mask]
            c_col = (
                raw_sub["assay_comments"].astype("string").fillna("").tolist()
                if "assay_comments" in raw_sub.columns
                else [""] * len(raw_sub)
            )
            s_col = (
                raw_sub["source"].astype("string").fillna("").tolist()
                if "source" in raw_sub.columns
                else [""] * len(raw_sub)
            )
            for rid, cm, sc in zip(raw_ids_s.loc[hit_mask].tolist(), c_col, s_col, strict=False):
                if rid and rid not in raw_lookup:
                    raw_lookup[rid] = (cm, sc)

    def _col(name: str) -> list[str]:
        if name not in out.columns:
            return [""] * len(out)
        return out[name].astype("string").fillna("").tolist()

    methods = _col("assay_method")
    resps = _col("response_measured")
    comments = _col("assay_comments")
    sources = _col("source")
    classes = _col("mhc_class")
    row_ids = _col("evidence_row_id")

    keys: list[tuple[str, str, str, str, str]] = []
    for m, r, cm, sc, cl, rid in zip(
        methods, resps, comments, sources, classes, row_ids, strict=True
    ):
        if rid and (not cm or not sc) and rid in raw_lookup:
            rcm, rsc = raw_lookup[rid]
            cm = cm or rcm
            sc = sc or rsc
        keys.append((m, r, cm, sc, cl))

    cache_map: dict[tuple[str, str, str, str, str], BiophysicalCovariates] = {}
    for key in set(keys):
        cache_map[key] = extract_biophysical_covariates(
            assay_method=key[0],
            response_measured=key[1],
            assay_comments=key[2],
            source=key[3],
            mhc_class=key[4],
            allow_protocol_defaults=is_stability,
        )
    covs = [cache_map[k] for k in keys]

    for col in target_cols:
        if col in _FLOAT_COVARIATE_COLUMNS:
            out[col] = pd.Series(
                [getattr(c, col) if getattr(c, col) is not None else math.nan for c in covs],
                index=out.index,
                dtype="float64",
            )
        else:
            out[col] = pd.Series(
                [str(getattr(c, col)) for c in covs],
                index=out.index,
                dtype="string",
            )
    if is_stability:
        _apply_stability_study_covariates(out)
    return out


def qualify_stability_and_kinetics(df: pd.DataFrame) -> pd.DataFrame:
    """Qualify stability/kinetic rows with standardized units and biophysical covariates (#946, #1615).

    Calls :func:`hitlist.model_training.qualify_binding_measurements` for unit
    conversion (``half_life`` -> ``min``, ``thermal_stability`` -> ``celsius``,
    ``off_rate`` -> ``s^-1``, ``on_rate`` -> ``M^-1 s^-1``) and censoring
    classification, then attaches :data:`STABILITY_COVARIATE_COLUMNS`.
    """
    from .model_training import qualify_binding_measurements

    out = qualify_binding_measurements(df)
    return attach_physical_assay_covariates(out, is_stability=True)


def audit_stability_normalization(df: pd.DataFrame) -> dict:
    """Audit unit conversion, censoring, protocol, species, and covariate coverage (#946, #1615)."""
    qualified = (
        df
        if {"binding_endpoint_family", "assay_protocol", "catalyst_context"} <= set(df.columns)
        else qualify_stability_and_kinetics(df)
    )
    stab_mask = qualified["binding_endpoint_family"].isin(
        ["half_life", "thermal_stability", "off_rate", "on_rate"]
    )
    sub = qualified.loc[stab_mask]
    if sub.empty:
        return {
            "n_stability_kinetic_rows": 0,
            "n_zero_half_life_rows": 0,
            "n_rows_with_temperature": 0,
            "n_rows_with_reported_temperature": 0,
            "n_rows_with_ph": 0,
            "n_rows_with_incubation_time": 0,
            "n_rows_with_salt_mm": 0,
            "n_rows_with_peptide_conc_um": 0,
            "by_endpoint_family": {},
            "by_thermal_endpoint_subtype": {},
            "by_assay_protocol": {},
            "by_catalyst_context": {},
            "by_temperature_status": {},
            "by_ph_status": {},
            "by_unit_conversion_status": {},
            "by_censoring_status": {},
            "by_mhc_class": {},
            "by_mhc_species": {},
        }

    zero_hl = (
        sub["binding_endpoint_family"].eq("half_life")
        & sub["standardized_value"].notna()
        & sub["standardized_value"].le(0.0)
    )
    temp_status_s = (
        sub["assay_temperature_status"].astype("string").fillna("unreported")
        if "assay_temperature_status" in sub.columns
        else pd.Series("unreported", index=sub.index, dtype="string")
    )
    ph_status_s = (
        sub["assay_ph_status"].astype("string").fillna("unreported")
        if "assay_ph_status" in sub.columns
        else pd.Series("unreported", index=sub.index, dtype="string")
    )
    thermal_sub_s = (
        sub["thermal_endpoint_subtype"].astype("string").fillna("")
        if "thermal_endpoint_subtype" in sub.columns
        else pd.Series("", index=sub.index, dtype="string")
    )
    return {
        "n_stability_kinetic_rows": len(sub),
        "n_zero_half_life_rows": int(zero_hl.sum()),
        "n_rows_with_temperature": int(sub["assay_temperature_c"].notna().sum()),
        "n_rows_with_reported_temperature": int(temp_status_s.eq("reported").sum()),
        "n_rows_with_ph": int(sub["assay_ph"].notna().sum()),
        "n_rows_with_incubation_time": int(
            sub["incubation_time_min"].notna().sum() if "incubation_time_min" in sub.columns else 0
        ),
        "n_rows_with_salt_mm": int(sub["salt_mm"].notna().sum() if "salt_mm" in sub.columns else 0),
        "n_rows_with_peptide_conc_um": int(
            sub["peptide_conc_um"].notna().sum() if "peptide_conc_um" in sub.columns else 0
        ),
        "by_endpoint_family": dict(
            sorted(Counter(sub["binding_endpoint_family"].astype("string").tolist()).items())
        ),
        "by_thermal_endpoint_subtype": dict(
            sorted(Counter(s for s in thermal_sub_s.tolist() if s).items())
        ),
        "by_assay_protocol": dict(
            sorted(Counter(sub["assay_protocol"].astype("string").tolist()).items())
        ),
        "by_catalyst_context": dict(
            sorted(Counter(sub["catalyst_context"].astype("string").tolist()).items())
        ),
        "by_temperature_status": dict(sorted(Counter(temp_status_s.tolist()).items())),
        "by_ph_status": dict(sorted(Counter(ph_status_s.tolist()).items())),
        "by_unit_conversion_status": dict(
            sorted(Counter(sub["unit_conversion_status"].astype("string").tolist()).items())
        ),
        "by_censoring_status": dict(
            sorted(Counter(sub["censoring_status"].astype("string").tolist()).items())
        ),
        "by_mhc_class": dict(
            sorted(
                Counter(
                    sub["mhc_class"].astype("string").fillna("unknown").tolist()
                    if "mhc_class" in sub.columns
                    else ["unknown"] * len(sub)
                ).items()
            )
        ),
        "by_mhc_species": dict(
            sorted(
                Counter(
                    sub["mhc_species"].astype("string").fillna("unknown").tolist()
                    if "mhc_species" in sub.columns
                    else ["unknown"] * len(sub)
                ).items()
            )
        ),
    }
