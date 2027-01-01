# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Single-source-of-truth mass spectrometry (MS) protocol ontology for Hitlist (#1881).

Centralizes every MS covariate vocabulary, acquisition-scheme-to-paradigm mapping,
pure string classifier, declarative normalizer, sample-level scoping rule, and
release-time Arrow validator into one zero-dependency leaf module shared across:

- ``hitlist.curation`` (YAML curation validation & legacy classifiers),
- ``hitlist.quantitative_ms`` (quantitative MS registry validation),
- ``hitlist.training_export`` (legacy flat training exports),
- ``hitlist.release.schema`` (frozen ``MS_*_VALUES`` enums & ``verify_release_dir``),
- ``hitlist.release.collate`` (release sample construction & paired protocol contrasts).

Design principle
----------------
Every physical and computational axis of MS peptide detection is orthogonal:

1. **Acquisition**: ``ms_acquisition_scheme`` (exact scheme, e.g. ``dia_pasef``,
   ``narrow_window_dia``) and deterministic coarse ``ms_acquisition_paradigm``
   (``dda | dia | targeted | mixed | unknown``).
2. **Hardware**: ``ms_analyzer_family``, ``ms_ion_mobility``, ``ms_fragmentation_mode``.
3. **Sample chemistry & prep**: ``ms_alkylation_state``, ``ms_reduction_reagent``,
   ``ms_alkylation_timing``, ``ms_labeling_chemistry``, ``ms_prep_protocol``.
4. **Search & identification**: ``ms_search_mode``, ``ms_rescoring_method``,
   ``ms_id_evidence``, ``ms_library_provenance``, ``ms_binding_post_filter``.
5. **Quantification & DIA selectivity**: ``ms_quant_ion_source`` (MS1 precursor vs.
   MS2 fragment quantification), ``ms_dia_window_tier``, and optional numeric
   ``ms_dia_window_width_th`` (nominal fixed isolation width in Th).
"""

from __future__ import annotations

import math
import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import pyarrow as pa
import pyarrow.compute as _pa_compute

pc: Any = _pa_compute

# ── Frozen Release MS Protocol Vocabularies (#1881) ──────────────────────────

#: MS fact-table scope on ``samples.parquet`` (empty ``""`` on non-MS-table samples).
MS_SCOPE_VALUES: frozenset[str] = frozenset(
    {"mhc_elution", "bulk_shotgun", "synthetic_library", ""}
)

#: Strictly proteomics mass-spectrometry FDR tiers (empty ``""`` on non-MS samples, #1786).
MS_FDR_TIER_VALUES: frozenset[str] = frozenset(
    {"strict_le_1pct", "moderate_le_5pct", "loose_gt_5pct", "unknown", ""}
)

#: Strictly proteomics mass-spectrometry FDR levels (empty ``""`` on non-MS samples, #1786).
MS_FDR_LEVEL_VALUES: frozenset[str] = frozenset(
    {"psm", "peptide", "protein", "mixed", "unknown", ""}
)

#: Post-elution disulfide reduction reagent chemistry (empty ``""`` on non-MS samples, #1792).
MS_REDUCTION_REAGENT_VALUES: frozenset[str] = frozenset({"tcep", "dtt", "none", "unknown", ""})

#: Cysteine alkylation timing relative to MHC peptide elution (empty ``""`` on non-MS, #1792).
MS_ALKYLATION_TIMING_VALUES: frozenset[str] = frozenset(
    {"post_elution", "lysis_only", "none", "unknown", ""}
)

#: Deterministic coarse MS acquisition paradigm (#1881).
MS_ACQUISITION_PARADIGM_VALUES: frozenset[str] = frozenset(
    {"dda", "dia", "targeted", "mixed", "unknown"}
)

#: Canonical ``ms_acquisition_scheme`` -> ``ms_acquisition_paradigm`` mapping (#1881).
#:
#: Adding a new scheme here automatically updates :data:`MS_ACQUISITION_SCHEME_VALUES`,
#: :data:`DIA_ACQUISITION_SCHEMES`, :data:`DDA_ACQUISITION_SCHEMES`,
#: :data:`TARGETED_ACQUISITION_SCHEMES`, :func:`acquisition_scheme_to_paradigm`,
#: release validation, and paired DIA-vs-DDA contrast discovery.
MS_ACQUISITION_SCHEME_TO_PARADIGM: Mapping[str, str] = MappingProxyType(
    {
        # Data-dependent acquisition (DDA)
        "dda": "dda",
        "dda_pasef": "dda",
        "boxcar": "dda",
        # Data-independent acquisition (DIA)
        "dia": "dia",
        "dia_pasef": "dia",
        "narrow_window_dia": "dia",
        "synchro_pasef": "dia",
        "slice_pasef": "dia",
        "gpf_dia": "dia",
        "plexdia": "dia",
        # Targeted acquisition
        "prm": "targeted",
        "mrm": "targeted",
        "surequant": "targeted",
        "tomahaq": "targeted",
        # Heterogeneous or unreported
        "mixed": "mixed",
        "unknown": "unknown",
    }
)

#: Allowed ``samples.ms_acquisition_scheme`` values on MS rows (#1881).
MS_ACQUISITION_SCHEME_VALUES: frozenset[str] = frozenset(MS_ACQUISITION_SCHEME_TO_PARADIGM)

#: Derived acquisition-scheme partitions by paradigm (single source of truth).
DIA_ACQUISITION_SCHEMES: frozenset[str] = frozenset(
    k for k, v in MS_ACQUISITION_SCHEME_TO_PARADIGM.items() if v == "dia"
)
DDA_ACQUISITION_SCHEMES: frozenset[str] = frozenset(
    k for k, v in MS_ACQUISITION_SCHEME_TO_PARADIGM.items() if v == "dda"
)
TARGETED_ACQUISITION_SCHEMES: frozenset[str] = frozenset(
    k for k, v in MS_ACQUISITION_SCHEME_TO_PARADIGM.items() if v == "targeted"
)

#: Allowed ``samples.ms_analyzer_family`` values on MS rows (#1881).
MS_ANALYZER_FAMILY_VALUES: frozenset[str] = frozenset(
    {
        "orbitrap",
        "orbitrap_astral",
        "timstof",
        "zenotof",
        "tof",
        "fticr",
        "ion_trap",
        "qqq",
        "maldi",
        "mixed",
        "other",
        "unknown",
    }
)

#: Allowed ``samples.ms_ion_mobility`` values on MS rows (#1881).
MS_ION_MOBILITY_VALUES: frozenset[str] = frozenset(
    {"none", "tims", "faims", "twims", "dtims", "unknown"}
)

#: Allowed ``samples.ms_fragmentation_mode`` values on MS rows (#1881).
MS_FRAGMENTATION_MODE_VALUES: frozenset[str] = frozenset(
    {"hcd", "cid", "ethcd", "etcid", "excid", "etd", "uvpd", "ead", "ecd", "mixed", "unknown"}
)

#: Allowed ``samples.ms_alkylation_state`` values on MS rows (#1881).
MS_ALKYLATION_STATE_VALUES: frozenset[str] = frozenset(
    {"alkylated", "open_cysteinylation", "unalkylated", "mixed", "unknown"}
)

#: Allowed ``samples.ms_labeling_chemistry`` values on MS rows (#1881).
MS_LABELING_CHEMISTRY_VALUES: frozenset[str] = frozenset(
    {
        "label_free",
        "tmt",
        "tmtpro",
        "silac",
        "itraq",
        "mtraq",
        "dimethyl",
        "tmpp",
        "sulfo_nhs_acetate",
        "aqua",
        "mixed",
        "unknown",
    }
)

#: Allowed ``samples.ms_prep_protocol`` values on MS rows (#1881).
MS_PREP_PROTOCOL_VALUES: frozenset[str] = frozenset(
    {
        "acid_elution_ip",
        "acid_elution_ip_brp_fractionated",
        "acid_elution_ip_scx_fractionated",
        "sequential_ip",
        "low_input_micro_ip",
        "secreted_mhc_ip",
        "mild_acid_elution",
        "mapp",
        "enzymatic_digest",
        "synthetic_library",
        "unknown",
    }
)

#: Allowed ``samples.ms_search_mode`` values on MS rows (#1881).
MS_SEARCH_MODE_VALUES: frozenset[str] = frozenset(
    {
        "database_search",
        "spectral_library",
        "direct_dia",
        "de_novo",
        "hybrid",
        "targeted",
        "unknown",
    }
)

#: Allowed ``samples.ms_rescoring_method`` values on MS rows (#1881).
MS_RESCORING_METHOD_VALUES: frozenset[str] = frozenset(
    {
        "none",
        "percolator",
        "mokapot",
        "prosit",
        "ms2rescore",
        "tims2rescore",
        "oktoberfest",
        "msbooster",
        "inspire",
        "inferys",
        "iprophet",
        "unknown",
    }
)

#: Allowed ``samples.ms_id_evidence`` values on MS rows (#1881).
MS_ID_EVIDENCE_VALUES: frozenset[str] = frozenset(
    {
        "msms_direct",
        "dia_library_match",
        "dia_direct_fragment",
        "targeted_transition",
        "mbr_transfer",
        "imputed",
        "unobserved",
        "mixed",
        "unknown",
    }
)

#: Quantification ion source separating MS1 precursor vs. MS2 fragment quantitation (#1881).
MS_QUANT_ION_SOURCE_VALUES: frozenset[str] = frozenset(
    {"ms1_precursor", "ms2_fragment", "ms1_ms2_combined", "unknown"}
)

#: Categorical DIA precursor isolation window selectivity tier (#1881).
MS_DIA_WINDOW_TIER_VALUES: frozenset[str] = frozenset(
    {
        "narrow_le_4th",
        "medium_5_15th",
        "wide_gt_15th",
        "variable",
        "not_applicable",
        "unknown",
    }
)

#: Provenance of the spectral library used for DIA/spectral-library identification (#1881).
MS_LIBRARY_PROVENANCE_VALUES: frozenset[str] = frozenset(
    {
        "not_applicable",
        "in_silico_predicted",
        "same_study_ip_dda",
        "same_study_mae_dda",
        "pan_allele_public_dda",
        "hybrid_dda_insilico",
        "unknown",
    }
)

#: Whether post-search MHC binding/motif prediction filtering was applied to MS hits (#1881).
#: Strictly distinct from ``has_predicted_restriction`` (allele attribution of unfiltered hits).
MS_BINDING_POST_FILTER_VALUES: frozenset[str] = frozenset(
    {"none", "netmhcpan", "mixmhcpred", "gibbscluster", "other_predictor", "unknown"}
)

#: Legacy 10-axis column tuple retained for ``training_export`` compatibility.
MS_TEN_AXIS_COLUMNS: tuple[str, ...] = (
    "ms_acquisition_scheme",
    "ms_analyzer_family",
    "ms_ion_mobility",
    "ms_fragmentation_mode",
    "ms_alkylation_state",
    "ms_labeling_chemistry",
    "ms_prep_protocol",
    "ms_search_mode",
    "ms_rescoring_method",
    "ms_id_evidence",
)

#: Specialized immunoprecipitation preparation subtypes that upgrade generic ``acid_elution_ip``.
SPECIALIZED_IP_PREP_PROTOCOLS: frozenset[str] = frozenset(
    {
        "acid_elution_ip_brp_fractionated",
        "acid_elution_ip_scx_fractionated",
        "sequential_ip",
        "low_input_micro_ip",
        "secreted_mhc_ip",
    }
)

#: Assay detectors that represent genuine MS readouts even on non-elution ``processing_assays`` rows.
MS_ASSAY_DETECTORS: frozenset[str] = frozenset({"lc_ms_ms", "maldi_ms"})

# ── YAML Curation-Layer Tuples (re-exported by hitlist.curation) ─────────────

CURATION_PREP_PROTOCOL_VALUES: tuple[str, ...] = (
    "acid_elution_ip",
    "acid_elution_ip_brp_fractionated",
    "acid_elution_ip_scx_fractionated",
    "sequential_ip",
    "low_input_micro_ip",
    "secreted_mhc_ip",
    "mild_acid_surface",
    "enzymatic_digest",
    "synthetic_assay",
    "unknown",
)

CURATION_SEARCH_MODE_VALUES: tuple[str, ...] = (
    "database_search",
    "de_novo",
    "hybrid",
    "spectral_library",
    "direct_dia",
    "targeted",
    "unknown",
)

CURATION_RESCORING_METHOD_VALUES: tuple[str, ...] = (
    "none",
    "percolator",
    "mokapot",
    "prosit",
    "ms2rescore",
    "tims2rescore",
    "oktoberfest",
    "msbooster",
    "inspire",
    "inferys",
    "iprophet",
    "unknown",
)

CURATION_FDR_TIER_VALUES: tuple[str, ...] = (
    "strict_le_1pct",
    "moderate_le_5pct",
    "loose_gt_5pct",
    "unknown",
)

CURATION_FDR_LEVEL_VALUES: tuple[str, ...] = (
    "psm",
    "peptide",
    "protein",
    "mixed",
    "unknown",
)

CURATION_ALKYLATION_STATE_VALUES: tuple[str, ...] = (
    "alkylated",
    "open_cysteinylation",
    "unalkylated",
    "mixed",
    "unknown",
)

CURATION_REDUCTION_REAGENT_VALUES: tuple[str, ...] = (
    "tcep",
    "dtt",
    "none",
    "unknown",
)

CURATION_ALKYLATION_TIMING_VALUES: tuple[str, ...] = (
    "post_elution",
    "lysis_only",
    "none",
    "unknown",
)

CURATION_INSTRUMENT_FAMILY_VALUES: tuple[str, ...] = (
    "orbitrap",
    "orbitrap_astral",
    "timstof",
    "zenotof",
    "tof",
    "fticr",
    "ion_trap",
    "qqq",
    "maldi",
    "mixed",
    "other",
    "unknown",
)

CURATION_SEARCH_ENGINE_FAMILY_VALUES: tuple[str, ...] = (
    "maxquant",
    "peaks",
    "msfragger_fragpipe",
    "sequest_pd",
    "mascot",
    "comet_percolator",
    "diann_spectronaut",
    "byonic",
    "spectrum_mill",
    "proteinpilot",
    "xtandem",
    "mixed",
    "other",
    "unknown",
)

CURATION_ION_MOBILITY_MODE_VALUES: tuple[str, ...] = (
    "none",
    "TIMS",
    "FAIMS",
    "TWIMS",
    "DTIMS",
    "unknown",
)

# ── Declarative Sample-Level MS Field Registry ───────────────────────────────


@dataclass(frozen=True)
class MsSampleFieldSpec:
    """Contract for one MS string enum column on ``samples.parquet`` (#1881).

    Attributes
    ----------
    column:
        Column name on ``samples.parquet``.
    allowed_ms_values:
        Non-empty canonical tokens permitted when the sample is an MS sample.
    default_on_ms:
        Fallback token applied by :func:`finalize_sample_ms_protocol` when an MS
        sample leaves the column blank.
    allow_on_processing_ms:
        Whether non-elution ``processing_assays`` rows with an MS detector
        (``assay_detector in {"lc_ms_ms", "maldi_ms"}``, ``ms_scope == ""``) may
        populate this column (still validated strictly against ``allowed_ms_values``
        whenever non-empty).
    """

    column: str
    allowed_ms_values: frozenset[str]
    default_on_ms: str = "unknown"
    allow_on_processing_ms: bool = True


MS_SAMPLE_FIELD_SPECS: tuple[MsSampleFieldSpec, ...] = (
    MsSampleFieldSpec("ms_acquisition_scheme", MS_ACQUISITION_SCHEME_VALUES),
    MsSampleFieldSpec("ms_acquisition_paradigm", MS_ACQUISITION_PARADIGM_VALUES),
    MsSampleFieldSpec("ms_analyzer_family", MS_ANALYZER_FAMILY_VALUES),
    MsSampleFieldSpec("ms_ion_mobility", MS_ION_MOBILITY_VALUES),
    MsSampleFieldSpec("ms_fragmentation_mode", MS_FRAGMENTATION_MODE_VALUES),
    MsSampleFieldSpec("ms_alkylation_state", MS_ALKYLATION_STATE_VALUES),
    MsSampleFieldSpec(
        "ms_reduction_reagent",
        MS_REDUCTION_REAGENT_VALUES - {""},
        allow_on_processing_ms=False,
    ),
    MsSampleFieldSpec(
        "ms_alkylation_timing",
        MS_ALKYLATION_TIMING_VALUES - {""},
        allow_on_processing_ms=False,
    ),
    MsSampleFieldSpec("ms_labeling_chemistry", MS_LABELING_CHEMISTRY_VALUES),
    MsSampleFieldSpec("ms_prep_protocol", MS_PREP_PROTOCOL_VALUES),
    MsSampleFieldSpec("ms_search_mode", MS_SEARCH_MODE_VALUES),
    MsSampleFieldSpec("ms_rescoring_method", MS_RESCORING_METHOD_VALUES),
    MsSampleFieldSpec("ms_id_evidence", MS_ID_EVIDENCE_VALUES),
    MsSampleFieldSpec("ms_quant_ion_source", MS_QUANT_ION_SOURCE_VALUES),
    MsSampleFieldSpec("ms_dia_window_tier", MS_DIA_WINDOW_TIER_VALUES),
    MsSampleFieldSpec("ms_library_provenance", MS_LIBRARY_PROVENANCE_VALUES),
    MsSampleFieldSpec("ms_binding_post_filter", MS_BINDING_POST_FILTER_VALUES),
)

MS_PROTOCOL_COLUMNS: tuple[str, ...] = (
    *(spec.column for spec in MS_SAMPLE_FIELD_SPECS),
    "ms_dia_window_width_th",
)

# ── Internal String & Token Helpers ──────────────────────────────────────────

_NULL_TOKENS: frozenset[str] = frozenset({"", "nan", "<na>", "null", "n/a", "na"})
_NONE_STRINGS: frozenset[str] = frozenset({"none"})


def _clean_text(raw: object, *, preserve_none: bool = False) -> str:
    if raw is None:
        return ""
    if isinstance(raw, float) and math.isnan(raw):
        return ""
    text = str(raw).strip()
    low = text.lower()
    if low in _NULL_TOKENS:
        return ""
    if not preserve_none and low in _NONE_STRINGS:
        return ""
    return text


def _opt_positive_float(raw: object) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if (math.isfinite(val) and val > 0.0) else None
    text = _clean_text(raw)
    if not text:
        return None
    try:
        val = float(text)
    except ValueError:
        return None
    return val if (math.isfinite(val) and val > 0.0) else None


def _match_first_rule(text: str, rules: tuple[tuple[str, tuple[str, ...]], ...]) -> str | None:
    for canonical, needles in rules:
        if any(needle in text for needle in needles):
            return canonical
    return None


# ── Pure Classifiers (shared with hitlist.curation) ──────────────────────────

_ALKYLATION_TOKENS: tuple[str, ...] = (
    "c:carbamidomethyl",
    "c_cam",
    "carbamidomethyl",
    "iodoacetamide",
    "chloroacetamide",
    "propionamide",
    "methylthio",
)
_CYSTEINYLATION_TOKENS: tuple[str, ...] = (
    "c:cysteinylation",
    "cystl:c",
    "cysteinyl",
)
_INSTRUMENT_PART_SPLIT_RE = re.compile(r"\s*;\s*|\s*,\s*|\s+/\s+")

_INSTRUMENT_FAMILY_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("timstof", ("timstof", "tims tof")),
    ("orbitrap_astral", ("astral",)),
    ("zenotof", ("zenotof", "zeno tof")),
    (
        "orbitrap",
        (
            "orbitrap",
            "q exactive",
            "q-exactive",
            "qe ",
            "qe+",
            "exploris",
            "fusion",
            "lumos",
            "eclipse",
        ),
    ),
    ("fticr", ("ft-icr", "fticr", "ftms", "ltq-ft", "ltq ft")),
    ("maldi", ("maldi",)),
    (
        "qqq",
        ("tsq", "triple quad", "triple-quad", "altis", "quantiva", "endura", "xevo tq", "qqq"),
    ),
    (
        "tof",
        (
            "q-tof",
            "qtof",
            "qstar",
            "tripletof",
            "triple tof",
            "synapt",
            "impact",
            "maxis",
            "xevo",
            "sciex",
            "tof",
        ),
    ),
    ("ion_trap", ("ltq", "lcq", "ion trap", "ion-trap", "qtrap", "quadrupole")),
)

_SEARCH_ENGINE_FAMILY_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("maxquant", ("maxquant", "andromeda")),
    ("peaks", ("peaks",)),
    ("msfragger_fragpipe", ("msfragger", "fragpipe", "philosopher")),
    ("sequest_pd", ("sequest", "proteome discoverer")),
    ("mascot", ("mascot",)),
    ("comet_percolator", ("comet", "percolator")),
    ("diann_spectronaut", ("dia-nn", "diann", "spectronaut")),
    ("byonic", ("byonic",)),
    ("spectrum_mill", ("spectrum mill",)),
    ("proteinpilot", ("proteinpilot",)),
    ("xtandem", ("tandem",)),
)


def serialize_search_modifications(raw: object) -> str:
    """Serialize curated ``search_modifications`` (list or string) as a ``;``-joined string (#1037)."""
    if raw is None:
        return ""
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.split(";") if p.strip()]
        return ";".join(dict.fromkeys(parts))
    if isinstance(raw, (list, tuple, set)):
        parts = [str(p).strip() for p in raw if p is not None and str(p).strip()]
        return ";".join(dict.fromkeys(parts))
    raise ValueError(f"search_modifications must be a list or string, got {type(raw).__name__}")


def classify_alkylation_state(
    search_modifications: object,
    *,
    explicit_state: str | None = None,
) -> str:
    """Normalize cysteine alkylation chemistry from ``search_modifications`` (#1063).

    Never fabricates ``"unalkylated"`` merely from the absence of a cysteine
    token in ``search_modifications``; returns ``"unknown"`` unless alkylation,
    cysteinylation, or an explicit ``alkylation_state`` is declared.
    """
    if explicit_state is not None:
        state = str(explicit_state).strip().lower()
        if state and state != "unknown":
            if state not in CURATION_ALKYLATION_STATE_VALUES:
                raise ValueError(
                    f"Invalid alkylation_state {state!r}; expected one of "
                    f"{CURATION_ALKYLATION_STATE_VALUES}"
                )
            return state
    serialized = serialize_search_modifications(search_modifications)
    if not serialized:
        return "unknown"
    lowered = serialized.lower()
    has_alk = any(tok in lowered for tok in _ALKYLATION_TOKENS)
    has_cystl = any(tok in lowered for tok in _CYSTEINYLATION_TOKENS)
    if has_alk and has_cystl:
        return "mixed"
    if has_alk:
        return "alkylated"
    if has_cystl:
        return "open_cysteinylation"
    return "unknown"


def classify_ion_mobility_mode(
    instrument: str | None,
    acquisition_mode: str | None = "",
    *,
    explicit_mode: str | None = None,
    faims_cv_voltages: str | None = "",
) -> str:
    """Classify ion-mobility acquisition mode into :data:`CURATION_ION_MOBILITY_MODE_VALUES` (#1272)."""
    if explicit_mode is not None:
        raw = str(explicit_mode).strip()
        if raw and raw.lower() != "unknown":
            for allowed in CURATION_ION_MOBILITY_MODE_VALUES:
                if raw.lower() == allowed.lower():
                    return allowed
            raise ValueError(
                f"Invalid ion_mobility_mode {raw!r}; expected one of "
                f"{CURATION_ION_MOBILITY_MODE_VALUES}"
            )
    if str(faims_cv_voltages or "").strip():
        return "FAIMS"
    inst = str(instrument or "").strip().lower()
    acq = str(acquisition_mode or "").strip().lower()
    if "faims" in inst or "faims" in acq:
        return "FAIMS"
    if "pasef" in acq or "timstof" in inst:
        return "TIMS"
    if "synapt" in inst or "twims" in inst or "twims" in acq:
        return "TWIMS"
    if "dtims" in inst or "dtims" in acq or "6560" in inst:
        return "DTIMS"
    return "unknown"


def classify_instrument_family(instrument: str | None) -> str:
    """Classify a raw ``instrument`` string into a controlled instrument family (#1063, #1406)."""
    text = "" if instrument is None else str(instrument).strip()
    if not text:
        return "unknown"
    families: set[str] = set()
    for part in _INSTRUMENT_PART_SPLIT_RE.split(text):
        p = part.strip().lower()
        if not p:
            continue
        matched = _match_first_rule(p, _INSTRUMENT_FAMILY_RULES)
        families.add(matched if matched is not None else "other")
    if not families:
        return "unknown"
    if len(families) == 1:
        return next(iter(families))
    return "mixed"


def classify_search_engine_family(search_engine: str | None) -> str:
    """Classify a raw ``search_engine`` string into a controlled search-engine family (#1063)."""
    text = "" if search_engine is None else str(search_engine).strip()
    if not text:
        return "unknown"
    families: set[str] = set()
    for part in text.split(";"):
        p = part.strip().lower()
        if not p:
            continue
        matched = _match_first_rule(p, _SEARCH_ENGINE_FAMILY_RULES)
        families.add(matched if matched is not None else "other")
    if not families:
        return "unknown"
    if len(families) == 1:
        return next(iter(families))
    return "mixed"


# ── Declarative MS Protocol Normalizers ──────────────────────────────────────

_ACQ_SUBSTRING_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("synchro_pasef", ("synchro-pasef", "synchro_pasef", "synchropasef")),
    ("slice_pasef", ("slice-pasef", "slice_pasef", "slicepasef")),
    ("dia_pasef", ("dia-pasef", "dia_pasef", "diapasef")),
    ("dda_pasef", ("dda-pasef", "dda_pasef", "ddapasef")),
    ("plexdia", ("plexdia", "plex-dia", "plex_dia")),
    ("narrow_window_dia", ("narrow-window dia", "narrow_window_dia", "narrow window dia")),
    ("gpf_dia", ("gpf-dia", "gpf_dia", "gas-phase fractionation dia")),
    ("boxcar", ("boxcar",)),
    ("surequant", ("surequant",)),
    ("tomahaq", ("tomahaq",)),
    ("prm", ("mrmhr", "mrm-hr", "mrm_hr")),
)

_FRAG_TOKEN_ALIASES: Mapping[str, str] = MappingProxyType(
    {
        "ethcd": "ethcd",
        "etci": "etcid",
        "etcid": "etcid",
        "excid": "excid",
        "uvpd": "uvpd",
        "ead": "ead",
        "ecd": "ecd",
        "hcd": "hcd",
        "cid": "cid",
        "etd": "etd",
    }
)

_PREP_PROTOCOL_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("mild_acid_elution", ("mild_acid",)),
    ("secreted_mhc_ip", ("secreted", "shla", "soluble_hla", "plasma_ip")),
    ("acid_elution_ip_brp_fractionated", ("brp", "basic_rp", "high_ph", "high-ph")),
    ("acid_elution_ip_scx_fractionated", ("scx",)),
    ("sequential_ip", ("sequential_ip", "serial_ip")),
    ("low_input_micro_ip", ("low_input", "micro_ip", "96_well")),
    ("acid_elution_ip", ("acid_elution", "ip")),
)

_RESCORING_ORDER: tuple[str, ...] = (
    "tims2rescore",
    "ms2rescore",
    "oktoberfest",
    "msbooster",
    "inspire",
    "inferys",
    "iprophet",
    "prosit",
    "mokapot",
    "percolator",
)


def acquisition_scheme_to_paradigm(scheme: object) -> str:
    """Map a normalized or raw ``ms_acquisition_scheme`` deterministically to its paradigm (#1881).

    Returns ``""`` when ``scheme`` is empty; otherwise returns one of
    :data:`MS_ACQUISITION_PARADIGM_VALUES` (``dda | dia | targeted | mixed | unknown``).
    """
    tok = _clean_text(scheme).lower()
    if not tok:
        return ""
    direct = MS_ACQUISITION_SCHEME_TO_PARADIGM.get(tok)
    if direct is not None:
        return direct
    norm = normalize_ms_acquisition_scheme(tok)
    return MS_ACQUISITION_SCHEME_TO_PARADIGM.get(norm, "unknown")


def _classify_single_acq_token(token: str, *, from_quant_method: bool = False) -> str:
    s = token.strip().lower()
    if not s or s == "unknown":
        return ""
    matched = _match_first_rule(s, _ACQ_SUBSTRING_RULES)
    if matched is not None:
        return matched
    if re.search(r"\bndia\b", s) or (from_quant_method and "ndia" in s):
        return "narrow_window_dia"
    if re.search(r"\bprm\b", s) or (from_quant_method and "prm" in s):
        return "prm"
    if re.search(r"\b(?:mrm|srm)\b", s) or (from_quant_method and ("mrm" in s or "srm" in s)):
        return "mrm"
    if from_quant_method:
        has_dia = "dia_" in s or "_dia" in s or "swath" in s
        has_dda = "dda_" in s or "_dda" in s
    else:
        has_dia = bool(re.search(r"\bdia\b", s)) or "swath" in s or "data-independent" in s
        has_dda = bool(re.search(r"\bdda\b", s)) or "data-dependent" in s
    if has_dia and has_dda:
        return "mixed"
    if has_dia:
        return "dia"
    if has_dda:
        return "dda"
    return ""


def normalize_ms_acquisition_scheme(raw_acq: object, quant_method: object = "") -> str:
    """Normalize MS acquisition scheme into :data:`MS_ACQUISITION_SCHEME_VALUES`.

    Always prefers explicit ``raw_acq`` over ``quant_method``.
    """
    s = _clean_text(raw_acq).lower()
    if s and s != "unknown":
        schemes = {
            tok
            for part in re.split(r"[;,]+", s)
            if (tok := _classify_single_acq_token(part, from_quant_method=False))
        }
        if len(schemes) == 1:
            return next(iter(schemes))
        if len(schemes) > 1:
            return "mixed"
    qm = _clean_text(quant_method).lower()
    if not qm or qm == "unknown":
        return "unknown"
    return _classify_single_acq_token(qm, from_quant_method=True) or "unknown"


def normalize_ms_analyzer_family(instrument: object, instrument_family: object = "") -> str:
    """Normalize MS analyzer family strictly into :data:`MS_ANALYZER_FAMILY_VALUES`."""
    inst = _clean_text(instrument)
    if inst:
        classified = classify_instrument_family(inst)
        if classified != "unknown":
            return classified
    fam = _clean_text(instrument_family).lower()
    if fam in MS_ANALYZER_FAMILY_VALUES:
        return fam
    if fam and fam != "unknown":
        classified = classify_instrument_family(fam)
        if classified in MS_ANALYZER_FAMILY_VALUES:
            return classified
    return "unknown"


def normalize_ms_ion_mobility(raw_im: object, instrument: object = "", acq: object = "") -> str:
    """Normalize ion-mobility mode strictly into :data:`MS_ION_MOBILITY_VALUES`."""
    im = _clean_text(raw_im, preserve_none=True)
    if im and im.lower() != "unknown":
        low = im.lower()
        for key in ("dtims", "twims", "faims", "tims"):
            if key in low:
                return key
        if low in {"none", "no", "absent"}:
            return "none"
    classified = classify_ion_mobility_mode(_clean_text(instrument), _clean_text(acq)).lower()
    return classified if classified in MS_ION_MOBILITY_VALUES else "unknown"


def normalize_ms_fragmentation_mode(raw_frag: object) -> str:
    """Normalize MS fragmentation mode strictly into :data:`MS_FRAGMENTATION_MODE_VALUES`."""
    s = _clean_text(raw_frag).lower()
    if not s or s == "unknown":
        return "unknown"
    tokens = {
        mapped
        for part in re.split(r"[;,/+&\s]+", s)
        if (mapped := _FRAG_TOKEN_ALIASES.get(part.strip())) is not None
    }
    if not tokens:
        return "unknown"
    return next(iter(tokens)) if len(tokens) == 1 else "mixed"


def normalize_ms_alkylation_state(raw_alk: object, search_mods: object = "") -> str:
    """Normalize MS cysteine alkylation state strictly into :data:`MS_ALKYLATION_STATE_VALUES` (#1724, #1771).

    Preserves explicit ``"unalkylated"`` (and synonyms ``"unmodified"``,
    ``"no_alkylation"``) separately from ``"open_cysteinylation"``. Never fabricates
    ``"unalkylated"`` from missing tokens or bare ``search_modifications`` without
    cysteine tokens.
    """
    alk = _clean_text(raw_alk).lower()
    if alk in MS_ALKYLATION_STATE_VALUES and alk != "unknown":
        return alk
    if alk in {"unmodified", "no_alkylation"}:
        return "unalkylated"
    mods = _clean_text(search_mods)
    if mods:
        return classify_alkylation_state(mods)
    return "unknown"


def normalize_ms_labeling_chemistry(raw_label: object, quant_method: object = "") -> str:
    """Normalize MS chemical/isotopic labeling chemistry into :data:`MS_LABELING_CHEMISTRY_VALUES`."""
    s = f"{_clean_text(raw_label)} {_clean_text(quant_method)}".lower()
    if not s.strip():
        return "unknown"
    has_tmtpro = any(tok in s for tok in ("tmtpro", "tmt-pro", "tmt_pro", "tmt16", "tmt18"))
    has_tmt = (not has_tmtpro) and any(tok in s for tok in ("tmt", "hipmhc", "tomahaq"))
    has_lf = any(tok in s for tok in ("label-free", "label_free", "lfq", "ms1_area"))
    labeled_kinds = [
        lbl
        for lbl, present in (
            ("tmtpro", has_tmtpro),
            ("tmt", has_tmt),
            ("silac", "silac" in s),
            ("itraq", "itraq" in s),
            ("mtraq", "mtraq" in s or "plexdia" in s),
            ("dimethyl", "dimethyl" in s),
            ("tmpp", "tmpp" in s),
            ("sulfo_nhs_acetate", "sulfo-nhs-acetate" in s or "sulfo_nhs_acetate" in s),
            ("aqua", any(tok in s for tok in ("aqua", "surequant", "isomhc", "heavy"))),
        )
        if present
    ]
    if len(labeled_kinds) > 1 or (len(labeled_kinds) >= 1 and has_lf and "label-free +" in s):
        return "mixed"
    if len(labeled_kinds) == 1:
        return labeled_kinds[0]
    if has_lf:
        return "label_free"
    return "unknown"


def normalize_ms_prep_protocol(raw_prep: object, measured_pool: object = "") -> str:
    """Normalize MS sample preparation/elution protocol into :data:`MS_PREP_PROTOCOL_VALUES`.

    Distinguishes intracellular proteasome capture (``mapp``, ``proteasome_associated``)
    from cell-free enzymatic / proteasome digests (``enzymatic_digest``).
    """
    s = _clean_text(raw_prep).lower()
    pool = _clean_text(measured_pool).lower()
    if "mapp" in s or "mapp" in pool or "proteasome_associated" in pool:
        return "mapp"
    if "synthetic" in s or "synthetic" in pool:
        return "synthetic_library"
    if (
        "enzymatic" in s
        or "digest" in s
        or "proteomics" in pool
        or "protein_inference" in pool
        or "cell_free_proteasome" in pool
        or "cell_free_erap" in pool
        or "cell_free_endolysosomal" in pool
    ):
        return "enzymatic_digest"
    matched = _match_first_rule(s, _PREP_PROTOCOL_RULES)
    return matched if matched is not None else "unknown"


def normalize_ms_search_mode(
    raw_mode: object, search_engine: object = "", acq_scheme: object = ""
) -> str:
    """Normalize MS peptide identification search mode into :data:`MS_SEARCH_MODE_VALUES`."""
    m = _clean_text(raw_mode).lower()
    if m in {"direct_dia", "directdia", "library_free", "library-free", "diatracer"}:
        return "direct_dia"
    if m in MS_SEARCH_MODE_VALUES and m != "unknown":
        return m
    se = _clean_text(search_engine).lower()
    if any(
        tok in se
        for tok in (
            "directdia",
            "direct_dia",
            "direct-dia",
            "library-free",
            "library_free",
            "diatracer",
            "msfragger-dia",
            "msfragger_dia",
        )
    ):
        return "direct_dia"
    paradigm = acquisition_scheme_to_paradigm(acq_scheme)
    if paradigm == "targeted" or "skyline" in se:
        return "targeted"
    if "dia-nn" in se or "diann" in se or "spectronaut" in se or paradigm == "dia":
        return "spectral_library"
    if "peaks" in se and "db" not in se:
        return "de_novo"
    if se:
        return "database_search"
    return "unknown"


def normalize_ms_rescoring_method(
    search_engine: object,
    search_engine_family: object = "",
    raw_rescoring: object = "",
) -> str:
    """Normalize PSM/peptide rescoring method into :data:`MS_RESCORING_METHOD_VALUES`."""
    raw_r = _clean_text(raw_rescoring, preserve_none=True).lower()
    if raw_r and raw_r != "unknown":
        for tok in (*_RESCORING_ORDER, "none"):
            if tok in raw_r:
                return tok
    s = f"{_clean_text(search_engine)} {_clean_text(search_engine_family)}".lower()
    if not s.strip():
        return "unknown"
    for tok in _RESCORING_ORDER:
        if tok in s:
            return tok
    if classify_search_engine_family(_clean_text(search_engine)) == "comet_percolator":
        return "percolator"
    return "none" if s.strip() != "unknown" else "unknown"


def normalize_ms_id_evidence(
    raw_ev: object,
    *,
    quant_ev: object = "",
    is_mbr: object = None,
    is_imputed: object = None,
    value_status: object = "",
) -> str:
    """Normalize observation-level MS identification evidence into :data:`MS_ID_EVIDENCE_VALUES`."""
    vs = _clean_text(value_status).lower()
    if vs in {"missing", "below_lod", "below_lloq", "zero_reported"}:
        return "unobserved"
    if is_imputed is True:
        return "imputed"
    if is_mbr is True:
        return "mbr_transfer"
    qe = _clean_text(quant_ev).lower()
    if qe in MS_ID_EVIDENCE_VALUES - {"mixed", "unknown"}:
        return qe
    ev = _clean_text(raw_ev).lower()
    if ev == "match_between_runs":
        return "mbr_transfer"
    if ev in {"dia_direct_fragment", "direct_dia", "directdia"}:
        return "dia_direct_fragment"
    if ev in {"msms", "msms_direct", "msms_and_mbr"}:
        return "msms_direct"
    if ev in {"dia_library", "dia_library_match", "library"}:
        return "dia_library_match"
    if ev in {"targeted", "targeted_transition", "prm", "mrm", "surequant"}:
        return "targeted_transition"
    if ev in MS_ID_EVIDENCE_VALUES:
        return ev
    return "unknown"


def normalize_ms_fdr_tier(raw: object) -> str:
    """Normalize MS FDR tier strictly into :data:`MS_FDR_TIER_VALUES`."""
    low = _clean_text(raw).lower()
    if not low:
        return ""
    return low if low in MS_FDR_TIER_VALUES else "unknown"


def normalize_ms_fdr_level(raw: object) -> str:
    """Normalize MS FDR level strictly into :data:`MS_FDR_LEVEL_VALUES`."""
    low = _clean_text(raw).lower()
    if not low:
        return ""
    return low if low in MS_FDR_LEVEL_VALUES else "unknown"


def normalize_ms_quant_ion_source(
    raw_source: object = "",
    *,
    quant_method: object = "",
    labeling: object = "",
) -> str:
    """Normalize quantification ion source strictly into :data:`MS_QUANT_ION_SOURCE_VALUES` (#1881).

    Never fabricates a quantification ion source on presence-only or unannotated cohorts;
    only infers from unambiguous ``quant_method``/``labeling`` indicators when ``raw_source``
    is absent.
    """
    src = _clean_text(raw_source).lower()
    if src in MS_QUANT_ION_SOURCE_VALUES:
        return src
    if src in {"ms1", "precursor", "ms1_area", "ms1_intensity"}:
        return "ms1_precursor"
    if src in {"ms2", "fragment", "ms2_area", "ms2_intensity", "transition"}:
        return "ms2_fragment"
    if src in {"ms1_ms2", "both", "combined"}:
        return "ms1_ms2_combined"
    qm = _clean_text(quant_method).lower()
    if qm and "presence_only" not in qm and "binary_detection" not in qm:
        if any(tok in qm for tok in ("ms1_area", "ms1_intensity", "ionquant", "maxlfq_ms1")):
            return "ms1_precursor"
        if any(
            tok in qm
            for tok in (
                "ms2_quantity",
                "diann_precursor_quantity",
                "diapasef_precursor_quantity",
                "diann_quantity",
                "directdia_quantity",
                "eg_totalquantity",
                "skyline_total_area",
                "openswath",
                "targeted_area",
                "surequant",
                "mrm",
                "tomahaq",
            )
        ):
            return "ms2_fragment"
    lbl = _clean_text(labeling).lower()
    if lbl == "silac":
        return "ms1_precursor"
    return "unknown"


def derive_ms_dia_window_tier(
    raw_tier: object = "",
    window_width_th: object = None,
    *,
    scheme: object = "",
    paradigm: object = "",
) -> tuple[str, float | None]:
    """Derive ``(ms_dia_window_tier, ms_dia_window_width_th)`` consistently (#1881).

    Returns ``("not_applicable", None)`` on non-DIA paradigms (``dda``, ``targeted``).
    When a positive finite ``window_width_th`` (Th) is supplied on a DIA/mixed/unknown
    sample, derives the exact tier deterministically:

    - ``<= 4.0`` Th -> ``"narrow_le_4th"``
    - ``<= 15.0`` Th -> ``"medium_5_15th"``
    - ``> 15.0`` Th -> ``"wide_gt_15th"``
    """
    eff_paradigm = _clean_text(paradigm).lower() or acquisition_scheme_to_paradigm(scheme)
    eff_scheme = _clean_text(scheme).lower()
    if eff_paradigm in {"dda", "targeted"}:
        return "not_applicable", None

    width = _opt_positive_float(window_width_th)
    if width is not None:
        if width <= 4.0:
            return "narrow_le_4th", width
        if width <= 15.0:
            return "medium_5_15th", width
        return "wide_gt_15th", width

    tier = _clean_text(raw_tier).lower()
    if tier in MS_DIA_WINDOW_TIER_VALUES and tier != "unknown":
        return tier, None
    if eff_scheme == "narrow_window_dia":
        return "narrow_le_4th", None
    if eff_scheme in {"dia_pasef", "synchro_pasef", "slice_pasef"}:
        return "variable", None
    return "unknown", None


def normalize_ms_library_provenance(
    raw_prov: object = "",
    *,
    search_mode: object = "",
    paradigm: object = "",
) -> str:
    """Normalize spectral library provenance strictly into :data:`MS_LIBRARY_PROVENANCE_VALUES` (#1881)."""
    smode = _clean_text(search_mode).lower()
    eff_p = _clean_text(paradigm).lower()
    if eff_p == "dda" and smode in {"database_search", "de_novo"}:
        return "not_applicable"
    prov = _clean_text(raw_prov).lower()
    if prov in MS_LIBRARY_PROVENANCE_VALUES and prov != "unknown":
        return prov
    if smode == "direct_dia":
        return "in_silico_predicted"
    return "unknown"


def normalize_ms_binding_post_filter(raw_filter: object = "") -> str:
    """Normalize post-search MHC binding filter strictly into :data:`MS_BINDING_POST_FILTER_VALUES` (#1881)."""
    tok = _clean_text(raw_filter, preserve_none=True).lower()
    if tok in MS_BINDING_POST_FILTER_VALUES:
        return tok
    if tok in {"no", "unfiltered", "raw_fdr"}:
        return "none"
    return "unknown"


def normalize_ms_protocol(
    *,
    acquisition_mode: object = "",
    quantification_method: object = "",
    instrument: object = "",
    instrument_family: object = "",
    ion_mobility_mode: object = "",
    fragmentation: object = "",
    alkylation_state: object = "",
    search_modifications: object = "",
    reduction_reagent: object = "unknown",
    alkylation_timing: object = "unknown",
    labeling: object = "",
    prep_protocol: object = "",
    measured_pool: object = "",
    search_mode: object = "",
    search_engine: object = "",
    search_engine_family: object = "",
    rescoring_method: object = "",
    ms_id_evidence: object = "unknown",
    quant_ion_source: object = "",
    dia_window_tier: object = "",
    dia_window_width_th: object = None,
    library_provenance: object = "",
    binding_post_filter: object = "",
) -> dict[str, Any]:
    """Normalize all orthogonal MS protocol axes in a single call (#1881)."""
    sch = normalize_ms_acquisition_scheme(acquisition_mode, quantification_method)
    paradigm = acquisition_scheme_to_paradigm(sch)
    smode = normalize_ms_search_mode(search_mode, search_engine, sch)
    lbl = normalize_ms_labeling_chemistry(labeling, quantification_method)
    win_tier, win_width = derive_ms_dia_window_tier(
        dia_window_tier, dia_window_width_th, scheme=sch, paradigm=paradigm
    )
    red_tok = _clean_text(reduction_reagent, preserve_none=True).lower()
    tim_tok = _clean_text(alkylation_timing, preserve_none=True).lower()
    return {
        "ms_acquisition_scheme": sch,
        "ms_acquisition_paradigm": paradigm,
        "ms_analyzer_family": normalize_ms_analyzer_family(instrument, instrument_family),
        "ms_ion_mobility": normalize_ms_ion_mobility(
            ion_mobility_mode, instrument, acquisition_mode
        ),
        "ms_fragmentation_mode": normalize_ms_fragmentation_mode(fragmentation),
        "ms_alkylation_state": normalize_ms_alkylation_state(
            alkylation_state, search_modifications
        ),
        "ms_reduction_reagent": (
            red_tok if red_tok in (MS_REDUCTION_REAGENT_VALUES - {""}) else "unknown"
        ),
        "ms_alkylation_timing": (
            tim_tok if tim_tok in (MS_ALKYLATION_TIMING_VALUES - {""}) else "unknown"
        ),
        "ms_labeling_chemistry": lbl,
        "ms_prep_protocol": normalize_ms_prep_protocol(prep_protocol, measured_pool),
        "ms_search_mode": smode,
        "ms_rescoring_method": normalize_ms_rescoring_method(
            search_engine, search_engine_family, rescoring_method
        ),
        "ms_id_evidence": normalize_ms_id_evidence(ms_id_evidence),
        "ms_quant_ion_source": normalize_ms_quant_ion_source(
            quant_ion_source, quant_method=quantification_method, labeling=lbl
        ),
        "ms_dia_window_tier": win_tier,
        "ms_dia_window_width_th": win_width,
        "ms_library_provenance": normalize_ms_library_provenance(
            library_provenance, search_mode=smode, paradigm=paradigm
        ),
        "ms_binding_post_filter": normalize_ms_binding_post_filter(binding_post_filter),
    }


def overlay_curated_ms_protocol(
    proto: Mapping[str, Any],
    curated: Mapping[str, Any] | None,
    *,
    inferred_axes: Collection[str] = (),
) -> dict[str, Any]:
    """Overlay verified study-level protocol defaults onto sample metadata (#1848, #1851, #1881).

    Explicit sample-level values always take precedence over study-level defaults.
    Only axes missing/``"unknown"`` on ``proto``, or explicitly marked in ``inferred_axes``
    because the sample omitted that field and normalization inferred a fallback, inherit
    verified curated defaults.
    """
    out = dict(proto)
    if not curated:
        return out
    inferred = set(inferred_axes)

    for ax in (
        "ms_acquisition_scheme",
        "ms_analyzer_family",
        "ms_ion_mobility",
        "ms_fragmentation_mode",
        "ms_labeling_chemistry",
        "ms_prep_protocol",
        "ms_search_mode",
        "ms_quant_ion_source",
        "ms_library_provenance",
        "ms_binding_post_filter",
    ):
        cur_val = curated.get(ax, "unknown")
        if cur_val and cur_val != "unknown" and out.get(ax, "unknown") in {"", "unknown"}:
            out[ax] = cur_val

    # Upgrade generic acid_elution_ip to verified specialized IP subtypes (bRP, SCX, sequential, sHLA, micro-IP).
    cur_prep = curated.get("ms_prep_protocol", "unknown")
    if cur_prep in SPECIALIZED_IP_PREP_PROTOCOLS and out.get("ms_prep_protocol") in {
        "",
        "unknown",
        "acid_elution_ip",
    }:
        out["ms_prep_protocol"] = cur_prep

    # Upgrade inferred DIA search_mode when primary source verifies library-free direct_dia,
    # while preserving any explicit sample-level override (e.g. spectral_library) (#1851).
    eff_paradigm = acquisition_scheme_to_paradigm(out.get("ms_acquisition_scheme", "unknown"))
    if (
        curated.get("ms_search_mode") == "direct_dia"
        and eff_paradigm in {"dia", "mixed", "unknown"}
        and (out.get("ms_search_mode") in {"", "unknown"} or "ms_search_mode" in inferred)
    ):
        out["ms_search_mode"] = "direct_dia"

    # Upgrade analyzer family when older bundle stored generic tof/orbitrap for ZenoTOF/Astral.
    cur_fam = curated.get("ms_analyzer_family", "unknown")
    if cur_fam in {"orbitrap_astral", "zenotof"} and out.get("ms_analyzer_family") in {
        "",
        "unknown",
        "orbitrap",
        "tof",
    }:
        out["ms_analyzer_family"] = cur_fam

    # Populate curated rescoring_method only when omitted/unknown (or inferred "none" from
    # search_engine), never overwriting an explicit sample-level rescoring_method="none" (#1851).
    cur_rescore = curated.get("ms_rescoring_method", "unknown")
    cur_out_rescore = out.get("ms_rescoring_method", "unknown")
    if cur_rescore not in {"", "unknown", "none"} and (
        cur_out_rescore in {"", "unknown"}
        or (cur_out_rescore == "none" and "ms_rescoring_method" in inferred)
    ):
        out["ms_rescoring_method"] = cur_rescore

    # Re-derive paradigm, DIA window width/tier, and library provenance when present in proto/curated.
    eff_scheme = str(out.get("ms_acquisition_scheme") or "unknown")
    eff_paradigm = acquisition_scheme_to_paradigm(eff_scheme)
    if "ms_acquisition_paradigm" in out or "ms_acquisition_paradigm" in curated:
        out["ms_acquisition_paradigm"] = eff_paradigm
    if any(k in out or k in curated for k in ("ms_dia_window_tier", "ms_dia_window_width_th")):
        raw_width = out.get("ms_dia_window_width_th")
        if raw_width is None:
            raw_width = curated.get("ms_dia_window_width_th")
        raw_tier = out.get("ms_dia_window_tier")
        if not raw_tier or raw_tier == "unknown":
            raw_tier = curated.get("ms_dia_window_tier", "unknown")
        win_tier, win_width = derive_ms_dia_window_tier(
            raw_tier, raw_width, scheme=eff_scheme, paradigm=eff_paradigm
        )
        out["ms_dia_window_tier"] = win_tier
        out["ms_dia_window_width_th"] = win_width

    if ("ms_library_provenance" in out or "ms_library_provenance" in curated) and out.get(
        "ms_library_provenance"
    ) in {"", "unknown"}:
        out["ms_library_provenance"] = normalize_ms_library_provenance(
            curated.get("ms_library_provenance", ""),
            search_mode=out.get("ms_search_mode", ""),
            paradigm=eff_paradigm,
        )
    return out


def finalize_sample_ms_protocol(row: dict[str, Any]) -> None:
    """Enforce universal MS vs. non-MS protocol invariants on a mutable sample dict (#1881).

    Guarantees three invariants in one place before ``samples.parquet`` is written:

    1. **Primary MS samples** (``ms_scope != ""``): every column in
       :data:`MS_SAMPLE_FIELD_SPECS` is guaranteed non-empty and inside its frozen
       ``allowed_ms_values`` set, ``ms_acquisition_paradigm`` matches
       :func:`acquisition_scheme_to_paradigm`, and ``ms_dia_window_tier`` /
       ``ms_dia_window_width_th`` are consistent with the paradigm.
    2. **Non-elution MS-detector processing assays** (``ms_scope == ""`` and
       ``assay_detector in {"lc_ms_ms", "maldi_ms"}``): ``fdr_tier``, ``fdr_level``,
       ``ms_reduction_reagent``, and ``ms_alkylation_timing`` stay ``""``, while any
       populated MS protocol columns remain strictly normalized and paradigm-consistent.
    3. **Non-MS assays** (``ms_scope == ""`` and non-MS detector): all MS protocol
       columns and ``fdr_tier``/``fdr_level`` are strictly ``""`` and
       ``ms_dia_window_width_th`` is ``None``.
    """
    ms_scope = str(row.get("ms_scope") or "").strip()
    detector = str(row.get("assay_detector") or "").strip()
    is_ms_table = bool(ms_scope)
    is_proc_ms = (not is_ms_table) and (detector in MS_ASSAY_DETECTORS)

    if not is_ms_table and not is_proc_ms:
        for spec in MS_SAMPLE_FIELD_SPECS:
            row[spec.column] = ""
        row["ms_dia_window_width_th"] = None
        row["fdr_tier"] = ""
        row["fdr_level"] = ""
        return

    if is_proc_ms:
        row["fdr_tier"] = ""
        row["fdr_level"] = ""
        row["ms_reduction_reagent"] = ""
        row["ms_alkylation_timing"] = ""
        sch = str(row.get("ms_acquisition_scheme") or "").strip()
        if sch:
            if sch not in MS_ACQUISITION_SCHEME_VALUES:
                sch = normalize_ms_acquisition_scheme(sch)
            row["ms_acquisition_scheme"] = sch
            paradigm = acquisition_scheme_to_paradigm(sch)
            row["ms_acquisition_paradigm"] = paradigm
            if row.get("ms_dia_window_tier") or row.get("ms_dia_window_width_th") is not None:
                wt, ww = derive_ms_dia_window_tier(
                    row.get("ms_dia_window_tier", ""),
                    row.get("ms_dia_window_width_th"),
                    scheme=sch,
                    paradigm=paradigm,
                )
                row["ms_dia_window_tier"] = wt
                row["ms_dia_window_width_th"] = ww
        else:
            row["ms_acquisition_paradigm"] = ""
            row["ms_dia_window_tier"] = ""
            row["ms_dia_window_width_th"] = None
        for spec in MS_SAMPLE_FIELD_SPECS:
            if not spec.allow_on_processing_ms:
                row[spec.column] = ""
                continue
            val = str(row.get(spec.column) or "").strip()
            if val and val not in spec.allowed_ms_values:
                row[spec.column] = spec.default_on_ms
        return

    # Primary MS fact-table sample (mhc_elution, bulk_shotgun, synthetic_library).
    sch = str(row.get("ms_acquisition_scheme") or "").strip()
    if sch not in MS_ACQUISITION_SCHEME_VALUES:
        sch = normalize_ms_acquisition_scheme(sch) if sch else "unknown"
    paradigm = acquisition_scheme_to_paradigm(sch)
    row["ms_acquisition_scheme"] = sch
    row["ms_acquisition_paradigm"] = paradigm

    win_tier, win_width = derive_ms_dia_window_tier(
        row.get("ms_dia_window_tier", ""),
        row.get("ms_dia_window_width_th"),
        scheme=sch,
        paradigm=paradigm,
    )
    row["ms_dia_window_tier"] = win_tier
    row["ms_dia_window_width_th"] = win_width

    smode = str(row.get("ms_search_mode") or "").strip()
    if smode not in MS_SEARCH_MODE_VALUES:
        smode = "unknown"
    row["ms_search_mode"] = smode

    lib_prov = str(row.get("ms_library_provenance") or "").strip()
    if not lib_prov or lib_prov == "unknown" or lib_prov not in MS_LIBRARY_PROVENANCE_VALUES:
        row["ms_library_provenance"] = normalize_ms_library_provenance(
            lib_prov, search_mode=smode, paradigm=paradigm
        )

    for spec in MS_SAMPLE_FIELD_SPECS:
        val = str(row.get(spec.column) or "").strip()
        if not val or val not in spec.allowed_ms_values:
            row[spec.column] = spec.default_on_ms


# ── Release-Time Arrow Verifier (#1881) ──────────────────────────────────────


def validate_samples_ms_protocol(samples_tbl: pa.Table) -> None:
    """Validate all frozen MS protocol vocabularies and cross-column invariants on ``samples.parquet``."""
    scope_col = samples_tbl.column("ms_scope")
    bad_scope = set(pc.unique(scope_col).to_pylist()) - MS_SCOPE_VALUES
    if bad_scope:
        raise ValueError(f"samples.ms_scope contains invalid value(s): {sorted(bad_scope)}")

    is_ms_table = pc.not_equal(scope_col, "")
    is_non_ms_table = pc.equal(scope_col, "")
    detector_col = samples_tbl.column("assay_detector")
    is_proc_ms = pc.and_(
        is_non_ms_table,
        pc.is_in(detector_col, value_set=pa.array(sorted(MS_ASSAY_DETECTORS))),
    )
    is_true_non_ms = pc.and_(is_non_ms_table, pc.invert(is_proc_ms))

    # 1. Proteomics MS FDR columns: strictly in MS_FDR_*_VALUES and empty on ms_scope == "".
    for fdr_col, allowed in (
        ("fdr_tier", MS_FDR_TIER_VALUES),
        ("fdr_level", MS_FDR_LEVEL_VALUES),
    ):
        bad_fdr = set(pc.unique(samples_tbl.column(fdr_col)).to_pylist()) - allowed
        if bad_fdr:
            raise ValueError(
                f"samples.{fdr_col} contains invalid non-MS value(s): {sorted(bad_fdr)}"
            )
    if bool(
        pc.any(
            pc.and_(
                is_non_ms_table,
                pc.or_(
                    pc.not_equal(samples_tbl.column("fdr_tier"), ""),
                    pc.not_equal(samples_tbl.column("fdr_level"), ""),
                ),
            )
        ).as_py()
    ):
        raise ValueError(
            "samples.fdr_tier / fdr_level are strictly proteomics MS FDR fields and must "
            "be empty on non-MS samples (ms_scope == '')"
        )

    # 2. Validate every declarative MS string enum column across all three sample classes.
    for spec in MS_SAMPLE_FIELD_SPECS:
        col = samples_tbl.column(spec.column)
        allowed_with_empty = spec.allowed_ms_values | {""}
        bad_any = set(pc.unique(col).to_pylist()) - allowed_with_empty
        if bad_any:
            raise ValueError(
                f"samples.{spec.column} contains invalid value(s): {sorted(bad_any)[:5]}"
            )
        # Primary MS samples must never carry blank "" values in any MS protocol column.
        if bool(pc.any(pc.and_(is_ms_table, pc.equal(col, ""))).as_py()):
            raise ValueError(
                f"samples.{spec.column} must be non-empty on all MS samples (ms_scope != '')"
            )
        # Strictly non-MS samples (and processing-MS samples for MS-table-only fields) must be "".
        must_be_empty_mask = is_true_non_ms if spec.allow_on_processing_ms else is_non_ms_table
        if bool(pc.any(pc.and_(must_be_empty_mask, pc.not_equal(col, ""))).as_py()):
            raise ValueError(
                f"samples.{spec.column} is an MS protocol field and must be empty on non-MS samples"
            )

    # 3. Deterministic consistency between ms_acquisition_scheme and ms_acquisition_paradigm.
    schemes = samples_tbl.column("ms_acquisition_scheme").to_pylist()
    paradigms = samples_tbl.column("ms_acquisition_paradigm").to_pylist()
    for sch, par in zip(schemes, paradigms, strict=True):
        expected = MS_ACQUISITION_SCHEME_TO_PARADIGM.get(sch, "") if sch else ""
        if par != expected:
            raise ValueError(
                f"samples.ms_acquisition_paradigm={par!r} disagrees with "
                f"ms_acquisition_scheme={sch!r} (expected {expected!r})"
            )

    # 4. DIA isolation window width & tier physics invariants (#1881).
    width_col = samples_tbl.column("ms_dia_window_width_th")
    tier_col = samples_tbl.column("ms_dia_window_tier")
    valid_w = pc.is_valid(width_col)
    if bool(pc.any(valid_w).as_py()):
        w_vals = pc.filter(width_col, valid_w)
        if bool(pc.any(pc.invert(pc.is_finite(w_vals))).as_py()) or bool(
            pc.any(pc.less_equal(w_vals, 0.0)).as_py()
        ):
            raise ValueError(
                "samples.ms_dia_window_width_th must be finite and strictly positive (> 0 Th)"
            )
        if bool(pc.any(pc.and_(is_true_non_ms, valid_w)).as_py()):
            raise ValueError("samples.ms_dia_window_width_th must be NULL on non-MS samples")
        # Non-DIA paradigms (dda / targeted) must never carry a DIA isolation window width.
        non_dia_par = pc.is_in(
            samples_tbl.column("ms_acquisition_paradigm"), value_set=pa.array(["dda", "targeted"])
        )
        if bool(pc.any(pc.and_(non_dia_par, valid_w)).as_py()):
            raise ValueError(
                "samples.ms_dia_window_width_th must be NULL when ms_acquisition_paradigm is dda/targeted"
            )
        # Verify numeric width matches categorical tier.
        for w, t in zip(width_col.to_pylist(), tier_col.to_pylist(), strict=True):
            if w is None:
                continue
            exp_t, _ = derive_ms_dia_window_tier("", w, paradigm="dia")
            if t != exp_t:
                raise ValueError(
                    f"samples.ms_dia_window_tier={t!r} disagrees with "
                    f"ms_dia_window_width_th={w!r} Th (expected {exp_t!r})"
                )

    # Non-DIA MS samples must report ms_dia_window_tier == "not_applicable".
    non_dia_ms = pc.and_(
        is_ms_table,
        pc.is_in(
            samples_tbl.column("ms_acquisition_paradigm"), value_set=pa.array(["dda", "targeted"])
        ),
    )
    if bool(pc.any(pc.and_(non_dia_ms, pc.not_equal(tier_col, "not_applicable"))).as_py()):
        raise ValueError(
            "samples.ms_dia_window_tier must be 'not_applicable' for dda and targeted MS samples"
        )


__all__ = [
    "CURATION_ALKYLATION_STATE_VALUES",
    "CURATION_ALKYLATION_TIMING_VALUES",
    "CURATION_FDR_LEVEL_VALUES",
    "CURATION_FDR_TIER_VALUES",
    "CURATION_INSTRUMENT_FAMILY_VALUES",
    "CURATION_ION_MOBILITY_MODE_VALUES",
    "CURATION_PREP_PROTOCOL_VALUES",
    "CURATION_REDUCTION_REAGENT_VALUES",
    "CURATION_RESCORING_METHOD_VALUES",
    "CURATION_SEARCH_ENGINE_FAMILY_VALUES",
    "CURATION_SEARCH_MODE_VALUES",
    "DDA_ACQUISITION_SCHEMES",
    "DIA_ACQUISITION_SCHEMES",
    "MS_ACQUISITION_PARADIGM_VALUES",
    "MS_ACQUISITION_SCHEME_TO_PARADIGM",
    "MS_ACQUISITION_SCHEME_VALUES",
    "MS_ALKYLATION_STATE_VALUES",
    "MS_ALKYLATION_TIMING_VALUES",
    "MS_ANALYZER_FAMILY_VALUES",
    "MS_ASSAY_DETECTORS",
    "MS_BINDING_POST_FILTER_VALUES",
    "MS_DIA_WINDOW_TIER_VALUES",
    "MS_FDR_LEVEL_VALUES",
    "MS_FDR_TIER_VALUES",
    "MS_FRAGMENTATION_MODE_VALUES",
    "MS_ID_EVIDENCE_VALUES",
    "MS_ION_MOBILITY_VALUES",
    "MS_LABELING_CHEMISTRY_VALUES",
    "MS_LIBRARY_PROVENANCE_VALUES",
    "MS_PREP_PROTOCOL_VALUES",
    "MS_PROTOCOL_COLUMNS",
    "MS_QUANT_ION_SOURCE_VALUES",
    "MS_REDUCTION_REAGENT_VALUES",
    "MS_RESCORING_METHOD_VALUES",
    "MS_SAMPLE_FIELD_SPECS",
    "MS_SCOPE_VALUES",
    "MS_SEARCH_MODE_VALUES",
    "MS_TEN_AXIS_COLUMNS",
    "SPECIALIZED_IP_PREP_PROTOCOLS",
    "TARGETED_ACQUISITION_SCHEMES",
    "MsSampleFieldSpec",
    "acquisition_scheme_to_paradigm",
    "classify_alkylation_state",
    "classify_instrument_family",
    "classify_ion_mobility_mode",
    "classify_search_engine_family",
    "derive_ms_dia_window_tier",
    "finalize_sample_ms_protocol",
    "normalize_ms_acquisition_scheme",
    "normalize_ms_alkylation_state",
    "normalize_ms_analyzer_family",
    "normalize_ms_binding_post_filter",
    "normalize_ms_fdr_level",
    "normalize_ms_fdr_tier",
    "normalize_ms_fragmentation_mode",
    "normalize_ms_id_evidence",
    "normalize_ms_ion_mobility",
    "normalize_ms_labeling_chemistry",
    "normalize_ms_library_provenance",
    "normalize_ms_prep_protocol",
    "normalize_ms_protocol",
    "normalize_ms_quant_ion_source",
    "normalize_ms_rescoring_method",
    "normalize_ms_search_mode",
    "overlay_curated_ms_protocol",
    "serialize_search_modifications",
    "validate_samples_ms_protocol",
]
