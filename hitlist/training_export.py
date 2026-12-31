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

"""Unified, lossless 4-table native Arrow ``training_export`` contract (#1723-#1725).

Consolidates Hitlist's multi-modality training corpus (MS elution, untyped MS,
binding affinity, pMHC stability, T-cell/TCR immunogenicity, partial-pathway
antigen processing, yeast display, NK/KIR/NKG2 receptors, bulk proteomics,
quantitative MS abundance, LC retention time, and TIMS ion mobility) into a
single SHA-256-verified, zero-cap directory of 4 normalized Parquet tables plus
``manifest.json``:

1. ``mhc_catalog.parquet``: Deduplicated MHC molecules pre-resolved once via
   ``mhcseqs >= 2.63.0`` (Class I, Class II heterodimers, non-classical, and
   verified point/deletion mutants kept distinct from wild-type).
2. ``proteomes.parquet``: Unified host, pathogen, and processing-substrate
   reference protein sequences with gene IDs and subcellular localization.
3. ``observations/<modality>.parquet``: 12 plain-English modality Parquet files
   sharing one identical, flat, native typed Arrow schema (zero ``row_json``),
   directly readable as a single PyArrow dataset (``pq.read_table(out / "observations")``
   or ``pyarrow.dataset.dataset(...)``) with ``mhc_ids: list<int32>`` FKs,
   ``pmid: int64``, ``reference_year: int32``, ``benchmark_partition``,
   ``external_overlap_flags: list<string>``, ``split``, and ``unseen_study_val``
   for sub-second vectorized ``pyarrow.compute.is_in`` embargo filtering.
4. ``contrasts.parquet``: First-class within-sample / within-condition paired
   contrasts (``apc_perturbation``, ``dia_vs_dda``, ``dm_editing``,
   ``cytokine_stimulation``, ``proteasome_isoform``, ``erap_allotype``) with
   verified ``obs_id_a``/``obs_id_b`` FKs, ``mhc_ids``, and complete 10-axis
   MS protocol columns (#1727).
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import re
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as _pa_compute
import pyarrow.parquet as pq

from . import dataset as _dataset
from ._contrast_matching import control_pairs, unique_members
from ._substrate_index import SubstrateIndex
from .bundle_tables import parse_allele_set
from .curation import (
    classify_alkylation_state,
    classify_instrument_family,
    classify_ion_mobility_mode,
    classify_search_engine_family,
    normalize_mhc_class_token,
    normalize_species,
)
from .curation_yaml import load_curation_yaml
from .schema_conventions import coerce_nullable_boolean_series

# pyarrow.compute exports C++ kernels dynamically at runtime, which type checkers
# cannot resolve statically without an Any-typed module alias.
pc: Any = _pa_compute

SCHEMA_VERSION: int = 1
FORMAT_NAME: str = "hitlist-training-export-v1"

#: Plain-English canonical observation modalities (#1723, #1725).
OBSERVATION_MODALITIES: tuple[str, ...] = (
    "class1_elution_ms",
    "class2_elution_ms",
    "untyped_elution_ms",
    "binding_and_stability",
    "tcell_and_tcr",
    "antigen_processing",
    "bulk_proteomics",
    "yeast_display_binding",
    "nk_receptor_binding",
    "quantitative_ms_abundance",
    "ms_retention_time",
    "ms_ion_mobility",
)

CONTRAST_TYPES: frozenset[str] = frozenset(
    {
        "apc_perturbation",
        "dia_vs_dda",
        "dm_editing",
        "cytokine_stimulation",
        "proteasome_isoform",
        "erap_allotype",
        "elution_or_compartment",
    }
)

FC_CENSOR_STATUS_VALUES: frozenset[str] = frozenset(
    {"exact", "left_censored", "right_censored", "both_missing"}
)

MHC_RESOLUTION_STATUS_VALUES: frozenset[str] = frozenset(
    {
        "resolved",
        "partially_resolved",
        "untyped_mhc",
        "cell_line_inferred",
        "unresolved_excluded",
    }
)

SPLIT_VALUES: frozenset[str] = frozenset({"train", "validation", "test"})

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

MHC_CATALOG_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("mhc_id", pa.int32(), nullable=False),
        pa.field("canonical_allele", pa.string(), nullable=False),
        pa.field("mhc_class", pa.string(), nullable=False),
        pa.field("gene", pa.string(), nullable=False),
        pa.field("species", pa.string(), nullable=False),
        pa.field("species_category", pa.string(), nullable=False),
        pa.field("is_mutant", pa.bool_(), nullable=False),
        pa.field("groove1", pa.string(), nullable=False),
        pa.field("groove2", pa.string(), nullable=False),
        pa.field("stalk1", pa.string(), nullable=False),
        pa.field("stalk2", pa.string(), nullable=False),
        pa.field("binding_groove", pa.string(), nullable=False),
        pa.field("groove_surface", pa.string(), nullable=False),
        pa.field("aliases", pa.string(), nullable=False),
    ]
)

PROTEOMES_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("proteome_id", pa.string(), nullable=False),
        pa.field("protein_id", pa.string(), nullable=False),
        pa.field("species", pa.string(), nullable=False),
        pa.field("gene_id", pa.string(), nullable=False),
        pa.field("gene_name", pa.string(), nullable=False),
        pa.field("sequence", pa.string(), nullable=False),
        pa.field("sequence_length", pa.int32(), nullable=False),
        pa.field("subcellular_localization", pa.string(), nullable=False),
        pa.field("primary_subcellular_localization", pa.string(), nullable=False),
    ]
)

OBSERVATIONS_SCHEMA: pa.Schema = pa.schema(
    [
        # Identity, modality & provenance
        pa.field("observation_id", pa.string(), nullable=False),
        pa.field("modality", pa.string(), nullable=False),
        pa.field("endpoint", pa.string(), nullable=False),
        pa.field("study_id", pa.string(), nullable=False),
        pa.field("dataset_id", pa.string(), nullable=False),
        pa.field("pmid", pa.int64(), nullable=True),
        pa.field("reference_year", pa.int32(), nullable=True),
        pa.field("benchmark_partition", pa.string(), nullable=False),
        pa.field("external_overlap_flags", pa.list_(pa.string()), nullable=False),
        pa.field("run_group_id", pa.string(), nullable=False),
        pa.field("source_record_id", pa.string(), nullable=False),
        # Splits & embargo
        pa.field("split", pa.string(), nullable=False),
        pa.field("unseen_study_val", pa.bool_(), nullable=False),
        # Peptide, PTM, flanks, protein & RNA expression join keys
        pa.field("peptide", pa.string(), nullable=False),
        pa.field("wt_peptide", pa.string(), nullable=False),
        pa.field("peptide_proforma", pa.string(), nullable=False),
        pa.field("peptide_modifications", pa.string(), nullable=False),
        pa.field("has_ptm", pa.bool_(), nullable=True),
        pa.field("source_n", pa.string(), nullable=False),
        pa.field("source_c", pa.string(), nullable=False),
        pa.field("n_terminus", pa.bool_(), nullable=True),
        pa.field("c_terminus", pa.bool_(), nullable=True),
        pa.field("proteome_id", pa.string(), nullable=False),
        pa.field("source_protein", pa.string(), nullable=False),
        pa.field("gene_id", pa.string(), nullable=False),
        pa.field("gene_name", pa.string(), nullable=False),
        pa.field("line_key", pa.string(), nullable=False),
        pa.field("parent_line_key", pa.string(), nullable=False),
        pa.field("source_log2_tpm", pa.float32(), nullable=True),
        # Pre-resolved MHC foreign keys
        pa.field("mhc_ids", pa.list_(pa.int32()), nullable=False),
        pa.field("mhc_class", pa.string(), nullable=False),
        pa.field("mhc_resolution_status", pa.string(), nullable=False),
        # Measurement value, censoring & MS physics
        pa.field("value", pa.float64(), nullable=True),
        pa.field("qualifier", pa.string(), nullable=False),
        pa.field("unit", pa.string(), nullable=False),
        pa.field("value_status", pa.string(), nullable=False),
        pa.field("is_below_lod", pa.bool_(), nullable=False),
        pa.field("lod_value", pa.float64(), nullable=True),
        pa.field("precursor_charge", pa.int16(), nullable=True),
        # Species context
        pa.field("species_apc", pa.string(), nullable=False),
        pa.field("species_mhc", pa.string(), nullable=False),
        pa.field("species_antigen", pa.string(), nullable=False),
        # Assay method & physical covariates (#1615, #1724)
        pa.field("assay_preparation", pa.string(), nullable=False),
        pa.field("assay_mechanism", pa.string(), nullable=False),
        pa.field("assay_detector", pa.string(), nullable=False),
        pa.field("delivery_mode", pa.string(), nullable=False),
        pa.field("temperature_c", pa.float32(), nullable=True),
        pa.field("ph", pa.float32(), nullable=True),
        pa.field("incubation_time_min", pa.float32(), nullable=True),
        pa.field("unit_review_status", pa.string(), nullable=False),
        # 10-axis MS protocol (#1724, #1727)
        pa.field("ms_acquisition_scheme", pa.string(), nullable=False),
        pa.field("ms_analyzer_family", pa.string(), nullable=False),
        pa.field("ms_ion_mobility", pa.string(), nullable=False),
        pa.field("ms_fragmentation_mode", pa.string(), nullable=False),
        pa.field("ms_alkylation_state", pa.string(), nullable=False),
        pa.field("ms_labeling_chemistry", pa.string(), nullable=False),
        pa.field("ms_prep_protocol", pa.string(), nullable=False),
        pa.field("ms_search_mode", pa.string(), nullable=False),
        pa.field("ms_rescoring_method", pa.string(), nullable=False),
        pa.field("ms_id_evidence", pa.string(), nullable=False),
        pa.field("digestion_enzyme", pa.string(), nullable=False),
        # APC & perturbation machinery (#1724)
        pa.field("processing_pathway", pa.string(), nullable=False),
        pa.field("active_machinery", pa.string(), nullable=False),
        pa.field("absent_machinery", pa.string(), nullable=False),
        pa.field("cytokines", pa.string(), nullable=False),
        pa.field("cell_line_name", pa.string(), nullable=False),
        pa.field("perturbation_target", pa.string(), nullable=False),
        pa.field("perturbation_mode", pa.string(), nullable=False),
        # T-cell / TCR / innate receptor covariates (#1722, #1724, #1616)
        pa.field("coreceptor", pa.string(), nullable=False),
        pa.field("receptor_gene", pa.string(), nullable=False),
        pa.field("tcell_assay_family", pa.string(), nullable=False),
        pa.field("in_vivo_exposure", pa.string(), nullable=False),
        pa.field("apc_context", pa.string(), nullable=False),
        pa.field("antigen_origin", pa.string(), nullable=False),
        pa.field("effector_tcr_name", pa.string(), nullable=False),
        pa.field("tcr_alpha", pa.string(), nullable=False),
        pa.field("tcr_beta", pa.string(), nullable=False),
        pa.field("host_mhc_genotype", pa.string(), nullable=False),
    ]
)

CONTRASTS_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("contrast_id", pa.string(), nullable=False),
        pa.field("contrast_type", pa.string(), nullable=False),
        pa.field("obs_id_a", pa.string(), nullable=False),
        pa.field("obs_id_b", pa.string(), nullable=False),
        pa.field("peptide", pa.string(), nullable=False),
        pa.field("mhc_ids", pa.list_(pa.int32()), nullable=False),
        pa.field("dataset_id", pa.string(), nullable=False),
        pa.field("study_id", pa.string(), nullable=False),
        pa.field("pmid", pa.int64(), nullable=True),
        pa.field("reference_year", pa.int32(), nullable=True),
        pa.field("sample_group_id", pa.string(), nullable=False),
        pa.field("perturbation_target", pa.string(), nullable=False),
        pa.field("condition_a", pa.string(), nullable=False),
        pa.field("condition_b", pa.string(), nullable=False),
        pa.field("value_a", pa.float64(), nullable=True),
        pa.field("value_b", pa.float64(), nullable=True),
        pa.field("delta_value", pa.float32(), nullable=True),
        pa.field("delta_unit", pa.string(), nullable=False),
        pa.field("fc_censor_status", pa.string(), nullable=False),
        pa.field("target_log2_fc", pa.float32(), nullable=True),
        pa.field("source_n", pa.string(), nullable=False),
        pa.field("source_c", pa.string(), nullable=False),
        pa.field("n_terminus", pa.bool_(), nullable=True),
        pa.field("c_terminus", pa.bool_(), nullable=True),
        pa.field("split", pa.string(), nullable=False),
        # Complete 10-axis MS protocol columns on every contrast (#1727 item 3)
        pa.field("ms_acquisition_scheme", pa.string(), nullable=False),
        pa.field("ms_analyzer_family", pa.string(), nullable=False),
        pa.field("ms_ion_mobility", pa.string(), nullable=False),
        pa.field("ms_fragmentation_mode", pa.string(), nullable=False),
        pa.field("ms_alkylation_state", pa.string(), nullable=False),
        pa.field("ms_labeling_chemistry", pa.string(), nullable=False),
        pa.field("ms_prep_protocol", pa.string(), nullable=False),
        pa.field("ms_search_mode", pa.string(), nullable=False),
        pa.field("ms_rescoring_method", pa.string(), nullable=False),
        pa.field("ms_id_evidence", pa.string(), nullable=False),
    ]
)

_NONCLASSICAL_GENES: frozenset[str] = frozenset(
    {
        "E",
        "F",
        "G",
        "H2-M3",
        "M3",
        "QA1",
        "QA2",
        "Q1",
        "Q2",
        "Q4",
        "Q7",
        "Q9",
        "T10",
        "T22",
        "T23",
        "H2-T23",
        "MR1",
        "CD1A",
        "CD1B",
        "CD1C",
        "CD1D",
        "CD1E",
        "UL18",
    }
)

_YEAST_DISPLAY_DATASETS: frozenset[str] = frozenset(
    {
        "holec_2025_sct_class1_yeast",
        "huisman_2022_pathogen_scmhc2",
        "huisman_2023_peptide_display_mhc2",
        "rappazzo_2020_scmhc2_yeast",
    }
)

_SYNTHETIC_NO_RNA_POOLS: frozenset[str] = frozenset(
    {
        "surequant_internal_standard_transition",
        "synthetic_ms_library",
        "synthetic_peptide_standard",
    }
)

_YEAR_RE = re.compile(r"(?:^|[^0-9])(19[7-9][0-9]|20[0-3][0-9])(?:[^0-9]|$)")
_CHAIN_TOKEN_RE = re.compile(
    r"^(?P<prefix>[A-Za-z0-9]+)-(?P<gene>(?:DP|DQ|DR|DM|DO|IA|IE|Aa|Ab1|Ab|Ea|Eb1|Eb|EA|EB|AA|AB)[A-Za-z0-9]*)\*(?P<rest>.+)$"
)
_NO_DICT_OBS_COLS: frozenset[str] = frozenset(
    {"observation_id", "source_record_id", "peptide", "wt_peptide", "source_n", "source_c"}
)


def _pkg_version(name: str) -> str:
    if name == "hitlist":
        from .version import __version__

        return __version__
    try:
        return version(name)
    except PackageNotFoundError:
        return "unknown"


def installed_mhcseqs_catalog_metadata(data_dir: Path | str | None = None) -> dict[str, str | None]:
    """Return installed ``mhcseqs`` catalog version and ``mhc-full-seqs.csv`` SHA-256 (#1738)."""
    cat_version: str | None = None
    full_seqs_sha256: str | None = None
    try:
        if data_dir is not None:
            base = Path(data_dir)
        else:
            import mhcseqs

            base = Path(mhcseqs.default_data_dir())
        manifest_path = base / "mhc-catalog-manifest.json"
        if manifest_path.is_file():
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                v = raw.get("version")
                if isinstance(v, str) and v.strip():
                    cat_version = v.strip()
                files = raw.get("files")
                if isinstance(files, dict):
                    full_meta = files.get("mhc-full-seqs.csv")
                    if isinstance(full_meta, dict):
                        s = full_meta.get("sha256")
                        if isinstance(s, str) and s.strip():
                            full_seqs_sha256 = s.strip()
    except Exception:
        pass
    return {
        "mhcseqs_catalog_version": cat_version,
        "mhc_full_seqs_sha256": full_seqs_sha256,
    }


def _file_digest(path: Path) -> dict[str, Any]:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return {"sha256": h.hexdigest(), "size_bytes": path.stat().st_size}


def _atomic_write_arrow_table(table: pa.Table, path: Path) -> None:
    """Atomically write an exact-schema PyArrow table to zstd Parquet."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    try:
        pq.write_table(table, partial, compression="zstd", compression_level=1)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def _clean_str(val: object) -> str:
    if val is None:
        return ""
    if isinstance(val, float) and math.isnan(val):
        return ""
    if val is pd.NA:
        return ""
    s = str(val).strip()
    if s.lower() in {"nan", "none", "<na>", "null"}:
        return ""
    return s


def _clean_enum_str(val: object) -> str:
    """Clean a categorical string while preserving explicit ``"none"`` enum values (#1851)."""
    if val is None or val is pd.NA:
        return ""
    if isinstance(val, float) and math.isnan(val):
        return ""
    s = str(val).strip()
    if s.lower() in {"nan", "<na>", "null"}:
        return ""
    return s


_PMID_INT_RE = re.compile(r"^[0-9]+$")
_PMID_INT_FLOAT_RE = re.compile(r"^[0-9]+\.0+$")
_MAX_EXACT_FLOAT_INT: int = 1 << 53


def parse_pmid(val: object) -> int | None:
    """Parse an exact positive integer PubMed ID (#1757).

    Distinguishes absence (``None``, ``pd.NA``, ``NaN``, blank/null tokens -> ``None``)
    from malformed identifiers (booleans, fractional floats/strings like ``5.6``,
    zero/negative numbers, or non-numeric text -> ``ValueError``) so a bad token can
    never silently round into a different publication ID.
    """
    if val is None or val is pd.NA:
        return None
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f"Invalid PMID value (boolean not allowed): {val!r}")
    if isinstance(val, (int, np.integer)):
        iv = int(val)
        if iv <= 0:
            raise ValueError(f"Invalid PMID value (must be positive): {val!r}")
        return iv
    if isinstance(val, (float, np.floating)):
        f = float(val)
        if math.isnan(f):
            return None
        if math.isinf(f) or not f.is_integer() or f <= 0 or f > _MAX_EXACT_FLOAT_INT:
            raise ValueError(f"Invalid PMID value (non-integral or out of range): {val!r}")
        return int(f)
    s = _clean_str(val)
    if not s:
        return None
    if _PMID_INT_RE.match(s):
        iv = int(s)
    elif _PMID_INT_FLOAT_RE.match(s):
        iv = int(s.split(".", 1)[0])
    else:
        raise ValueError(f"Invalid PMID value: {val!r}")
    if iv <= 0:
        raise ValueError(f"Invalid PMID value (must be positive): {val!r}")
    return iv


def _opt_int(val: object) -> int | None:
    if val is None or val is pd.NA:
        return None
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        if math.isnan(float(val)) or math.isinf(float(val)):
            return None
        return round(float(val))
    s = _clean_str(val)
    if not s:
        return None
    try:
        f = float(s)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f)
    except ValueError:
        return None


def _opt_float(val: object) -> float | None:
    if val is None or val is pd.NA:
        return None
    if isinstance(val, bool):
        return float(val)
    if isinstance(val, (int, float, np.integer, np.floating)):
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    s = _clean_str(val)
    if not s:
        return None
    try:
        f = float(s)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except ValueError:
        return None


def _normalize_split_label(raw: object) -> str:
    tok = _clean_str(raw).lower()
    if tok in {"val", "validation", "dev"}:
        return "validation"
    if tok in {"train", "test"}:
        return tok
    if not tok:
        return "train"
    raise ValueError(f"Unknown split_partition {raw!r}")


def _extract_year_from_text(text: str) -> int | None:
    if not text:
        return None
    matches = _YEAR_RE.findall(text)
    if not matches:
        return None
    years = [int(y) for y in matches if 1970 <= int(y) <= 2030]
    return years[0] if years else None


def _normalize_species_clean(raw: object) -> str:
    text = _clean_str(raw)
    if not text:
        return ""
    norm = normalize_species(text)
    return norm if norm else text


# ── 10-axis MS protocol normalizers ────────────────────────────────────────


_DIA_ACQ_SCHEMES: frozenset[str] = frozenset(
    {
        "dia",
        "dia_pasef",
        "narrow_window_dia",
        "synchro_pasef",
        "slice_pasef",
        "gpf_dia",
        "plexdia",
    }
)


def _classify_single_acq_token(token: str) -> str:
    s = token.strip().lower()
    if not s or s == "unknown":
        return ""
    if "synchro-pasef" in s or "synchro_pasef" in s or "synchropasef" in s:
        return "synchro_pasef"
    if "slice-pasef" in s or "slice_pasef" in s or "slicepasef" in s:
        return "slice_pasef"
    if "dia-pasef" in s or "dia_pasef" in s or "diapasef" in s:
        return "dia_pasef"
    if "dda-pasef" in s or "dda_pasef" in s or "ddapasef" in s:
        return "dda_pasef"
    if "plexdia" in s or "plex-dia" in s or "plex_dia" in s:
        return "plexdia"
    if (
        "narrow-window dia" in s
        or "narrow_window_dia" in s
        or "narrow window dia" in s
        or re.search(r"\bndia\b", s)
    ):
        return "narrow_window_dia"
    if "gpf-dia" in s or "gpf_dia" in s or "gas-phase fractionation dia" in s:
        return "gpf_dia"
    if "boxcar" in s:
        return "boxcar"
    if "surequant" in s:
        return "surequant"
    if "tomahaq" in s:
        return "tomahaq"
    if "mrmhr" in s or "mrm-hr" in s or "mrm_hr" in s or re.search(r"\bprm\b", s):
        return "prm"
    if re.search(r"\b(?:mrm|srm)\b", s):
        return "mrm"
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
    """Normalize MS acquisition scheme, always preferring explicit *raw_acq* over *quant_method*."""
    s = _clean_str(raw_acq).lower()
    if s and s != "unknown":
        schemes: set[str] = set()
        for part in re.split(r"[;,]+", s):
            tok = _classify_single_acq_token(part)
            if tok:
                schemes.add(tok)
        if len(schemes) == 1:
            return next(iter(schemes))
        if len(schemes) > 1:
            return "mixed"

    qm = _clean_str(quant_method).lower()
    if not qm or qm == "unknown":
        return "unknown"
    if "synchro_pasef" in qm or "synchro-pasef" in qm or "synchropasef" in qm:
        return "synchro_pasef"
    if "slice_pasef" in qm or "slice-pasef" in qm or "slicepasef" in qm:
        return "slice_pasef"
    if "dia_pasef" in qm or "dia-pasef" in qm or "diapasef" in qm:
        return "dia_pasef"
    if "dda_pasef" in qm or "dda-pasef" in qm or "ddapasef" in qm:
        return "dda_pasef"
    if "plexdia" in qm or "plex_dia" in qm or "plex-dia" in qm:
        return "plexdia"
    if "narrow_window_dia" in qm or "ndia" in qm:
        return "narrow_window_dia"
    if "gpf_dia" in qm or "gpf-dia" in qm:
        return "gpf_dia"
    if "boxcar" in qm:
        return "boxcar"
    if "surequant" in qm:
        return "surequant"
    if "tomahaq" in qm:
        return "tomahaq"
    if "mrmhr" in qm or "prm" in qm:
        return "prm"
    if "mrm" in qm or "srm" in qm:
        return "mrm"
    has_dia_q = "dia_" in qm or "_dia" in qm or "swath" in qm
    has_dda_q = "dda_" in qm or "_dda" in qm
    if has_dia_q and has_dda_q:
        return "mixed"
    if has_dia_q:
        return "dia"
    if has_dda_q:
        return "dda"
    return "unknown"


def normalize_ms_analyzer_family(instrument: object, instrument_family: object = "") -> str:
    inst = _clean_str(instrument)
    if inst:
        classified = classify_instrument_family(inst)
        if classified != "unknown":
            return classified
    fam = _clean_str(instrument_family).lower()
    if fam and fam != "unknown":
        return fam
    return "unknown"


def normalize_ms_ion_mobility(raw_im: object, instrument: object = "", acq: object = "") -> str:
    im = _clean_enum_str(raw_im)
    if im and im.lower() != "unknown":
        low = im.lower()
        if "dtims" in low:
            return "dtims"
        if "twims" in low:
            return "twims"
        if "faims" in low:
            return "faims"
        if "tims" in low:
            return "tims"
        if low in {"none", "no", "absent"}:
            return "none"
    classified = classify_ion_mobility_mode(_clean_str(instrument), _clean_str(acq)).lower()
    if classified in {"tims", "faims", "twims", "dtims"}:
        return classified
    return "unknown"


def normalize_ms_fragmentation_mode(raw_frag: object) -> str:
    s = _clean_str(raw_frag).lower()
    if not s or s == "unknown":
        return "unknown"
    tokens: set[str] = set()
    for part in re.split(r"[;,/+&\s]+", s):
        p = part.strip()
        if not p:
            continue
        if p == "ethcd":
            tokens.add("ethcd")
        elif p in {"etci", "etcid"}:
            tokens.add("etcid")
        elif p == "excid":
            tokens.add("excid")
        elif p == "uvpd":
            tokens.add("uvpd")
        elif p == "ead":
            tokens.add("ead")
        elif p == "ecd":
            tokens.add("ecd")
        elif p == "hcd":
            tokens.add("hcd")
        elif p == "cid":
            tokens.add("cid")
        elif p == "etd":
            tokens.add("etd")
    if not tokens:
        return "unknown"
    if len(tokens) == 1:
        return next(iter(tokens))
    return "mixed"


def normalize_ms_alkylation_state(raw_alk: object, search_mods: object = "") -> str:
    """Normalize MS cysteine alkylation state (#1724, #1771).

    Preserves explicit ``"unalkylated"`` (and synonyms ``"unmodified"``,
    ``"no_alkylation"``) separately from ``"open_cysteinylation"``
    (explicit cysteinylation variable-mod search). Never fabricates
    ``"unalkylated"`` from missing/null tokens or bare ``search_modifications``
    without cysteine tokens.
    """
    alk = _clean_str(raw_alk).lower()
    if alk in {"alkylated", "open_cysteinylation", "unalkylated", "mixed"}:
        return alk
    if alk in {"unmodified", "no_alkylation"}:
        return "unalkylated"
    mods = _clean_str(search_mods)
    if mods:
        return classify_alkylation_state(mods)
    return "unknown"


def normalize_ms_labeling_chemistry(raw_label: object, quant_method: object = "") -> str:
    s = f"{_clean_str(raw_label)} {_clean_str(quant_method)}".lower()
    if not s.strip():
        return "unknown"
    has_tmtpro = "tmtpro" in s or "tmt-pro" in s or "tmt_pro" in s or "tmt16" in s or "tmt18" in s
    has_tmt = (not has_tmtpro) and ("tmt" in s or "hipmhc" in s or "tomahaq" in s)
    has_silac = "silac" in s
    has_itraq = "itraq" in s
    has_mtraq = "mtraq" in s or "plexdia" in s
    has_dimethyl = "dimethyl" in s
    has_tmpp = "tmpp" in s
    has_sulfo_nhs = "sulfo-nhs-acetate" in s or "sulfo_nhs_acetate" in s
    has_aqua = "aqua" in s or "surequant" in s or "isomhc" in s or "heavy" in s
    has_lf = "label-free" in s or "label_free" in s or "lfq" in s or "ms1_area" in s
    labeled_kinds = [
        lbl
        for lbl, present in (
            ("tmtpro", has_tmtpro),
            ("tmt", has_tmt),
            ("silac", has_silac),
            ("itraq", has_itraq),
            ("mtraq", has_mtraq),
            ("dimethyl", has_dimethyl),
            ("tmpp", has_tmpp),
            ("sulfo_nhs_acetate", has_sulfo_nhs),
            ("aqua", has_aqua),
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
    s = _clean_str(raw_prep).lower()
    pool = _clean_str(measured_pool).lower()
    if "mapp" in s or "proteasome" in pool:
        return "mapp"
    if "synthetic" in s or "synthetic" in pool:
        return "synthetic_library"
    if "enzymatic" in s or "digest" in s or "proteomics" in pool or "protein_inference" in pool:
        return "enzymatic_digest"
    if "mild_acid" in s:
        return "mild_acid_elution"
    if "secreted" in s or "shla" in s or "soluble_hla" in s or "plasma_ip" in s:
        return "secreted_mhc_ip"
    if "brp" in s or "basic_rp" in s or "high_ph" in s or "high-ph" in s:
        return "acid_elution_ip_brp_fractionated"
    if "scx" in s:
        return "acid_elution_ip_scx_fractionated"
    if "sequential_ip" in s or "serial_ip" in s:
        return "sequential_ip"
    if "low_input" in s or "micro_ip" in s or "96_well" in s:
        return "low_input_micro_ip"
    if "acid_elution" in s or "ip" in s:
        return "acid_elution_ip"
    return "unknown"


def normalize_ms_search_mode(
    raw_mode: object, search_engine: object = "", acq_scheme: object = ""
) -> str:
    m = _clean_str(raw_mode).lower()
    if m in {"direct_dia", "directdia", "library_free", "library-free", "diatracer"}:
        return "direct_dia"
    if m in {"database_search", "de_novo", "hybrid", "spectral_library", "targeted"}:
        return m
    se = _clean_str(search_engine).lower()
    if (
        "directdia" in se
        or "direct_dia" in se
        or "direct-dia" in se
        or "library-free" in se
        or "library_free" in se
        or "diatracer" in se
        or "msfragger-dia" in se
        or "msfragger_dia" in se
    ):
        return "direct_dia"
    if acq_scheme in {"prm", "mrm", "surequant", "tomahaq"} or "skyline" in se:
        return "targeted"
    if "dia-nn" in se or "diann" in se or "spectronaut" in se or acq_scheme in _DIA_ACQ_SCHEMES:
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
    raw_r = _clean_enum_str(raw_rescoring).lower()
    if raw_r and raw_r != "unknown":
        for tok in (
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
            "none",
        ):
            if tok in raw_r:
                return tok
    s = f"{_clean_str(search_engine)} {_clean_str(search_engine_family)}".lower()
    if not s.strip():
        return "unknown"
    if "tims2rescore" in s:
        return "tims2rescore"
    if "ms2rescore" in s:
        return "ms2rescore"
    if "oktoberfest" in s:
        return "oktoberfest"
    if "msbooster" in s:
        return "msbooster"
    if "inspire" in s:
        return "inspire"
    if "inferys" in s:
        return "inferys"
    if "iprophet" in s:
        return "iprophet"
    if "prosit" in s:
        return "prosit"
    if "mokapot" in s:
        return "mokapot"
    if "percolator" in s:
        return "percolator"
    fam = classify_search_engine_family(_clean_str(search_engine))
    if fam == "comet_percolator":
        return "percolator"
    if s.strip() != "unknown":
        return "none"
    return "unknown"


def normalize_ms_id_evidence(
    raw_ev: object,
    *,
    quant_ev: object = "",
    is_mbr: object = None,
    is_imputed: object = None,
    value_status: object = "",
) -> str:
    vs = _clean_str(value_status).lower()
    if vs in {"missing", "below_lod", "below_lloq", "zero_reported"}:
        return "unobserved"
    if is_imputed is True:
        return "imputed"
    if is_mbr is True:
        return "mbr_transfer"
    qe = _clean_str(quant_ev).lower()
    if qe in {
        "msms_direct",
        "mbr_transfer",
        "dia_library_match",
        "dia_direct_fragment",
        "targeted_transition",
        "imputed",
        "unobserved",
    }:
        return qe
    ev = _clean_str(raw_ev).lower()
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
    return "unknown"


# ── Class II cis/trans heterodimer expansion + mhcseqs catalog builder ─────


def _classify_chain_locus(token: str) -> tuple[str, str, str] | None:
    """Return ``(prefix, locus_family, chain_role)`` for an unpaired Class II chain token.

    ``chain_role`` is ``"alpha"`` or ``"beta"`` for polymorphic Class II heterodimer
    chains (DP, DQ, H2-IA/IE, non-human DQA/DQB/DPA/DPB). Returns ``None`` for
    already-paired tokens (containing ``"/"``) or non-Class-II tokens.
    """
    if "/" in token:
        return None
    m = _CHAIN_TOKEN_RE.match(token.strip())
    if not m:
        return None
    prefix = m.group("prefix")
    gene = m.group("gene")
    g_up = gene.upper()
    if g_up.startswith("DPA"):
        return (prefix, "DP", "alpha")
    if g_up.startswith("DPB"):
        return (prefix, "DP", "beta")
    if g_up.startswith("DQA"):
        return (prefix, "DQ", "alpha")
    if g_up.startswith("DQB"):
        return (prefix, "DQ", "beta")
    if g_up in {"AA", "IA"} or g_up.startswith("IAA"):
        return (prefix, "IA", "alpha")
    if g_up in {"AB", "AB1"} or g_up.startswith("IAB"):
        return (prefix, "IA", "beta")
    if g_up in {"EA", "IEA"}:
        return (prefix, "IE", "alpha")
    if g_up in {"EB", "EB1", "IEB"}:
        return (prefix, "IE", "beta")
    return None


def expand_allele_set_tokens(raw_allele_set: str) -> list[str]:
    """Expand a semicolon-delimited ``mhc_allele_set`` into candidate MHC molecule tokens.

    Explicit heterodimer pairs (e.g. ``HLA-DPA1*01:03/DPB1*04:01``) are kept verbatim.
    When a multi-allelic Class II donor lists unpaired polymorphic alpha and beta
    chains of the same locus family together (e.g. ``HLA-DPA1*01:03;HLA-DPB1*04:01``),
    this forms the cis/trans Cartesian heterodimer pairs so ``mhcseqs`` can resolve
    every candidate Class II molecule without dropping DP/DQ donors (#1724).
    """
    tokens = parse_allele_set(raw_allele_set)
    if not tokens:
        return []
    alphas: dict[tuple[str, str], list[str]] = defaultdict(list)
    betas: dict[tuple[str, str], list[str]] = defaultdict(list)
    other: list[str] = []
    for tok in tokens:
        info = _classify_chain_locus(tok)
        if info is None:
            other.append(tok)
        else:
            prefix, family, role = info
            if role == "alpha":
                alphas[(prefix, family)].append(tok)
            else:
                betas[(prefix, family)].append(tok)

    expanded: list[str] = list(other)
    all_keys = sorted(set(alphas) | set(betas))
    for key in all_keys:
        a_list = alphas.get(key, [])
        b_list = betas.get(key, [])
        if a_list and b_list:
            for a_tok in a_list:
                for b_tok in b_list:
                    # Normalize "HLA-DPA1*01:03/HLA-DPB1*04:01" cleanly for mhcseqs
                    expanded.append(f"{a_tok}/{b_tok}")
        else:
            expanded.extend(a_list)
            expanded.extend(b_list)
    # Deduplicate preserving order
    seen: set[str] = set()
    out: list[str] = []
    for tok in expanded:
        if tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


def _infer_catalog_mhc_class(rec: Any, gene: str) -> str:
    raw_cls = _clean_str(getattr(rec, "mhc_class", ""))
    g_up = gene.upper()
    allele_up = _clean_str(getattr(rec, "allele", "")).upper()
    if raw_cls == "II":
        return "II"
    if g_up in _NONCLASSICAL_GENES or any(
        allele_up.startswith(pfx)
        for pfx in ("HLA-E", "HLA-F", "HLA-G", "H2-QA", "H2-T23", "H2-M3", "MAMU-E", "MAMU-AG")
    ):
        return "nonclassical"
    return "I" if raw_cls in {"I", ""} else raw_cls


class MhcCatalogBuilder:
    """Resolve and deduplicate MHC alleles once via ``mhcseqs >= 2.63.0`` (#1724)."""

    def __init__(self, catalog: Any | None = None) -> None:
        if catalog is None:
            import mhcseqs

            catalog = mhcseqs.load_catalog()
        self._catalog = catalog
        self._token_cache: dict[str, str | None] = {}
        self._records: dict[str, dict[str, Any]] = {}
        self._aliases: dict[str, set[str]] = defaultdict(set)
        self._canonical_to_id: dict[str, int] = {}
        self._finalized: bool = False

    def _resolve_single_token(self, raw_token: str) -> str | None:
        tok = raw_token.strip()
        if not tok:
            return None
        if tok in self._token_cache:
            canonical = self._token_cache[tok]
            if canonical is not None:
                self._aliases[canonical].add(tok)
            return canonical

        rec = None
        try:
            rec = self._catalog.resolve_ectodomain(tok, stalk_fallback=True, allow_default_dra=True)
        except TypeError:
            try:
                rec = self._catalog.resolve_ectodomain(tok)
            except Exception:
                rec = None
        except Exception:
            rec = None

        if rec is None or not (
            _clean_str(getattr(rec, "groove1", "")) or _clean_str(getattr(rec, "groove2", ""))
        ):
            self._token_cache[tok] = None
            return None

        base_allele = _clean_str(getattr(rec, "allele", "")) or tok
        mutations = tuple(getattr(rec, "mutations", ()) or ())
        if mutations:
            canonical = f"{base_allele} {' '.join(mutations)} mutant"
            is_mutant = True
        else:
            canonical = base_allele
            is_mutant = "mutant" in tok.lower()

        if canonical not in self._records:
            alpha_entry = getattr(rec, "alpha_entry", None)
            beta_entry = getattr(rec, "beta_entry", None)
            a_gene = _clean_str(getattr(alpha_entry, "gene", ""))
            b_gene = _clean_str(getattr(beta_entry, "gene", ""))
            if a_gene and b_gene:
                gene = f"{a_gene}/{b_gene}"
            else:
                gene = a_gene or b_gene

            bg = ""
            gs = ""
            try:
                bg = _clean_str(self._catalog.pseudoseq(tok, "binding_groove"))
            except Exception:
                bg = ""
            try:
                gs = _clean_str(self._catalog.pseudoseq(tok, "groove_surface"))
            except Exception:
                gs = ""

            self._records[canonical] = {
                "canonical_allele": canonical,
                "mhc_class": _infer_catalog_mhc_class(rec, gene),
                "gene": gene,
                "species": _normalize_species_clean(getattr(rec, "species", "")),
                "species_category": _clean_str(getattr(rec, "species_category", "")),
                "is_mutant": bool(is_mutant),
                "groove1": _clean_str(getattr(rec, "groove1", "")),
                "groove2": _clean_str(getattr(rec, "groove2", "")),
                "stalk1": _clean_str(getattr(rec, "stalk1", "")),
                "stalk2": _clean_str(getattr(rec, "stalk2", "")),
                "binding_groove": bg,
                "groove_surface": gs,
            }

        self._aliases[canonical].add(tok)
        self._token_cache[tok] = canonical
        return canonical

    def register_allele_sets(self, allele_sets: Iterable[str]) -> None:
        """Pre-resolve all unique ``mhc_allele_set`` strings in Pass 1."""
        for raw in allele_sets:
            s = _clean_str(raw)
            if not s:
                continue
            for tok in expand_allele_set_tokens(s):
                self._resolve_single_token(tok)

    def finalize_table(self) -> pa.Table:
        """Assign deterministic ``int32`` ``mhc_id``s sorted by ``canonical_allele``."""
        ordered = sorted(self._records.keys())
        self._canonical_to_id = {canon: idx for idx, canon in enumerate(ordered)}
        self._finalized = True

        if not ordered:
            return pa.Table.from_pydict(
                {field.name: pa.array([], type=field.type) for field in MHC_CATALOG_SCHEMA},
                schema=MHC_CATALOG_SCHEMA,
            )

        cols: dict[str, list[Any]] = {field.name: [] for field in MHC_CATALOG_SCHEMA}
        for idx, canon in enumerate(ordered):
            rec = self._records[canon]
            aliases = sorted(a for a in self._aliases.get(canon, set()) if a and a != canon)
            cols["mhc_id"].append(idx)
            cols["canonical_allele"].append(canon)
            cols["mhc_class"].append(rec["mhc_class"])
            cols["gene"].append(rec["gene"])
            cols["species"].append(rec["species"])
            cols["species_category"].append(rec["species_category"])
            cols["is_mutant"].append(bool(rec["is_mutant"]))
            cols["groove1"].append(rec["groove1"])
            cols["groove2"].append(rec["groove2"])
            cols["stalk1"].append(rec["stalk1"])
            cols["stalk2"].append(rec["stalk2"])
            cols["binding_groove"].append(rec["binding_groove"])
            cols["groove_surface"].append(rec["groove_surface"])
            cols["aliases"].append(";".join(aliases))

        arrays = [pa.array(cols[field.name], type=field.type) for field in MHC_CATALOG_SCHEMA]
        return pa.Table.from_arrays(arrays, schema=MHC_CATALOG_SCHEMA)

    def resolve_allele_set(
        self,
        raw_allele_set: str,
        *,
        is_untyped_modality: bool = False,
        is_cell_line_inferred: bool = False,
    ) -> tuple[list[int], str, str]:
        """Map one ``mhc_allele_set`` string to ``(mhc_ids, resolution_status, mhc_class)``."""
        if not self._finalized:
            raise RuntimeError("Call finalize_table() before resolving allele sets to mhc_ids.")
        s = _clean_str(raw_allele_set)
        if not s:
            return ([], "untyped_mhc", "")
        tokens = expand_allele_set_tokens(s)
        if not tokens:
            return ([], "untyped_mhc", "")
        resolved_ids: set[int] = set()
        classes: set[str] = set()
        n_unresolved = 0
        for tok in tokens:
            canon = self._token_cache.get(tok)
            if canon is None:
                n_unresolved += 1
            else:
                mid = self._canonical_to_id[canon]
                resolved_ids.add(mid)
                classes.add(self._records[canon]["mhc_class"])
        sorted_ids = sorted(resolved_ids)
        inferred_cls = (
            next(iter(classes))
            if len(classes) == 1
            else ("nonclassical" if "nonclassical" in classes and "II" not in classes else "")
        )
        if not sorted_ids:
            status = "untyped_mhc" if is_untyped_modality else "unresolved_excluded"
            return ([], status, "")
        if is_cell_line_inferred:
            return (sorted_ids, "cell_line_inferred", inferred_cls)
        if n_unresolved > 0:
            return (sorted_ids, "partially_resolved", inferred_cls)
        return (sorted_ids, "resolved", inferred_cls)


# ── Fast Lookup Builders (Reference Year, Line Expression, Samples, Overlaps) ─


def _build_reference_year_map(
    corpus_dir: Path,
    raw_dataset_dir: Path | None = None,
) -> dict[int, int]:
    """Compile a ``pmid -> reference_year`` lookup from raw & curated sources (#1716)."""
    pmid_to_year: dict[int, int] = {}

    def _ingest_parquet_years(path: Path, pmid_col: str = "pmid") -> None:
        if not path.is_file():
            return
        avail = set(pq.read_schema(path).names)
        if pmid_col not in avail or "reference_year" not in avail:
            return
        df = pd.read_parquet(path, columns=[pmid_col, "reference_year"]).dropna()
        if df.empty:
            return
        pmids = pd.to_numeric(df[pmid_col], errors="coerce")
        years = pd.to_numeric(df["reference_year"], errors="coerce")
        valid = pmids.notna() & years.notna()
        for p, y in zip(pmids[valid].astype(int), years[valid].astype(int), strict=False):
            if 1970 <= y <= 2030 and p not in pmid_to_year:
                pmid_to_year[p] = y

    if raw_dataset_dir is not None:
        for fname in (
            "binding.parquet",
            "mhc_ligand_ms_observations.parquet",
            "observations.parquet",
        ):
            _ingest_parquet_years(raw_dataset_dir / fname)
    for fname in ("binding_affinity.parquet", "pmhc_stability.parquet", "ms_presentation.parquet"):
        _ingest_parquet_years(corpus_dir / fname)

    # Extract verified years from declarative curation YAMLs
    data_root = Path(__file__).parent / "data"
    for yaml_name in (
        "binding_sources.yaml",
        "tcell_sources.yaml",
        "processing_assays.yaml",
        "quantitative_ms.yaml",
    ):
        yp = data_root / yaml_name
        if not yp.is_file():
            continue
        doc = load_curation_yaml(yp) or {}
        entries: list[dict[str, Any]] = []
        if isinstance(doc, dict):
            for key in ("studies", "sources", "datasets"):
                val = doc.get(key)
                if isinstance(val, list):
                    entries.extend(x for x in val if isinstance(x, dict))
                elif isinstance(val, dict):
                    entries.extend(x for x in val.values() if isinstance(x, dict))
        for item in entries:
            pmid = parse_pmid(item.get("pmid"))
            if pmid is None or pmid in pmid_to_year:
                continue
            yr = _opt_int(item.get("reference_year"))
            if yr is None:
                yr = _extract_year_from_text(_clean_str(item.get("study_label")))
            if yr is None:
                yr = _extract_year_from_text(_clean_str(item.get("dataset_id")))
            if yr is not None and 1970 <= yr <= 2030:
                pmid_to_year[pmid] = yr

    return pmid_to_year


class _LineExpressionLookup:
    """Compact vectorized ``(line_key, gene_id|gene_name) -> log2_tpm`` lookup (#1727)."""

    def __init__(self, expr_path: Path | None) -> None:
        self.ready: bool = False
        self._lk_idx: pd.Index = pd.Index([], dtype="string")
        self._gid_idx: pd.Index = pd.Index([], dtype="string")
        self._gname_idx: pd.Index = pd.Index([], dtype="string")
        self._gid_keys: np.ndarray = np.empty(0, dtype=np.uint64)
        self._gid_vals: np.ndarray = np.empty(0, dtype=np.float32)
        self._gname_keys: np.ndarray = np.empty(0, dtype=np.uint64)
        self._gname_vals: np.ndarray = np.empty(0, dtype=np.float32)

        if expr_path is None or not expr_path.is_file():
            return
        avail = set(pq.read_schema(expr_path).names)
        if "line_key" not in avail or "log2_tpm" not in avail:
            return
        read_cols = [
            c for c in ("line_key", "granularity", "gene_id", "gene_name", "log2_tpm") if c in avail
        ]
        df = pd.read_parquet(expr_path, columns=read_cols)
        if df.empty:
            return
        if "granularity" in df.columns:
            gene_mask = df["granularity"].astype("string").fillna("gene").eq("gene")
            if gene_mask.any():
                df = df.loc[gene_mask]
        vals = pd.to_numeric(df["log2_tpm"], errors="coerce")
        df = df.loc[vals.notna()].copy()
        if df.empty:
            return
        df["log2_tpm"] = vals.loc[df.index].astype(np.float32)
        df["line_key"] = df["line_key"].astype("string").fillna("").str.strip()
        df = df.loc[df["line_key"].ne("")]
        if df.empty:
            return

        self._lk_idx = pd.Index(df["line_key"].unique(), dtype="string")
        lk_codes = self._lk_idx.get_indexer(pd.Index(df["line_key"]))

        if "gene_id" in df.columns:
            gids = df["gene_id"].astype("string").fillna("").str.strip()
            has_gid = gids.ne("")
            if has_gid.any():
                sub_lk = lk_codes[has_gid.to_numpy()]
                sub_gid_s = gids.loc[has_gid]
                self._gid_idx = pd.Index(sub_gid_s.unique(), dtype="string")
                sub_gc = self._gid_idx.get_indexer(pd.Index(sub_gid_s))
                packed = (sub_lk.astype(np.uint64) << np.uint64(32)) | sub_gc.astype(np.uint64)
                agg = (
                    pd.DataFrame(
                        {"k": packed, "v": df.loc[has_gid, "log2_tpm"].to_numpy(dtype=np.float32)}
                    )
                    .groupby("k", sort=True)["v"]
                    .median()
                )
                self._gid_keys = agg.index.to_numpy(dtype=np.uint64)
                self._gid_vals = agg.to_numpy(dtype=np.float32)

        if "gene_name" in df.columns:
            gnames = df["gene_name"].astype("string").fillna("").str.strip()
            has_gn = gnames.ne("")
            if has_gn.any():
                sub_lk = lk_codes[has_gn.to_numpy()]
                sub_gn_s = gnames.loc[has_gn]
                self._gname_idx = pd.Index(sub_gn_s.unique(), dtype="string")
                sub_nc = self._gname_idx.get_indexer(pd.Index(sub_gn_s))
                packed = (sub_lk.astype(np.uint64) << np.uint64(32)) | sub_nc.astype(np.uint64)
                agg = (
                    pd.DataFrame(
                        {"k": packed, "v": df.loc[has_gn, "log2_tpm"].to_numpy(dtype=np.float32)}
                    )
                    .groupby("k", sort=True)["v"]
                    .median()
                )
                self._gname_keys = agg.index.to_numpy(dtype=np.uint64)
                self._gname_vals = agg.to_numpy(dtype=np.float32)

        self.ready = (len(self._gid_keys) > 0) or (len(self._gname_keys) > 0)

    def _lookup_pair(
        self,
        lks: pd.Series,
        targets: pd.Series,
        target_idx: pd.Index,
        keys_sorted: np.ndarray,
        vals: np.ndarray,
    ) -> np.ndarray:
        n = len(lks)
        out = np.full(n, np.nan, dtype=np.float32)
        if len(keys_sorted) == 0 or n == 0:
            return out
        lc = self._lk_idx.get_indexer(pd.Index(lks))
        tc = target_idx.get_indexer(pd.Index(targets))
        both = (lc >= 0) & (tc >= 0)
        if not both.any():
            return out
        packed = (lc[both].astype(np.uint64) << np.uint64(32)) | tc[both].astype(np.uint64)
        pos = np.searchsorted(keys_sorted, packed)
        in_bounds = pos < len(keys_sorted)
        safe = np.where(in_bounds, pos, 0)
        matched = in_bounds & (keys_sorted[safe] == packed)
        if matched.any():
            idx_both = np.flatnonzero(both)
            out[idx_both[matched]] = vals[safe[matched]]
        return out

    def lookup(
        self,
        line_keys: pd.Series,
        parent_line_keys: pd.Series,
        gene_ids: pd.Series,
        gene_names: pd.Series,
        *,
        disallowed_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Resolve ``source_log2_tpm`` with priority:
        ``(line_key, gene_id) -> (parent_line_key, gene_id) -> (line_key, gene_name)``.
        """
        n = len(line_keys)
        out = np.full(n, np.nan, dtype=np.float32)
        if not self.ready or n == 0:
            return out
        lk = line_keys.astype("string").fillna("").str.strip()
        plk = parent_line_keys.astype("string").fillna("").str.strip()
        gid = gene_ids.astype("string").fillna("").str.strip()
        gn = gene_names.astype("string").fillna("").str.strip()

        v1 = self._lookup_pair(lk, gid, self._gid_idx, self._gid_keys, self._gid_vals)
        out = v1
        missing = np.isnan(out)
        if missing.any() and len(self._gid_keys) > 0:
            v2 = self._lookup_pair(plk, gid, self._gid_idx, self._gid_keys, self._gid_vals)
            out = np.where(missing, v2, out)
            missing = np.isnan(out)
        if missing.any() and len(self._gname_keys) > 0:
            v3 = self._lookup_pair(lk, gn, self._gname_idx, self._gname_keys, self._gname_vals)
            out = np.where(missing, v3, out)
        if disallowed_mask is not None and disallowed_mask.any():
            out = np.where(disallowed_mask, np.nan, out).astype(np.float32)
        return out


class _ExternalOverlapIndex:
    """Fast peptide overlap sets for external predictor training benchmarks (#1716)."""

    def __init__(self, corpus_dir: Path) -> None:
        self.benchmark_peptides: dict[str, frozenset[str]] = {}
        sets: dict[str, set[str]] = defaultdict(set)

        for fname in ("binding_affinity.parquet", "pmhc_stability.parquet"):
            path = corpus_dir / fname
            if not path.is_file():
                continue
            avail = set(pq.read_schema(path).names)
            cols = [
                c for c in ("peptide", "benchmark_partition", "measurement_source") if c in avail
            ]
            if "peptide" not in cols:
                continue
            df = pd.read_parquet(path, columns=cols)
            peps = df["peptide"].astype("string").fillna("").str.strip().str.upper()
            bp = (
                df["benchmark_partition"].astype("string").fillna("").str.strip().str.lower()
                if "benchmark_partition" in df.columns
                else pd.Series("", index=df.index, dtype="string")
            )
            ms = (
                df["measurement_source"].astype("string").fillna("").str.strip().str.lower()
                if "measurement_source" in df.columns
                else pd.Series("", index=df.index, dtype="string")
            )
            for tag, mask in (
                ("kim2014", bp.str.contains("kim", na=False) | ms.eq("kim2014")),
                (
                    "netmhcstabpan_1.0",
                    bp.str.contains("netmhcstabpan", na=False) | ms.eq("netmhcstabpan"),
                ),
            ):
                if mask.any():
                    sets[tag].update(p for p in peps.loc[mask].tolist() if p)

        pa_path = corpus_dir / "processing_assays.parquet"
        if pa_path.is_file():
            avail = set(pq.read_schema(pa_path).names)
            if {"dataset_id", "peptide"} <= avail:
                df = pd.read_parquet(pa_path, columns=["dataset_id", "peptide"])
                ds = df["dataset_id"].astype("string").fillna("")
                peps = df["peptide"].astype("string").fillna("").str.strip().str.upper()
                for tag, ds_id in (
                    ("deeptap_2023", "deeptap_2023_tap_classification"),
                    ("peters_2003", "peters_2003_tap_affinity"),
                ):
                    m = ds.eq(ds_id)
                    if m.any():
                        sets[tag].update(p for p in peps.loc[m].tolist() if p)

        self.benchmark_peptides = {k: frozenset(v) for k, v in sets.items() if v}

    def flags_for_peptides(
        self, peptides: pd.Series, own_partitions: Sequence[str] | None = None
    ) -> list[list[str]]:
        n = len(peptides)
        if n == 0:
            return []
        flags: list[list[str]] = [[] for _ in range(n)]
        if own_partitions is not None:
            for i, bp in enumerate(own_partitions):
                if bp:
                    flags[i].append(bp)
        if not self.benchmark_peptides:
            return flags
        peps_u = peptides.astype("string").fillna("").str.strip().str.upper()
        for tag, pep_set in sorted(self.benchmark_peptides.items()):
            hits = peps_u.isin(pep_set).to_numpy(dtype=bool)
            if hits.any():
                ov_tag = f"overlap:{tag}"
                for idx in np.flatnonzero(hits):
                    if tag not in flags[idx]:
                        flags[idx].append(ov_tag)
        return flags


def _build_sample_covariate_tables(
    samples_df: pd.DataFrame,
) -> tuple[dict[str, dict[str, str]], dict[int, dict[str, str]]]:
    """Pre-compute canonical 10-axis MS, species, APC & RNA covariates per sample_id and PMID."""
    by_sid: dict[str, dict[str, str]] = {}
    by_pmid_rows: dict[int, list[dict[str, str]]] = defaultdict(list)

    if samples_df.empty:
        return by_sid, {}

    for rec in samples_df.to_dict("records"):
        sid = _clean_str(rec.get("sample_id"))
        if not sid:
            continue
        acq = normalize_ms_acquisition_scheme(
            rec.get("acquisition_mode"), rec.get("quantification_method")
        )
        analyzer = normalize_ms_analyzer_family(rec.get("instrument"), rec.get("instrument_family"))
        im_mode = normalize_ms_ion_mobility(
            rec.get("ion_mobility_mode"), rec.get("instrument"), rec.get("acquisition_mode")
        )
        frag = normalize_ms_fragmentation_mode(rec.get("fragmentation"))
        alk = normalize_ms_alkylation_state(
            rec.get("alkylation_state"), rec.get("search_modifications")
        )
        lab = normalize_ms_labeling_chemistry(rec.get("labeling"), rec.get("quantification_method"))
        prep = normalize_ms_prep_protocol(rec.get("prep_protocol"))
        smode = normalize_ms_search_mode(rec.get("search_mode"), rec.get("search_engine"), acq)
        rescore = normalize_ms_rescoring_method(
            rec.get("search_engine"), rec.get("search_engine_family")
        )

        # Perturbation target & mode from sample conditions
        ko = _clean_str(rec.get("condition_knockout_genes"))
        kd = _clean_str(rec.get("condition_knockdown_genes"))
        oe = _clean_str(rec.get("condition_overexpression_genes"))
        drugs = _clean_str(rec.get("condition_drugs"))
        cyt = _clean_str(rec.get("condition_cytokines"))
        pert_target = ko or kd or oe or cyt or drugs or _clean_str(rec.get("apm_genes_perturbed"))
        if ko:
            pert_mode = "knockout"
        elif kd:
            pert_mode = "knockdown"
        elif oe:
            pert_mode = "overexpression"
        elif cyt:
            pert_mode = "cytokine"
        elif drugs:
            pert_mode = "inhibitor"
        else:
            pert_mode = "none" if _clean_str(rec.get("is_control_arm")).lower() == "true" else ""

        cov = {
            "ms_acquisition_scheme": acq,
            "ms_analyzer_family": analyzer,
            "ms_ion_mobility": im_mode,
            "ms_fragmentation_mode": frag,
            "ms_alkylation_state": alk,
            "ms_labeling_chemistry": lab,
            "ms_prep_protocol": prep,
            "ms_search_mode": smode,
            "ms_rescoring_method": rescore,
            "ms_id_evidence": "msms_direct",
            "species_apc": _normalize_species_clean(
                rec.get("presenting_species") or rec.get("host_species") or rec.get("mhc_species")
            ),
            "species_mhc": _normalize_species_clean(rec.get("mhc_species")),
            "cell_line_name": _clean_str(rec.get("cell_line_name")),
            "cytokines": cyt,
            "perturbation_target": pert_target,
            "perturbation_mode": pert_mode,
            "line_key": _clean_str(rec.get("line_key")),
            "parent_line_key": _clean_str(rec.get("expression_parent_key")),
            "active_machinery": _clean_str(rec.get("active_machinery")),
            "absent_machinery": _clean_str(rec.get("absent_machinery")),
            "processing_pathway": _clean_str(rec.get("processing_pathway")),
        }
        by_sid[sid] = cov
        pmid = parse_pmid(rec.get("pmid"))
        if pmid is not None:
            by_pmid_rows[pmid].append(cov)

    # Collapse per-PMID consensus fallback (only where unambiguous across samples of the study)
    by_pmid: dict[int, dict[str, str]] = {}
    for pmid, rows in by_pmid_rows.items():
        merged: dict[str, str] = {}
        for k in MS_TEN_AXIS_COLUMNS:
            vals = {r[k] for r in rows if r.get(k) and r[k] != "unknown"}
            if len(vals) == 1:
                merged[k] = next(iter(vals))
            elif len(vals) > 1:
                merged[k] = "mixed"
            else:
                merged[k] = "unknown"
        by_pmid[pmid] = merged

    return by_sid, by_pmid


# ── Unified Table Builders ─────────────────────────────────────────────────


def _build_proteomes_table(
    corpus_dir: Path,
    proteomes_path: Path | None = None,
    substrates: SubstrateIndex | None = None,
) -> pa.Table:
    """Build unified ``proteomes.parquet`` from host proteins + processing substrates."""
    frames: list[pd.DataFrame] = []

    host_path = (
        proteomes_path
        if proteomes_path is not None and proteomes_path.is_file()
        else (corpus_dir / "host_protein_sequences.parquet")
    )
    if host_path.is_file():
        hdf = pd.read_parquet(host_path)
        if not hdf.empty:
            # Enrich missing gene_id / gene_name from peptide_mappings.parquet if present
            pm_path = corpus_dir / "peptide_mappings.parquet"
            gene_map: dict[tuple[str, str], tuple[str, str]] = {}
            if pm_path.is_file() and (
                "gene_id" not in hdf.columns or "gene_name" not in hdf.columns
            ):
                pm_avail = set(pq.read_schema(pm_path).names)
                pcol = "proteome_id" if "proteome_id" in pm_avail else "proteome"
                cols = [c for c in (pcol, "protein_id", "gene_id", "gene_name") if c in pm_avail]
                if {pcol, "protein_id"} <= set(cols):
                    pm_df = pd.read_parquet(pm_path, columns=cols).drop_duplicates(
                        subset=[pcol, "protein_id"]
                    )
                    for r in pm_df.itertuples(index=False):
                        key = (_clean_str(getattr(r, pcol)), _clean_str(r.protein_id))
                        gene_map[key] = (
                            _clean_str(getattr(r, "gene_id", "")),
                            _clean_str(getattr(r, "gene_name", "")),
                        )

            prots = (
                hdf["proteome_id"].astype("string").fillna("")
                if "proteome_id" in hdf.columns
                else pd.Series("", index=hdf.index, dtype="string")
            )
            pids = (
                hdf["protein_id"].astype("string").fillna("")
                if "protein_id" in hdf.columns
                else pd.Series("", index=hdf.index, dtype="string")
            )
            seqs = (
                hdf["sequence"].astype("string").fillna("")
                if "sequence" in hdf.columns
                else pd.Series("", index=hdf.index, dtype="string")
            )
            gids = (
                hdf["gene_id"].astype("string").fillna("")
                if "gene_id" in hdf.columns
                else pd.Series(
                    [gene_map.get((p, i), ("", ""))[0] for p, i in zip(prots, pids, strict=False)],
                    index=hdf.index,
                    dtype="string",
                )
            )
            gnames = (
                hdf["gene_name"].astype("string").fillna("")
                if "gene_name" in hdf.columns
                else pd.Series(
                    [gene_map.get((p, i), ("", ""))[1] for p, i in zip(prots, pids, strict=False)],
                    index=hdf.index,
                    dtype="string",
                )
            )
            species_col = (
                hdf["species"].astype("string").fillna("")
                if "species" in hdf.columns
                else pd.Series(
                    [_infer_species_from_proteome_id(p) for p in prots.tolist()],
                    index=hdf.index,
                    dtype="string",
                )
            )
            subcell = (
                hdf["subcellular_localization"].astype("string").fillna("")
                if "subcellular_localization" in hdf.columns
                else pd.Series("", index=hdf.index, dtype="string")
            )
            prim_subcell = (
                hdf["primary_subcellular_localization"].astype("string").fillna("")
                if "primary_subcellular_localization" in hdf.columns
                else pd.Series("", index=hdf.index, dtype="string")
            )
            frames.append(
                pd.DataFrame(
                    {
                        "proteome_id": prots,
                        "protein_id": pids,
                        "species": species_col,
                        "gene_id": gids,
                        "gene_name": gnames,
                        "sequence": seqs,
                        "sequence_length": seqs.str.len().astype(np.int32),
                        "subcellular_localization": subcell,
                        "primary_subcellular_localization": prim_subcell,
                    }
                )
            )

    if substrates is None:
        substrates = SubstrateIndex.read(corpus_dir / "processing_assays.parquet")
    if not substrates.references.empty:
        references = substrates.references.copy()
        references["species"] = references["species"].map(_normalize_species_clean)
        # These are substrate records, with no host-specific annotation fields.
        frames.append(
            references.assign(
                gene_id="",
                gene_name="",
                subcellular_localization="",
                primary_subcellular_localization="",
            )
        )

    if not frames:
        return pa.Table.from_pydict(
            {field.name: pa.array([], type=field.type) for field in PROTEOMES_SCHEMA},
            schema=PROTEOMES_SCHEMA,
        )

    combined = pd.concat(frames, ignore_index=True)
    keys = ["proteome_id", "protein_id"]
    if combined.drop_duplicates([*keys, "sequence"]).duplicated(keys).any():
        raise ValueError("Conflicting sequences for one (proteome_id, protein_id)")
    merged = (
        combined.drop_duplicates(subset=keys)
        .sort_values(["proteome_id", "protein_id"], kind="mergesort")
        .reset_index(drop=True)
    )
    arrays = [
        pa.array(
            merged[field.name].to_numpy(dtype=np.int32)
            if pa.types.is_int32(field.type)
            else merged[field.name].astype("string").fillna("").tolist(),
            type=field.type,
        )
        for field in PROTEOMES_SCHEMA
    ]
    return pa.Table.from_arrays(arrays, schema=PROTEOMES_SCHEMA)


def _infer_species_from_proteome_id(proteome_id: str) -> str:
    low = _clean_str(proteome_id).lower()
    if not low:
        return ""
    if "homo_sapiens" in low or "human" in low or low == "up000005640":
        return "Homo sapiens"
    if "mus_musculus" in low or "mouse" in low or low == "up000000589":
        return "Mus musculus"
    if "rattus_norvegicus" in low or "rat" in low:
        return "Rattus norvegicus"
    if "bos_taurus" in low or "cattle" in low:
        return "Bos taurus"
    if "sus_scrofa" in low or "pig" in low:
        return "Sus scrofa"
    if "gallus_gallus" in low or "chicken" in low:
        return "Gallus gallus"
    if "canis_lupus" in low or "dog" in low:
        return "Canis lupus familiaris"
    if "macaca_mulatta" in low or "rhesus" in low:
        return "Macaca mulatta"
    return ""


def _empty_observations_table() -> pa.Table:
    return pa.Table.from_pydict(
        {field.name: pa.array([], type=field.type) for field in OBSERVATIONS_SCHEMA},
        schema=OBSERVATIONS_SCHEMA,
    )


def _flag_values(series: pd.Series) -> list[bool | None]:
    """Return Python scalars for consumers that distinguish True, False and None."""
    return [None if pd.isna(v) else bool(v) for v in coerce_nullable_boolean_series(series)]


def _dict_to_observations_table(cols: Mapping[str, Any], n_rows: int) -> pa.Table:
    """Build a strictly typed ``OBSERVATIONS_SCHEMA`` PyArrow table from column buffers."""
    if n_rows == 0:
        return _empty_observations_table()
    arrays: list[pa.Array] = []
    for field in OBSERVATIONS_SCHEMA:
        name = field.name
        ftype = field.type
        raw = cols.get(name)
        if raw is None:
            if pa.types.is_string(ftype):
                arr = pa.array([""] * n_rows, type=ftype)
            elif pa.types.is_list(ftype):
                arr = pa.array([[] for _ in range(n_rows)], type=ftype)
            elif pa.types.is_boolean(ftype) and not field.nullable:
                arr = pa.array([False] * n_rows, type=ftype)
            else:
                arr = pa.nulls(n_rows, type=ftype)
        elif pa.types.is_boolean(ftype):
            flags = coerce_nullable_boolean_series(pd.Series(raw))
            if not field.nullable and flags.isna().any():
                raise ValueError(f"Missing required boolean {name}")
            arr = pa.array(flags, type=ftype)
        elif isinstance(raw, pa.Array):
            arr = raw if raw.type == ftype else pc.cast(raw, ftype)
        elif pa.types.is_string(ftype):
            if isinstance(raw, pd.Series):
                arr = pa.array(raw.astype("string").fillna("").tolist(), type=ftype)
            else:
                arr = pa.array(["" if v is None else str(v) for v in raw], type=ftype)
        elif pa.types.is_floating(ftype):
            if isinstance(raw, np.ndarray):
                arr = pa.array(
                    raw.astype(np.float32 if pa.types.is_float32(ftype) else np.float64),
                    type=ftype,
                    from_pandas=True,
                )
            else:
                arr = pa.array(raw, type=ftype, from_pandas=True)
        elif pa.types.is_integer(ftype):
            arr = pa.array(raw, type=ftype, from_pandas=True)
        else:
            arr = pa.array(raw, type=ftype)
        arrays.append(arr)
    return pa.Table.from_arrays(arrays, schema=OBSERVATIONS_SCHEMA)


class _ModalityStreamWriter:
    """Streaming zstd Parquet writer for one plain-English modality file."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._partial = path.with_suffix(path.suffix + ".partial")
        self._writer: pq.ParquetWriter | None = None
        self.n_rows: int = 0
        self.split_counts: Counter[str] = Counter()

    def write_table(self, table: pa.Table) -> None:
        if table.num_rows == 0:
            return
        if self._writer is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            dict_cols = [c for c in OBSERVATIONS_SCHEMA.names if c not in _NO_DICT_OBS_COLS]
            self._writer = pq.ParquetWriter(
                self._partial,
                OBSERVATIONS_SCHEMA,
                compression="zstd",
                compression_level=1,
                use_dictionary=dict_cols,
            )
        self._writer.write_table(table)
        self.n_rows += table.num_rows
        vc = pc.value_counts(table["split"]).to_pylist()
        for item in vc:
            self.split_counts[str(item["values"])] += int(item["counts"])

    def close(self) -> dict[str, Any]:
        if self._writer is None:
            # Always emit a valid 0-row typed Parquet file so every modality exists cleanly
            self.path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(_empty_observations_table(), self._partial, compression="zstd")
        else:
            self._writer.close()
        self._partial.replace(self.path)
        digest = _file_digest(self.path)
        return {
            "n_rows": self.n_rows,
            "n_columns": len(OBSERVATIONS_SCHEMA),
            "columns": list(OBSERVATIONS_SCHEMA.names),
            "splits": {
                "train": int(self.split_counts.get("train", 0)),
                "validation": int(self.split_counts.get("validation", 0)),
                "test": int(self.split_counts.get("test", 0)),
                "total": self.n_rows,
            },
            **digest,
        }


def _resolve_allele_column(
    raw_series: pd.Series,
    mhc_builder: MhcCatalogBuilder,
    *,
    is_untyped_modality: bool = False,
    cell_line_inferred_mask: Sequence[bool] | None = None,
) -> tuple[list[list[int]], list[str], list[str]]:
    """Vectorized resolution of an ``mhc_allele_set`` Series via O(1) unique caching."""
    raw_vals = raw_series.astype("string").fillna("").tolist()
    if cell_line_inferred_mask is None:
        cache: dict[str, tuple[list[int], str, str]] = {}
        ids_out: list[list[int]] = []
        status_out: list[str] = []
        cls_out: list[str] = []
        for s in raw_vals:
            hit = cache.get(s)
            if hit is None:
                hit = mhc_builder.resolve_allele_set(s, is_untyped_modality=is_untyped_modality)
                cache[s] = hit
            ids_out.append(hit[0])
            status_out.append(hit[1])
            cls_out.append(hit[2])
        return ids_out, status_out, cls_out

    cache2: dict[tuple[str, bool], tuple[list[int], str, str]] = {}
    ids_out = []
    status_out = []
    cls_out = []
    for s, inf in zip(raw_vals, cell_line_inferred_mask, strict=False):
        key = (s, bool(inf))
        hit = cache2.get(key)
        if hit is None:
            hit = mhc_builder.resolve_allele_set(
                s, is_untyped_modality=is_untyped_modality, is_cell_line_inferred=bool(inf)
            )
            cache2[key] = hit
        ids_out.append(hit[0])
        status_out.append(hit[1])
        cls_out.append(hit[2])
    return ids_out, status_out, cls_out


def _resolve_years_for_chunk(
    df: pd.DataFrame,
    pmid_to_year: Mapping[int, int],
    *,
    pmid_col: str = "pmid",
    study_label_col: str | None = "study_label",
    dataset_id_col: str | None = "dataset_id",
) -> list[int | None]:
    n = len(df)
    pmids = [parse_pmid(v) for v in df[pmid_col].tolist()] if pmid_col in df.columns else [None] * n
    direct = (
        [_opt_int(v) for v in df["reference_year"].tolist()]
        if "reference_year" in df.columns
        else [None] * n
    )
    labels = (
        df[study_label_col].astype("string").fillna("").tolist()
        if (study_label_col and study_label_col in df.columns)
        else [""] * n
    )
    ds_ids = (
        df[dataset_id_col].astype("string").fillna("").tolist()
        if (dataset_id_col and dataset_id_col in df.columns)
        else [""] * n
    )
    text_year_cache: dict[str, int | None] = {}
    out: list[int | None] = []
    for yr, pmid, lbl, ds in zip(direct, pmids, labels, ds_ids, strict=False):
        if yr is not None and 1970 <= yr <= 2030:
            out.append(yr)
            continue
        if pmid is not None and pmid in pmid_to_year:
            out.append(pmid_to_year[pmid])
            continue
        found: int | None = None
        for txt in (lbl, ds):
            if not txt:
                continue
            if txt not in text_year_cache:
                text_year_cache[txt] = _extract_year_from_text(txt)
            if text_year_cache[txt] is not None:
                found = text_year_cache[txt]
                break
        out.append(found)
    return out


# ── Contrast Classification & Pairing (#1725, #1727 item 3) ────────────────


def _classify_contrast_type(
    dataset_id: str,
    perturbation_target: str,
    condition_a: str,
    processing_pathway: str = "",
    *,
    perturbation_target_b: str = "",
    perturbation_mode: str = "",
) -> str:
    # Strip shared semicolon/comma-delimited background treatments present in both arms
    # (e.g. ``ERAP1_allotype10;IFNG`` vs ``ERAP1_allotype2;IFNG``) so a shared cytokine
    # background never overrides the primary genetic/allotype contrast (#1874).
    toks_a = [t.strip() for t in re.split(r"[;,]", perturbation_target or "") if t.strip()]
    toks_b_low = {
        t.strip().lower() for t in re.split(r"[;,]", perturbation_target_b or "") if t.strip()
    }
    diff_toks_a = [t for t in toks_a if t.lower() not in toks_b_low] if toks_b_low else toks_a
    eff_target = ";".join(diff_toks_a) if diff_toks_a else perturbation_target

    combined = f"{dataset_id} {eff_target} {condition_a}".lower()
    mode_low = perturbation_mode.strip().lower()
    if any(
        tok in combined
        for tok in ("hla-dm", "hla_dm", "dodm", "h2-o", "h2o", "dp_dm", "_dm_", "dm_pos", "plus_dm")
    ):
        return "dm_editing"
    if (
        "erap" in processing_pathway.lower()
        or (mode_low == "allotype_variant" and "erap" in combined)
        or any(
            tok in combined
            for tok in (
                "stamatakis_2021",
                "stamatakis_2020",
                "maben_2021",
                "erap1_allotype",
                "erap2_allotype",
                "erap_allotype",
            )
        )
    ):
        return "erap_allotype"
    if any(
        tok in combined for tok in ("ifng", "ifn_g", "ifn-g", "cytokine", "tnf", "tgfb", "tgf-b")
    ):
        return "cytokine_stimulation"
    if "proteasome" in processing_pathway.lower() or any(
        tok in combined for tok in ("i20s", "c20s", "pa28", "soh2024", "winter_2017")
    ):
        return "proteasome_isoform"
    arm_only = f"{eff_target} {condition_a}".lower()
    if any(
        tok in arm_only
        for tok in ("_mae", "after_mae", "_shla", "_plasma", "cross_pool:", "elution_method")
    ):
        return "elution_or_compartment"
    return "apc_perturbation"


_LOG2_10: float = 3.321928094887362
_UNOBSERVED_CONTRAST_STATUSES: frozenset[str] = frozenset(
    {"missing", "zero_reported", "below_lod", "below_lloq", "unobserved"}
)


def _is_contrast_unobserved(
    val: float | None,
    *,
    status: str = "",
    is_log_scale: bool = False,
    is_enrichment: bool = False,
) -> bool:
    if val is None or math.isnan(val) or math.isinf(val):
        return True
    if status.strip().lower() in _UNOBSERVED_CONTRAST_STATUSES:
        return True
    return not is_log_scale and not is_enrichment and val <= 0.0


def _log2_ratio(a: float | None, b: float | None, *, is_log2: bool, is_log10: bool) -> float | None:
    if a is None or b is None or math.isnan(a) or math.isnan(b) or math.isinf(a) or math.isinf(b):
        return None
    if is_log2:
        return float(a - b)
    if is_log10:
        return float((a - b) * _LOG2_10)
    if a > 0.0 and b > 0.0:
        return float(math.log2(a / b))
    return None


def _compute_contrast_censoring(
    val_a: float | None,
    val_b: float | None,
    *,
    lod_a: float | None = None,
    lod_b: float | None = None,
    status_a: str = "",
    status_b: str = "",
    reported_log2_fc: float | None = None,
    quantity_scale: str = "",
    unit: str = "",
    endpoint: str = "",
) -> tuple[float | None, str, str, float | None]:
    """Compute ``(delta_value, delta_unit, fc_censor_status, target_log2_fc)`` (#1771).

    When one arm vanishes below LoD / is unobserved while the paired arm is observed,
    emits explicit ``left_censored`` (perturbed arm A vanished, true log2 FC <= bound)
    or ``right_censored`` (control arm B vanished, true log2 FC >= bound) along with
    the normalized LoD-derived ``target_log2_fc`` bound when LoD is available.
    """
    if (
        reported_log2_fc is not None
        and not math.isnan(reported_log2_fc)
        and not math.isinf(reported_log2_fc)
    ):
        rf = float(reported_log2_fc)
        return rf, "log2_fold_change", "exact", rf

    scale_low = quantity_scale.lower()
    unit_low = unit.lower()
    is_log2 = "log2" in scale_low or "log2" in unit_low
    is_log10 = (not is_log2) and ("log10" in scale_low or "log10" in unit_low)
    is_log = is_log2 or is_log10
    is_enrichment = endpoint == "yeast_display_mhc_binding"

    unobs_a = _is_contrast_unobserved(
        val_a, status=status_a, is_log_scale=is_log, is_enrichment=is_enrichment
    )
    unobs_b = _is_contrast_unobserved(
        val_b, status=status_b, is_log_scale=is_log, is_enrichment=is_enrichment
    )

    if unobs_a and unobs_b:
        return None, "presence_delta", "both_missing", None
    if unobs_a and not unobs_b:
        bound = _log2_ratio(lod_a, val_b, is_log2=is_log2, is_log10=is_log10)
        return None, "presence_delta", "left_censored", bound
    if not unobs_a and unobs_b:
        bound = _log2_ratio(val_a, lod_b, is_log2=is_log2, is_log10=is_log10)
        return None, "presence_delta", "right_censored", bound

    assert val_a is not None and val_b is not None
    if is_log2:
        d = float(val_a - val_b)
        return d, "log2_fold_change", "exact", d
    if is_log10:
        d = float((val_a - val_b) * _LOG2_10)
        return d, "log2_fold_change", "exact", d
    if is_enrichment:
        return float(val_a - val_b), "enrichment_delta", "exact", None
    if val_a > 0.0 and val_b > 0.0:
        d = float(math.log2(val_a / val_b))
        return d, "log2_fold_change", "exact", d
    return float(val_a - val_b), "enrichment_delta", "exact", None


def _compute_contrast_delta(
    val_a: float | None,
    val_b: float | None,
    *,
    reported_log2_fc: float | None = None,
    quantity_scale: str = "",
    unit: str = "",
    endpoint: str = "",
) -> tuple[float | None, str]:
    dval, dunit, _, _ = _compute_contrast_censoring(
        val_a,
        val_b,
        reported_log2_fc=reported_log2_fc,
        quantity_scale=quantity_scale,
        unit=unit,
        endpoint=endpoint,
    )
    return dval, dunit


_CONTRAST_IDENTITY = ("split", "dataset_id", "study_id", "peptide")
_ContrastColumns = dict[str, list[Any]]
_QUANTITATIVE_SCOPE = (
    "study_id",
    "split",
    "contrast_group_id",
    "measured_pool",
    "quantity_scale",
    "unit",
    "measurement_kind",
)


def _contrast_facts(data: _ContrastColumns, i: int, j: int, *, processing: bool) -> dict[str, Any]:
    """Copy both observation identities and values together, in arm order."""
    axes = {
        name: data[name][i] or ("" if processing else data[name][j]) or "unknown"
        for name in MS_TEN_AXIS_COLUMNS
    }
    src_n = (data["source_n"][i] if "source_n" in data else "") or (
        data["source_n"][j] if "source_n" in data else ""
    )
    src_c = (data["source_c"][i] if "source_c" in data else "") or (
        data["source_c"][j] if "source_c" in data else ""
    )
    n_term = (
        data["n_terminus"][i]
        if (
            "n_terminus" in data
            and data["n_terminus"][i] is not None
            and not pd.isna(data["n_terminus"][i])
        )
        else (
            data["n_terminus"][j]
            if (
                "n_terminus" in data
                and data["n_terminus"][j] is not None
                and not pd.isna(data["n_terminus"][j])
            )
            else None
        )
    )
    c_term = (
        data["c_terminus"][i]
        if (
            "c_terminus" in data
            and data["c_terminus"][i] is not None
            and not pd.isna(data["c_terminus"][i])
        )
        else (
            data["c_terminus"][j]
            if (
                "c_terminus" in data
                and data["c_terminus"][j] is not None
                and not pd.isna(data["c_terminus"][j])
            )
            else None
        )
    )
    return {
        "obs_id_a": data["observation_id"][i],
        "obs_id_b": data["observation_id"][j],
        "value_a": _opt_float(data["value"][i]),
        "value_b": _opt_float(data["value"][j]),
        "mhc_ids": data["mhc_ids"][i] or data["mhc_ids"][j],
        "pmid": parse_pmid(data["pmid"][i]),
        "reference_year": _opt_int(data["reference_year"][i]),
        "source_n": str(src_n or ""),
        "source_c": str(src_c or ""),
        "n_terminus": None if n_term is None else bool(n_term),
        "c_terminus": None if c_term is None else bool(c_term),
        **{key: data[key][i] for key in _CONTRAST_IDENTITY},
        **axes,
    }


def _controlled_contrasts(data: _ContrastColumns, *, processing: bool) -> Iterable[dict[str, Any]]:
    """Match compatible controls within one dataset before computing any deltas."""
    if processing:
        keys = ("study_id", "split", "contrast_group_id", "peptide", "endpoint", "unit")
        arms, controls = data["arm_id"], data["control_arm_id"]
    else:
        keys = (*_QUANTITATIVE_SCOPE, "endpoint", "acquisition_mode", "peptide")
        arms, controls = data["condition_id"], data["control_condition_id"]
    if not any(controls):
        return
    peptides = data["peptide"]
    valid_indices = [i for i in range(len(peptides)) if peptides[i]]
    if not valid_indices:
        return
    scopes = [tuple(data[k][i] for k in keys) for i in valid_indices]
    pairs_local = control_pairs(
        (
            scopes[pos],
            arms[i],
            controls[i],
            "" if processing else data["biological_replicate"][i],
        )
        for pos, i in enumerate(valid_indices)
    )
    pairs = [(valid_indices[a], valid_indices[b]) for a, b in pairs_local]
    lods = data.get("lod_value")
    statuses = data.get("value_status")
    for i, j in pairs:
        row = _contrast_facts(data, i, j, processing=processing)
        dataset = row["dataset_id"]
        target = data["perturbation_target"][i] or arms[i]
        group = data["contrast_group_id"][i]
        if not group:
            group = (
                dataset
                if processing
                else f"{dataset}:{data['measured_pool'][i]}:{data['acquisition_mode'][i]}"
            )
        delta, unit, censor_status, target_fc = _compute_contrast_censoring(
            row["value_a"],
            row["value_b"],
            lod_a=_opt_float(lods[i]) if lods is not None else None,
            lod_b=_opt_float(lods[j]) if lods is not None else None,
            status_a=_clean_str(statuses[i]) if statuses is not None else "",
            status_b=_clean_str(statuses[j]) if statuses is not None else "",
            reported_log2_fc=_opt_float(data["log2_fc_vs_control"][i]),
            quantity_scale="" if processing else data["quantity_scale"][i],
            unit=data["unit"][i],
            endpoint=data["endpoint"][i] if processing else "",
        )
        yield {
            **row,
            "contrast_type": _classify_contrast_type(
                dataset, target, arms[i], data["processing_pathway"][i]
            ),
            "sample_group_id": group,
            "perturbation_target": target,
            "condition_a": arms[i],
            "condition_b": arms[j],
            "delta_value": delta,
            "delta_unit": unit,
            "fc_censor_status": censor_status,
            "target_log2_fc": target_fc,
        }


def _acquisition_contrasts(data: _ContrastColumns) -> Iterable[dict[str, Any]]:
    """Compare DIA to DDA, centering the log ratios within each compatible sample."""
    keys = (*_QUANTITATIVE_SCOPE, "sample_label", "biological_replicate")
    peptides = data["peptide"]
    schemes = data["ms_acquisition_scheme"]
    lods = data.get("lod_value")
    statuses = data.get("value_status")
    groups: dict[tuple, list[int]] = defaultdict(list)
    for i, key in enumerate(zip(*(data[k] for k in keys), strict=True)):
        if data["sample_label"][i] and peptides[i]:
            groups[key].append(i)

    for _, indices in sorted(groups.items()):
        dia = unique_members((peptides[i], i) for i in indices if schemes[i] in _DIA_ACQ_SCHEMES)
        dda = unique_members(
            (peptides[i], i) for i in indices if schemes[i] in {"dda", "dda_pasef"}
        )
        shared = sorted(dia.keys() & dda.keys())
        ratios: dict[str, float] = {}
        for peptide in shared:
            i, j = dia[peptide], dda[peptide]
            scale_low = data["quantity_scale"][i].lower()
            is_log2 = "log2" in scale_low
            is_log10 = (not is_log2) and ("log10" in scale_low)
            a, b = _opt_float(data["value"][i]), _opt_float(data["value"][j])
            sa = _clean_str(statuses[i]) if statuses is not None else ""
            sb = _clean_str(statuses[j]) if statuses is not None else ""
            if _is_contrast_unobserved(a, status=sa, is_log_scale=(is_log2 or is_log10)):
                continue
            if _is_contrast_unobserved(b, status=sb, is_log_scale=(is_log2 or is_log10)):
                continue
            r = _log2_ratio(a, b, is_log2=is_log2, is_log10=is_log10)
            if r is not None:
                ratios[peptide] = r
        median = float(np.median(list(ratios.values()))) if ratios else 0.0
        for peptide in shared:
            i, j = dia[peptide], dda[peptide]
            sample = data["sample_label"][i]
            scale_low = data["quantity_scale"][i].lower()
            is_log2 = "log2" in scale_low
            is_log10 = (not is_log2) and ("log10" in scale_low)
            if peptide in ratios:
                delta: float | None = ratios[peptide] - median
                delta_unit = "median_centered_log2_delta"
                censor_status = "exact"
                target_fc: float | None = delta
            else:
                delta = None
                delta_unit = "presence_delta"
                a, b = _opt_float(data["value"][i]), _opt_float(data["value"][j])
                la = _opt_float(lods[i]) if lods is not None else None
                lb = _opt_float(lods[j]) if lods is not None else None
                sa = _clean_str(statuses[i]) if statuses is not None else ""
                sb = _clean_str(statuses[j]) if statuses is not None else ""
                _, _, censor_status, raw_bound = _compute_contrast_censoring(
                    a,
                    b,
                    lod_a=la,
                    lod_b=lb,
                    status_a=sa,
                    status_b=sb,
                    quantity_scale=data["quantity_scale"][i],
                    unit=data["unit"][i],
                )
                target_fc = (raw_bound - median) if raw_bound is not None else None
            yield {
                **_contrast_facts(data, i, j, processing=False),
                "contrast_type": "dia_vs_dda",
                "sample_group_id": f"{data['dataset_id'][i]}:{data['measured_pool'][i]}:{sample}",
                "perturbation_target": "acquisition_dia_vs_dda",
                "condition_a": data["condition_id"][i] or f"{sample}_dia",
                "condition_b": data["condition_id"][j] or f"{sample}_dda",
                "delta_value": delta,
                "delta_unit": delta_unit,
                "fc_censor_status": censor_status,
                "target_log2_fc": target_fc,
                "ms_acquisition_scheme": "mixed",
            }


def _build_contrasts_table(
    qms_contrast_records: list[pd.DataFrame],
    pa_contrast_records: list[pd.DataFrame],
) -> pa.Table:
    """Serialize all three comparison types through the same schema and ID counter."""
    columns: _ContrastColumns = {name: [] for name in CONTRASTS_SCHEMA.names}

    def append(prefix: str, rows: Iterable[dict[str, Any]]) -> None:
        for row in rows:
            index = len(columns["contrast_id"])
            row["contrast_id"] = f"{prefix}:{row['dataset_id']}:{index}"
            for key, values in columns.items():
                values.append(row[key])

    for records, processing in ((qms_contrast_records, False), (pa_contrast_records, True)):
        if not records:
            continue
        for _, group in pd.concat(records, ignore_index=True).groupby("dataset_id", sort=True):
            data = {str(k): group[k].tolist() for k in group.columns}
            append(
                "ctr_pa" if processing else "ctr",
                _controlled_contrasts(data, processing=processing),
            )
            if not processing:
                append("ctr_diadda", _acquisition_contrasts(data))
    return pa.Table.from_pydict(columns, schema=CONTRASTS_SCHEMA)


# ── Main Exporter Entry Point ──────────────────────────────────────────────


def export_training_export(
    output_dir: str | Path,
    *,
    corpus_dir: str | Path | None = None,
    tcell_path: str | Path | None = None,
    proteomes_path: str | Path | None = None,
    raw_dataset_dir: str | Path | None = None,
    mhc_catalog: Any | None = None,
    species: str = "all",
    mhc_class: str | None = None,
    split_fractions: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: str = "hitlist-training-corpus-v1",
) -> dict[str, Any]:
    """Export the unified lossless 4-table ``training_export`` contract (#1723-#1725).

    Supplied partitions are preserved (val/dev become validation). Unknown labels
    raise. Unpartitioned bulk data defaults to train for compatibility. Flag columns
    use the shared nullable boolean parser, including textual false and zero.

    Contrasts require one compatible control in the same study, split, group,
    pool and measurement context. Explicit replicate IDs must agree. Ambiguous
    pairings warn and are omitted, while both original observations remain.
    Processing controls are collected across the entire dataset, independently of
    Parquet row groups.

    If *corpus_dir* is provided, reads directly from an existing built
    ``training_corpus`` directory (zero re-splitting). If *corpus_dir* is ``None``,
    builds a temporary ``training_corpus`` from the local Hitlist dataset bundle
    so ``export_training_export(out_dir)`` works as a single standalone entry point.
    """
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    obs_dir = out_root / "observations"
    obs_dir.mkdir(parents=True, exist_ok=True)

    tmp_ctx: tempfile.TemporaryDirectory[str] | None = None
    if corpus_dir is None:
        from .training_corpus import export_training_corpus

        tmp_ctx = tempfile.TemporaryDirectory(prefix="hitlist_training_export_stage_")
        stage_dir = Path(tmp_ctx.name)
        export_training_corpus(
            stage_dir,
            bundle_dir=raw_dataset_dir,
            tcell_immunogenicity_file=tcell_path,
            species=species,
            mhc_class=mhc_class,
            split_fractions=split_fractions,
            seed=seed,
        )
        src_corpus = stage_dir
    else:
        src_corpus = Path(corpus_dir)
        if not src_corpus.is_dir():
            raise FileNotFoundError(f"Training corpus directory not found: {src_corpus}")

    try:
        return _run_training_export(
            src_corpus=src_corpus,
            out_root=out_root,
            obs_dir=obs_dir,
            tcell_path=Path(tcell_path) if tcell_path is not None else None,
            proteomes_path=Path(proteomes_path) if proteomes_path is not None else None,
            raw_dataset_dir=Path(raw_dataset_dir) if raw_dataset_dir is not None else None,
            explicit_raw_dataset=(raw_dataset_dir is not None or corpus_dir is None),
            mhc_catalog=mhc_catalog,
            allow_tcell_cache_fallback=(corpus_dir is None and raw_dataset_dir is None),
            split_fractions=split_fractions,
            seed=seed,
        )
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def _normalize_ptm_batch(
    peptides: list[str],
    raw_mods: list[str] | None = None,
    *,
    existing_proforma: list[str] | None = None,
    existing_has_ptm: list[Any] | None = None,
    already_canonical: bool = False,
    cache: dict[tuple[str, str], tuple[str, str, bool | None]] | None = None,
) -> tuple[list[str], list[str], list[bool | None]]:
    """Normalize any modality's PTM inputs to canonical ``CANONICAL_PTM_VALUES`` + ProForma 2.0."""
    from .peptide_modifications import normalize_peptide_ptms

    n = len(peptides)
    if cache is None:
        cache = {}
    ptm_out: list[str] = []
    pf_out: list[str] = []
    hp_out: list[bool | None] = []
    if existing_has_ptm is not None:
        existing_has_ptm = _flag_values(pd.Series(existing_has_ptm))
    for i in range(n):
        pep = peptides[i]
        raw = raw_mods[i] if raw_mods is not None else ""
        ehp_raw = existing_has_ptm[i] if existing_has_ptm is not None else None
        ehp: bool | None = None if (ehp_raw is None or pd.isna(ehp_raw)) else bool(ehp_raw)

        if already_canonical and existing_proforma is not None:
            pf = existing_proforma[i]
            if pf or not pep:
                ptm_out.append(raw)
                pf_out.append(pf)
                hp_out.append(ehp)
                continue

        if not raw:
            ptm_out.append("")
            pf_out.append(pep.upper() if pep else "")
            if existing_has_ptm is not None:
                hp_out.append(ehp)
            else:
                hp_out.append(False if pep else None)
            continue

        key = (pep, raw)
        hit = cache.get(key)
        if hit is None:
            hit = normalize_peptide_ptms(pep, raw)
            cache[key] = hit
        c_ptm, c_pf, c_hp = hit
        ptm_out.append(c_ptm)
        pf_out.append(c_pf)
        hp_out.append(c_hp if c_hp is not None else ehp)
    return ptm_out, pf_out, hp_out


def _resolve_tcell_source(
    src_corpus: Path,
    explicit: Path | None,
    *,
    allow_cache_fallback: bool = False,
) -> Path | None:
    if explicit is not None and explicit.is_file():
        return explicit
    for cand in (src_corpus / "tcell_immunogenicity.parquet", src_corpus / "training.parquet"):
        if cand.is_file():
            return cand
    if allow_cache_fallback:
        from .tcell_immunogenicity import tcell_immunogenicity_path

        cached = tcell_immunogenicity_path()
        if cached.is_file():
            return cached
    return None


_QUALITATIVE_BINDING_POSITIVE: frozenset[str] = frozenset(
    {"Positive", "Positive-High", "Positive-Intermediate", "Positive-Low"}
)
_QUALITATIVE_BINDING_VALID: frozenset[str] = _QUALITATIVE_BINDING_POSITIVE | frozenset({"Negative"})


def _resolve_qualitative_binding_source(
    src_corpus: Path,
    raw_dataset_dir: Path | None,
    *,
    explicit_raw_dataset: bool = False,
) -> Path | None:
    """Resolve qualitative binding source without leaking local bundles into synthetic corpora (#1733)."""
    direct = src_corpus / "qualitative_binding.parquet"
    if direct.is_file():
        return direct
    if raw_dataset_dir is None:
        return None
    if explicit_raw_dataset:
        cand = raw_dataset_dir / "binding.parquet"
        return cand if cand.is_file() else None
    manifest_path = src_corpus / "manifest.json"
    if manifest_path.is_file():
        try:
            meta = json.loads(manifest_path.read_text(encoding="utf-8"))
            gen = str((meta.get("source_bundle") or {}).get("generation") or "").strip()
            if gen:
                if gen == raw_dataset_dir.name and (raw_dataset_dir / "binding.parquet").is_file():
                    return raw_dataset_dir / "binding.parquet"
                sibling = raw_dataset_dir.parent / gen / "binding.parquet"
                if sibling.is_file():
                    return sibling
        except Exception:
            return None
    return None


class _PeptideFlankLookup:
    """Fast canonical representative ``peptide -> (source_n, source_c, n_term, c_term, ...)`` lookup (#1771)."""

    def __init__(self, mappings_path: Path | None) -> None:
        self._by_pep_sp: dict[tuple[str, str], tuple[str, str, bool, bool, str, str, str, str]] = {}
        self._by_pep: dict[str, tuple[str, str, bool, bool, str, str, str, str]] = {}
        if mappings_path is None or not mappings_path.is_file():
            return
        avail = set(pq.read_schema(mappings_path).names)
        if "peptide" not in avail or not ({"n_flank", "c_flank"} & avail):
            return
        prot_col = (
            "proteome_id"
            if "proteome_id" in avail
            else ("proteome" if "proteome" in avail else None)
        )
        want = [
            c
            for c in (
                "peptide",
                *([] if prot_col is None else [prot_col]),
                "protein_id",
                "gene_id",
                "gene_name",
                "gene_biotype",
                "is_canonical_transcript",
                "position",
                "n_flank",
                "c_flank",
            )
            if c in avail
        ]
        mp = pd.read_parquet(mappings_path, columns=want)
        if mp.empty:
            return
        if prot_col == "proteome" and "proteome_id" not in mp.columns:
            mp = mp.rename(columns={"proteome": "proteome_id"})
        for col in (
            "peptide",
            "proteome_id",
            "protein_id",
            "gene_id",
            "gene_name",
            "gene_biotype",
            "n_flank",
            "c_flank",
        ):
            if col not in mp.columns:
                mp[col] = pd.Series("", index=mp.index, dtype="string")
            else:
                mp[col] = mp[col].astype("string").fillna("")
        mp["peptide"] = mp["peptide"].str.strip().str.upper()
        is_canon = (
            mp["is_canonical_transcript"].fillna(False).astype(bool)
            if "is_canonical_transcript" in mp.columns
            else pd.Series(False, index=mp.index, dtype=bool)
        )
        pos_num = (
            pd.to_numeric(mp["position"], errors="coerce").fillna(-1).astype(np.int64)
            if "position" in mp.columns
            else pd.Series(-1, index=mp.index, dtype=np.int64)
        )
        mp["_r_canon"] = (~is_canon).astype(np.int8)
        mp["_r_coding"] = mp["gene_biotype"].ne("protein_coding").astype(np.int8)
        mp["_r_gene"] = mp["gene_name"].eq("").astype(np.int8)
        mp["_r_flen"] = -(
            mp["n_flank"].str.len().to_numpy(dtype=np.int16)
            + mp["c_flank"].str.len().to_numpy(dtype=np.int16)
        )
        mp["_pos"] = pos_num
        mp = mp.sort_values(
            ["_r_canon", "_r_coding", "_r_gene", "_r_flen", "protein_id"],
            kind="mergesort",
        )
        # Keep first (canonical best) entry per (peptide, species) and per peptide.
        for pep, pid_str, prot, gid, gname, nf, cf, pos in zip(
            mp["peptide"].tolist(),
            mp["proteome_id"].tolist(),
            mp["protein_id"].tolist(),
            mp["gene_id"].tolist(),
            mp["gene_name"].tolist(),
            mp["n_flank"].tolist(),
            mp["c_flank"].tolist(),
            mp["_pos"].tolist(),
            strict=False,
        ):
            if not pep:
                continue
            n_term = (int(pos) == 0) if int(pos) >= 0 else (nf == "")
            c_term = cf == ""
            entry = (nf, cf, n_term, c_term, pid_str, prot, gid, gname)
            if pep not in self._by_pep:
                self._by_pep[pep] = entry
            sp = _infer_species_from_proteome_id(pid_str)
            if sp and (pep, sp) not in self._by_pep_sp:
                self._by_pep_sp[(pep, sp)] = entry

    @property
    def ready(self) -> bool:
        return bool(self._by_pep)

    def lookup_batch(
        self,
        peptides: Sequence[str],
        species_list: Sequence[str] | None = None,
    ) -> tuple[
        list[str],
        list[str],
        list[bool | None],
        list[bool | None],
        list[str],
        list[str],
        list[str],
        list[str],
    ]:
        n = len(peptides)
        if not self._by_pep or n == 0:
            return (
                [""] * n,
                [""] * n,
                [None] * n,
                [None] * n,
                [""] * n,
                [""] * n,
                [""] * n,
                [""] * n,
            )
        sn: list[str] = []
        sc: list[str] = []
        nt: list[bool | None] = []
        ct: list[bool | None] = []
        pids: list[str] = []
        prots: list[str] = []
        gids: list[str] = []
        gnames: list[str] = []
        by_sp = self._by_pep_sp
        by_p = self._by_pep
        for i, pep in enumerate(peptides):
            hit = None
            if pep:
                if species_list is not None and species_list[i]:
                    hit = by_sp.get((pep, species_list[i]))
                if hit is None:
                    hit = by_p.get(pep)
            if hit is None:
                sn.append("")
                sc.append("")
                nt.append(None)
                ct.append(None)
                pids.append("")
                prots.append("")
                gids.append("")
                gnames.append("")
            else:
                sn.append(hit[0])
                sc.append(hit[1])
                nt.append(hit[2])
                ct.append(hit[3])
                pids.append(hit[4])
                prots.append(hit[5])
                gids.append(hit[6])
                gnames.append(hit[7])
        return sn, sc, nt, ct, pids, prots, gids, gnames


def _deterministic_split_for_group(
    group_key: str,
    *,
    split_fractions: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: str = "hitlist-training-corpus-v1",
) -> str:
    train_frac, val_frac, _ = split_fractions
    digest = hashlib.sha256(f"{seed}:{group_key}".encode()).digest()
    bucket = int.from_bytes(digest[:8], "big") / float(1 << 64)
    if bucket < train_frac:
        return "train"
    if bucket < train_frac + val_frac:
        return "validation"
    return "test"


def _run_training_export(
    *,
    src_corpus: Path,
    out_root: Path,
    obs_dir: Path,
    tcell_path: Path | None,
    proteomes_path: Path | None,
    raw_dataset_dir: Path | None,
    mhc_catalog: Any | None,
    explicit_raw_dataset: bool = False,
    allow_tcell_cache_fallback: bool = False,
    split_fractions: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: str = "hitlist-training-corpus-v1",
) -> dict[str, Any]:
    # Resolve optional raw dataset directory for PMID -> reference_year enrichment
    if raw_dataset_dir is None:
        try:
            cand_raw = _dataset.latest_bundle()
            if cand_raw is not None and cand_raw.is_dir():
                raw_dataset_dir = cand_raw
        except Exception:
            raw_dataset_dir = None

    resolved_tcell = _resolve_tcell_source(
        src_corpus, tcell_path, allow_cache_fallback=allow_tcell_cache_fallback
    )
    resolved_qual_binding = _resolve_qualitative_binding_source(
        src_corpus, raw_dataset_dir, explicit_raw_dataset=explicit_raw_dataset
    )

    # ── Pass 1: Collect every distinct allele set across all source tables ─
    mhc_builder = MhcCatalogBuilder(catalog=mhc_catalog)
    allele_sources: list[tuple[Path, str]] = [
        (src_corpus / "ms_presentation.parquet", "mhc_allele_set"),
        (src_corpus / "binding_affinity.parquet", "mhc_allele_set"),
        (src_corpus / "pmhc_stability.parquet", "mhc_allele_set"),
        (src_corpus / "processing_assays.parquet", "mhc_allele_set"),
        (src_corpus / "quantitative_ms.parquet", "mhc_allele_set"),
    ]
    if resolved_tcell is not None:
        allele_sources.append((resolved_tcell, "mhc_allele_set"))
        allele_sources.append((resolved_tcell, "mhc_allele"))
        allele_sources.append((resolved_tcell, "host_mhc_genotype"))
    if resolved_qual_binding is not None:
        allele_sources.append((resolved_qual_binding, "mhc_allele_set"))
        allele_sources.append((resolved_qual_binding, "mhc_restriction"))

    unique_allele_sets: set[str] = set()
    for p, col in allele_sources:
        if not p.is_file():
            continue
        avail = set(pq.read_schema(p).names)
        if col not in avail:
            continue
        pf = pq.ParquetFile(p)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=[col])
            for val in pc.unique(tbl[col]).to_pylist():
                s = _clean_str(val)
                if s:
                    unique_allele_sets.add(s)
        # Also pick up reported_mhc_construct mutants on binding/stability when present
        if "reported_mhc_construct" in avail:
            pf = pq.ParquetFile(p)
            for rg in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg, columns=["reported_mhc_construct"])
                for val in pc.unique(tbl["reported_mhc_construct"]).to_pylist():
                    s = _clean_str(val)
                    if s and "mutant" in s.lower():
                        unique_allele_sets.add(s)

    mhc_builder.register_allele_sets(unique_allele_sets)
    mhc_table = mhc_builder.finalize_table()
    mhc_out_path = out_root / "mhc_catalog.parquet"
    _atomic_write_arrow_table(mhc_table, mhc_out_path)
    mhc_digest = _file_digest(mhc_out_path)

    # ── Table 2: Unified proteomes.parquet ────────────────────────────────
    substrates = SubstrateIndex.read(src_corpus / "processing_assays.parquet")
    proteomes_table = _build_proteomes_table(
        src_corpus, proteomes_path=proteomes_path, substrates=substrates
    )
    proteomes_out_path = out_root / "proteomes.parquet"
    _atomic_write_arrow_table(proteomes_table, proteomes_out_path)
    proteomes_digest = _file_digest(proteomes_out_path)
    n_proteomes_rows = proteomes_table.num_rows
    del proteomes_table

    # ── Shared fast lookups (reference_year, line_expression, flanks, samples, overlaps) ─
    pmid_to_year = _build_reference_year_map(src_corpus, raw_dataset_dir=raw_dataset_dir)
    expr_lookup = _LineExpressionLookup(src_corpus / "line_expression.parquet")
    overlap_index = _ExternalOverlapIndex(src_corpus)
    pm_lookup_path: Path | None = src_corpus / "peptide_mappings.parquet"
    if not pm_lookup_path.is_file():
        if (
            explicit_raw_dataset
            and raw_dataset_dir is not None
            and (raw_dataset_dir / "peptide_mappings.parquet").is_file()
        ):
            pm_lookup_path = raw_dataset_dir / "peptide_mappings.parquet"
        else:
            pm_lookup_path = None
    flank_lookup = _PeptideFlankLookup(pm_lookup_path)

    samples_path = src_corpus / "samples.parquet"
    samples_df = pd.read_parquet(samples_path) if samples_path.is_file() else pd.DataFrame()
    sample_cov_by_sid, sample_cov_by_pmid = _build_sample_covariate_tables(samples_df)
    study_split_map: dict[str, str] = {}
    pmid_split_map: dict[int, str] = {}
    if not samples_df.empty and "split_partition" in samples_df.columns:
        sp_col = samples_df["split_partition"].astype("string").fillna("").tolist()
        if "study_id" in samples_df.columns:
            for sid_v, sp_v in zip(
                samples_df["study_id"].astype("string").fillna("").tolist(),
                sp_col,
                strict=False,
            ):
                if sid_v and sp_v:
                    study_split_map.setdefault(sid_v, _normalize_split_label(sp_v))
        if "pmid" in samples_df.columns:
            for pm_v, sp_v in zip(samples_df["pmid"].tolist(), sp_col, strict=False):
                pm_int = parse_pmid(pm_v)
                if pm_int is not None and sp_v:
                    pmid_split_map.setdefault(pm_int, _normalize_split_label(sp_v))
    del samples_df

    # ── Table 3: Stream all 12 plain-English observation modalities ───────
    writers: dict[str, _ModalityStreamWriter] = {
        mod: _ModalityStreamWriter(obs_dir / f"{mod}.parquet") for mod in OBSERVATION_MODALITIES
    }
    row_conservation: dict[str, dict[str, Any]] = {}
    qms_contrast_records: list[pd.DataFrame] = []
    pa_contrast_records: list[pd.DataFrame] = []

    # 3.1 MS presentation -> class1_elution_ms, class2_elution_ms, untyped_elution_ms
    ms_path = src_corpus / "ms_presentation.parquet"
    if ms_path.is_file():
        n_ms_in, n_ms_out = _stream_ms_presentation(
            ms_path=ms_path,
            writers=writers,
            mhc_builder=mhc_builder,
            sample_cov_by_sid=sample_cov_by_sid,
            sample_cov_by_pmid=sample_cov_by_pmid,
            pmid_to_year=pmid_to_year,
            expr_lookup=expr_lookup,
            overlap_index=overlap_index,
        )
        row_conservation["ms_presentation.parquet"] = {
            "n_input_rows": n_ms_in,
            "n_accepted_rows": n_ms_out,
            "n_excluded_rows": n_ms_in - n_ms_out,
            "conserved": n_ms_in == n_ms_out,
        }

    # 3.2 Binding affinity + pMHC stability + qualitative binding -> binding_and_stability
    emitted_binding_pids: set[str] = set()
    for fname, is_stab in (("binding_affinity.parquet", False), ("pmhc_stability.parquet", True)):
        p = src_corpus / fname
        if p.is_file():
            n_in, n_out = _stream_binding_or_stability(
                path=p,
                is_stability=is_stab,
                writer=writers["binding_and_stability"],
                mhc_builder=mhc_builder,
                pmid_to_year=pmid_to_year,
                overlap_index=overlap_index,
                emitted_provenance_ids=emitted_binding_pids,
                study_split_map=study_split_map,
            )
            row_conservation[fname] = {
                "n_input_rows": n_in,
                "n_accepted_rows": n_out,
                "n_excluded_rows": n_in - n_out,
                "conserved": n_in == n_out,
            }
    if resolved_qual_binding is not None:
        n_q_in, n_q_out = _stream_qualitative_binding(
            path=resolved_qual_binding,
            writer=writers["binding_and_stability"],
            mhc_builder=mhc_builder,
            pmid_to_year=pmid_to_year,
            overlap_index=overlap_index,
            emitted_provenance_ids=emitted_binding_pids,
            study_split_map=study_split_map,
        )
        if n_q_in > 0:
            row_conservation["qualitative_binding"] = {
                "n_input_rows": n_q_in,
                "n_accepted_rows": n_q_out,
                "n_excluded_rows": n_q_in - n_q_out,
                "conserved": n_q_in == n_q_out,
            }

    # 3.3 T-cell immunogenicity -> tcell_and_tcr
    if resolved_tcell is not None:
        n_in, n_out = _stream_tcell_immunogenicity(
            path=resolved_tcell,
            writer=writers["tcell_and_tcr"],
            mhc_builder=mhc_builder,
            pmid_to_year=pmid_to_year,
            overlap_index=overlap_index,
            flank_lookup=flank_lookup,
            study_split_map=study_split_map,
            pmid_split_map=pmid_split_map,
            split_fractions=split_fractions,
            seed=seed,
        )
        row_conservation[resolved_tcell.name] = {
            "n_input_rows": n_in,
            "n_accepted_rows": n_out,
            "n_excluded_rows": n_in - n_out,
            "conserved": n_in == n_out,
        }

    # 3.4 Processing assays -> yeast_display_binding, nk_receptor_binding, antigen_processing
    pa_path = src_corpus / "processing_assays.parquet"
    if pa_path.is_file():
        n_in, n_out = _stream_processing_assays(
            path=pa_path,
            writers=writers,
            mhc_builder=mhc_builder,
            pmid_to_year=pmid_to_year,
            overlap_index=overlap_index,
            contrast_collector=pa_contrast_records,
            substrates=substrates,
        )
        row_conservation["processing_assays.parquet"] = {
            "n_input_rows": n_in,
            "n_accepted_rows": n_out,
            "n_excluded_rows": n_in - n_out,
            "conserved": n_in == n_out,
        }

    # 3.5 Bulk proteomics -> bulk_proteomics
    bp_path = src_corpus / "bulk_proteomics.parquet"
    if bp_path.is_file():
        n_in, n_out = _stream_bulk_proteomics(
            path=bp_path,
            writer=writers["bulk_proteomics"],
            pmid_to_year=pmid_to_year,
            overlap_index=overlap_index,
            flank_lookup=flank_lookup,
        )
        row_conservation["bulk_proteomics.parquet"] = {
            "n_input_rows": n_in,
            "n_accepted_rows": n_out,
            "n_excluded_rows": n_in - n_out,
            "conserved": n_in == n_out,
        }

    # 3.6 Quantitative MS -> quantitative_ms_abundance + ms_retention_time + ms_ion_mobility
    qms_path = src_corpus / "quantitative_ms.parquet"
    if qms_path.is_file():
        n_in, n_out, n_rt, n_im = _stream_quantitative_ms(
            path=qms_path,
            writers=writers,
            mhc_builder=mhc_builder,
            sample_cov_by_sid=sample_cov_by_sid,
            sample_cov_by_pmid=sample_cov_by_pmid,
            pmid_to_year=pmid_to_year,
            expr_lookup=expr_lookup,
            overlap_index=overlap_index,
            flank_lookup=flank_lookup,
            contrast_collector=qms_contrast_records,
        )
        row_conservation["quantitative_ms.parquet"] = {
            "n_input_rows": n_in,
            "n_accepted_rows": n_out,
            "n_excluded_rows": n_in - n_out,
            "n_derived_rt_rows": n_rt,
            "n_derived_im_rows": n_im,
            "conserved": n_in == n_out,
        }

    # Close all modality writers and gather per-modality metadata
    obs_files_manifest: dict[str, dict[str, Any]] = {}
    modality_counts_by_split: dict[str, dict[str, int]] = {}
    total_obs_rows = 0
    for mod in OBSERVATION_MODALITIES:
        info = writers[mod].close()
        rel_path = f"observations/{mod}.parquet"
        obs_files_manifest[rel_path] = info
        modality_counts_by_split[mod] = info["splits"]
        total_obs_rows += int(info["n_rows"])

    # ── Table 4: First-class contrasts.parquet ────────────────────────────
    contrasts_table = _build_contrasts_table(qms_contrast_records, pa_contrast_records)
    del qms_contrast_records, pa_contrast_records
    contrasts_out_path = out_root / "contrasts.parquet"
    _atomic_write_arrow_table(contrasts_table, contrasts_out_path)
    contrasts_digest = _file_digest(contrasts_out_path)
    contrast_counts_by_type: dict[str, int] = {}
    if contrasts_table.num_rows > 0:
        for item in pc.value_counts(contrasts_table["contrast_type"]).to_pylist():
            contrast_counts_by_type[str(item["values"])] = int(item["counts"])
    n_contrasts_rows = contrasts_table.num_rows
    del contrasts_table
    gc.collect()

    # ── manifest.json ─────────────────────────────────────────────────────
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "format": FORMAT_NAME,
        "zero_export_caps": True,
        "software": {
            "hitlist": _pkg_version("hitlist"),
            "mhcseqs": _pkg_version("mhcseqs"),
            "mhcgnomes": _pkg_version("mhcgnomes"),
            "pyarrow": _pkg_version("pyarrow"),
            **installed_mhcseqs_catalog_metadata(),
        },
        "modalities": list(OBSERVATION_MODALITIES),
        "n_total_observations": total_obs_rows,
        "n_mhc_catalog_entries": mhc_table.num_rows,
        "n_proteome_entries": n_proteomes_rows,
        "n_contrasts": n_contrasts_rows,
        "modality_counts_by_split": modality_counts_by_split,
        "contrast_counts_by_type": dict(sorted(contrast_counts_by_type.items())),
        "row_conservation": row_conservation,
        "tables": {
            "mhc_catalog": {
                "path": "mhc_catalog.parquet",
                "n_rows": mhc_table.num_rows,
                "n_columns": len(MHC_CATALOG_SCHEMA),
                "columns": list(MHC_CATALOG_SCHEMA.names),
                **mhc_digest,
            },
            "proteomes": {
                "path": "proteomes.parquet",
                "n_rows": n_proteomes_rows,
                "n_columns": len(PROTEOMES_SCHEMA),
                "columns": list(PROTEOMES_SCHEMA.names),
                **proteomes_digest,
            },
            "contrasts": {
                "path": "contrasts.parquet",
                "n_rows": n_contrasts_rows,
                "n_columns": len(CONTRASTS_SCHEMA),
                "columns": list(CONTRASTS_SCHEMA.names),
                **contrasts_digest,
            },
            "observations": {
                "directory": "observations",
                "partitioned_by": "modality",
                "n_rows": total_obs_rows,
                "n_columns": len(OBSERVATIONS_SCHEMA),
                "columns": list(OBSERVATIONS_SCHEMA.names),
                "files": obs_files_manifest,
            },
        },
    }
    manifest_path = out_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


# ── Per-Modality Streaming Projectors ──────────────────────────────────────


def _stream_ms_presentation(
    *,
    ms_path: Path,
    writers: Mapping[str, _ModalityStreamWriter],
    mhc_builder: MhcCatalogBuilder,
    sample_cov_by_sid: Mapping[str, Mapping[str, str]],
    sample_cov_by_pmid: Mapping[int, Mapping[str, str]],
    pmid_to_year: Mapping[int, int],
    expr_lookup: _LineExpressionLookup,
    overlap_index: _ExternalOverlapIndex,
) -> tuple[int, int]:
    pf = pq.ParquetFile(ms_path)
    n_in = 0
    n_out = 0
    row_offset = 0

    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg).to_pandas()
        n = len(df)
        if n == 0:
            continue
        n_in += n

        aset_s = (
            df["mhc_allele_set"].astype("string").fillna("").str.strip()
            if "mhc_allele_set" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        mhc_cls_raw = (
            df["mhc_class"].astype("string").fillna("").str.strip()
            if "mhc_class" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        is_untyped = aset_s.eq("").to_numpy(dtype=bool)
        is_c2 = (~is_untyped) & mhc_cls_raw.eq("II").to_numpy(dtype=bool)
        is_c1 = (~is_untyped) & (~is_c2)

        sids = (
            df["sample_id"].astype("string").fillna("").tolist()
            if "sample_id" in df.columns
            else [""] * n
        )
        pmids = [parse_pmid(v) for v in df["pmid"].tolist()] if "pmid" in df.columns else [None] * n
        years = _resolve_years_for_chunk(
            df, pmid_to_year, study_label_col=None, dataset_id_col=None
        )
        prov_ids = (
            df["provenance_id"].astype("string").fillna("").tolist()
            if "provenance_id" in df.columns
            else [""] * n
        )
        obs_ids = [
            f"ms:{row_offset + i}:{pid}" if pid else f"ms:{row_offset + i}"
            for i, pid in enumerate(prov_ids)
        ]
        row_offset += n

        splits = [
            _normalize_split_label(v)
            for v in (
                df["split_partition"].tolist() if "split_partition" in df.columns else ["train"] * n
            )
        ]
        unseen_val = [s == "validation" for s in splits]
        src_vals = (
            df["source"].astype("string").fillna("ms").str.lower().tolist()
            if "source" in df.columns
            else ["ms"] * n
        )
        ds_ids = [f"{s}_ms" if s else "ms_elution" for s in src_vals]
        bench_parts = [s if s in {"iedb", "cedar"} else "" for s in src_vals]
        peps = (
            df["peptide"].astype("string").fillna("").str.strip().str.upper()
            if "peptide" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        ov_flags = overlap_index.flags_for_peptides(peps, own_partitions=bench_parts)

        mhc_ids_list, mhc_res_list, mhc_cls_cat = _resolve_allele_column(
            aset_s, mhc_builder, is_untyped_modality=True
        )
        mhc_cls_final = [
            cat_c or normalize_mhc_class_token(raw_c) or ""
            for cat_c, raw_c in zip(mhc_cls_cat, mhc_cls_raw.tolist(), strict=False)
        ]
        mhc_cls_final = ["nonclassical" if c == "non-classical" else c for c in mhc_cls_final]

        # Pre-joined sample covariates (zero downstream samples.parquet joins!)
        sample_fields: dict[str, list[str]] = {
            k: []
            for k in (
                *MS_TEN_AXIS_COLUMNS,
                "species_apc",
                "species_mhc",
                "cell_line_name",
                "cytokines",
                "perturbation_target",
                "perturbation_mode",
                "line_key",
                "parent_line_key",
            )
        }
        ms_ev_col = (
            df["ms_id_evidence"].astype("string").fillna("").tolist()
            if "ms_id_evidence" in df.columns
            else [""] * n
        )
        row_host_sp = (
            df["host_species"].astype("string").fillna("").tolist()
            if "host_species" in df.columns
            else [""] * n
        )
        row_mhc_sp = (
            df["mhc_species"].astype("string").fillna("").tolist()
            if "mhc_species" in df.columns
            else [""] * n
        )
        for i, (sid, pmid) in enumerate(zip(sids, pmids, strict=False)):
            scov = sample_cov_by_sid.get(sid)
            pcov = sample_cov_by_pmid.get(pmid) if pmid is not None else None
            for ax in MS_TEN_AXIS_COLUMNS:
                if ax == "ms_id_evidence":
                    ev = normalize_ms_id_evidence(ms_ev_col[i])
                    if ev == "unknown" and scov is not None:
                        ev = scov.get(ax, "msms_direct")
                    sample_fields[ax].append(ev if ev != "unknown" else "msms_direct")
                else:
                    v = scov.get(ax, "unknown") if scov is not None else "unknown"
                    if v == "unknown" and pcov is not None:
                        v = pcov.get(ax, "unknown")
                    sample_fields[ax].append(v)
            sample_fields["species_apc"].append(
                (scov["species_apc"] if scov and scov.get("species_apc") else "")
                or _normalize_species_clean(row_host_sp[i])
                or _normalize_species_clean(row_mhc_sp[i])
            )
            sample_fields["species_mhc"].append(
                _normalize_species_clean(row_mhc_sp[i])
                or (scov["species_mhc"] if scov and scov.get("species_mhc") else "")
            )
            for k in (
                "cell_line_name",
                "cytokines",
                "perturbation_target",
                "perturbation_mode",
                "line_key",
                "parent_line_key",
            ):
                sample_fields[k].append(scov.get(k, "") if scov is not None else "")

        gene_id_s = (
            df["gene_id"].astype("string").fillna("")
            if "gene_id" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        gene_name_s = (
            df["gene_name"].astype("string").fillna("")
            if "gene_name" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        log2_tpm_arr = expr_lookup.lookup(
            pd.Series(sample_fields["line_key"], dtype="string"),
            pd.Series(sample_fields["parent_line_key"], dtype="string"),
            gene_id_s,
            gene_name_s,
        )

        pep_list = peps.tolist()
        ms_ptm_mods, ms_proforma, ms_has_ptm = _normalize_ptm_batch(
            pep_list,
            df["peptide_modifications"].astype("string").fillna("").tolist()
            if "peptide_modifications" in df.columns
            else None,
            existing_has_ptm=df["has_ptm"].tolist() if "has_ptm" in df.columns else None,
        )

        # Build unified columns dictionary and route cleanly into 3 disjoint modalities
        all_cols: dict[str, Any] = {
            "observation_id": obs_ids,
            "modality": [""] * n,  # set per slice below
            "endpoint": ["elution_ms"] * n,
            "study_id": df["study_id"].astype("string").fillna("").tolist()
            if "study_id" in df.columns
            else [""] * n,
            "dataset_id": ds_ids,
            "pmid": pmids,
            "reference_year": years,
            "benchmark_partition": bench_parts,
            "external_overlap_flags": ov_flags,
            "run_group_id": sids,
            "source_record_id": df["assay_iri"].astype("string").fillna("").tolist()
            if "assay_iri" in df.columns
            else prov_ids,
            "split": splits,
            "unseen_study_val": unseen_val,
            "peptide": pep_list,
            "wt_peptide": [""] * n,
            "peptide_proforma": ms_proforma,
            "peptide_modifications": ms_ptm_mods,
            "has_ptm": ms_has_ptm,
            "source_n": df["n_flank"].astype("string").fillna("").tolist()
            if "n_flank" in df.columns
            else [""] * n,
            "source_c": df["c_flank"].astype("string").fillna("").tolist()
            if "c_flank" in df.columns
            else [""] * n,
            "n_terminus": [None] * n,
            "c_terminus": [None] * n,
            "proteome_id": df["proteome_id"].astype("string").fillna("").tolist()
            if "proteome_id" in df.columns
            else [""] * n,
            "source_protein": df["protein_id"].astype("string").fillna("").tolist()
            if "protein_id" in df.columns
            else [""] * n,
            "gene_id": gene_id_s.tolist(),
            "gene_name": gene_name_s.tolist(),
            "line_key": sample_fields["line_key"],
            "parent_line_key": sample_fields["parent_line_key"],
            "source_log2_tpm": log2_tpm_arr,
            "mhc_ids": mhc_ids_list,
            "mhc_class": mhc_cls_final,
            "mhc_resolution_status": mhc_res_list,
            "value": np.ones(n, dtype=np.float64),
            "qualifier": ["="] * n,
            "unit": ["binary"] * n,
            "value_status": ["observed"] * n,
            "is_below_lod": [False] * n,
            "lod_value": np.full(n, np.nan, dtype=np.float64),
            "precursor_charge": [None] * n,
            "species_apc": sample_fields["species_apc"],
            "species_mhc": sample_fields["species_mhc"],
            "species_antigen": [
                _normalize_species_clean(v)
                for v in (
                    df["source_organism"].tolist() if "source_organism" in df.columns else [""] * n
                )
            ],
            "assay_preparation": ["cellular"] * n,
            "assay_mechanism": ["mass_spectrometry"] * n,
            "assay_detector": ["lc_ms_ms"] * n,
            "delivery_mode": ["endogenous"] * n,
            "temperature_c": np.full(n, np.nan, dtype=np.float32),
            "ph": np.full(n, np.nan, dtype=np.float32),
            "incubation_time_min": np.full(n, np.nan, dtype=np.float32),
            "unit_review_status": [""] * n,
            **{ax: sample_fields[ax] for ax in MS_TEN_AXIS_COLUMNS},
            "processing_pathway": df["processing_pathway"].astype("string").fillna("").tolist()
            if "processing_pathway" in df.columns
            else ["endogenous_whole_cell"] * n,
            "active_machinery": df["active_machinery"].astype("string").fillna("").tolist()
            if "active_machinery" in df.columns
            else [""] * n,
            "absent_machinery": df["absent_machinery"].astype("string").fillna("").tolist()
            if "absent_machinery" in df.columns
            else [""] * n,
            "cytokines": sample_fields["cytokines"],
            "cell_line_name": sample_fields["cell_line_name"],
            "perturbation_target": sample_fields["perturbation_target"],
            "perturbation_mode": sample_fields["perturbation_mode"],
            "coreceptor": [""] * n,
            "receptor_gene": [""] * n,
            "tcell_assay_family": [""] * n,
            "in_vivo_exposure": [""] * n,
            "apc_context": [""] * n,
            "antigen_origin": [""] * n,
            "tcr_alpha": [""] * n,
            "tcr_beta": [""] * n,
            "host_mhc_genotype": [""] * n,
        }

        full_tbl = _dict_to_observations_table(all_cols, n)
        for mod_name, mask in (
            ("class1_elution_ms", is_c1),
            ("class2_elution_ms", is_c2),
            ("untyped_elution_ms", is_untyped),
        ):
            if not mask.any():
                continue
            sub = full_tbl.filter(pa.array(mask))
            mod_idx = OBSERVATIONS_SCHEMA.get_field_index("modality")
            sub = sub.set_column(
                mod_idx,
                OBSERVATIONS_SCHEMA.field(mod_idx),
                pa.array([mod_name] * sub.num_rows, type=pa.string()),
            )
            writers[mod_name].write_table(sub)
            n_out += sub.num_rows
        del df, full_tbl
    return n_in, n_out


def _stream_binding_or_stability(
    *,
    path: Path,
    is_stability: bool,
    writer: _ModalityStreamWriter,
    mhc_builder: MhcCatalogBuilder,
    pmid_to_year: Mapping[int, int],
    overlap_index: _ExternalOverlapIndex,
    emitted_provenance_ids: set[str] | None = None,
    study_split_map: dict[str, str] | None = None,
) -> tuple[int, int]:
    pf = pq.ParquetFile(path)
    n_in = 0
    n_out = 0
    prefix = "stab" if is_stability else "ba"
    row_offset = 0

    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg).to_pandas()
        n = len(df)
        if n == 0:
            continue
        n_in += n

        # Use mutant construct name when is_mutant_mhc is True so mutant gets its distinct mhc_id (#1724)
        aset_s = (
            df["mhc_allele_set"].astype("string").fillna("").str.strip()
            if "mhc_allele_set" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        if "is_mutant_mhc" in df.columns and "reported_mhc_construct" in df.columns:
            is_mut = coerce_nullable_boolean_series(df["is_mutant_mhc"]).fillna(False)
            mut_c = df["reported_mhc_construct"].astype("string").fillna("").str.strip()
            aset_eff = aset_s.where(~(is_mut & mut_c.ne("")), mut_c)
        else:
            aset_eff = aset_s

        mhc_ids_list, mhc_res_list, mhc_cls_cat = _resolve_allele_column(aset_eff, mhc_builder)
        raw_cls = (
            df["mhc_class"].astype("string").fillna("").tolist()
            if "mhc_class" in df.columns
            else [""] * n
        )
        mhc_cls_final = [
            "nonclassical"
            if (cat_c or normalize_mhc_class_token(rc)) == "non-classical"
            else (cat_c or normalize_mhc_class_token(rc) or "")
            for cat_c, rc in zip(mhc_cls_cat, raw_cls, strict=False)
        ]

        pmids = [parse_pmid(v) for v in df["pmid"].tolist()] if "pmid" in df.columns else [None] * n
        years = _resolve_years_for_chunk(
            df, pmid_to_year, study_label_col=None, dataset_id_col=None
        )
        ev_ids = (
            df["evidence_row_id"].astype("string").fillna("").tolist()
            if "evidence_row_id" in df.columns
            else [""] * n
        )
        obs_ids = [
            f"{prefix}:{row_offset + i}:{eid}" if eid else f"{prefix}:{row_offset + i}"
            for i, eid in enumerate(ev_ids)
        ]
        row_offset += n

        splits = [
            _normalize_split_label(v)
            for v in (
                df["split_partition"].tolist() if "split_partition" in df.columns else ["train"] * n
            )
        ]
        if emitted_provenance_ids is not None and "provenance_id" in df.columns:
            for pid_v in df["provenance_id"].astype("string").fillna("").tolist():
                if pid_v:
                    emitted_provenance_ids.add(pid_v)
        if study_split_map is not None and "study_id" in df.columns:
            for sid_v, sp_v in zip(
                df["study_id"].astype("string").fillna("").tolist(), splits, strict=False
            ):
                if sid_v:
                    study_split_map.setdefault(sid_v, sp_v)
        msrc = (
            df["measurement_source"].astype("string").fillna("").str.lower().tolist()
            if "measurement_source" in df.columns
            else [""] * n
        )
        bp_raw = (
            df["benchmark_partition"].astype("string").fillna("").str.strip().tolist()
            if "benchmark_partition" in df.columns
            else [""] * n
        )
        bench_parts = [bp or src for bp, src in zip(bp_raw, msrc, strict=False)]
        ds_ids = [
            f"{s}_{'stability' if is_stability else 'binding'}"
            if s
            else ("pmhc_stability" if is_stability else "binding_affinity")
            for s in msrc
        ]
        peps = (
            df["peptide"].astype("string").fillna("").str.strip().str.upper()
            if "peptide" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        ov_flags = overlap_index.flags_for_peptides(peps, own_partitions=bench_parts)

        vals = (
            pd.to_numeric(df["measurement_value"], errors="coerce").to_numpy(dtype=np.float64)
            if "measurement_value" in df.columns
            else np.full(n, np.nan, dtype=np.float64)
        )
        vstat = (
            df["value_status"].astype("string").fillna("observed").tolist()
            if "value_status" in df.columns
            else ["observed"] * n
        )
        is_lod = [vs in {"below_lod", "below_lloq"} for vs in vstat]

        prep_col = (
            df["reviewed_preparation"].astype("string").fillna("")
            if "reviewed_preparation" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        if "assay_preparation" in df.columns:
            ap = df["assay_preparation"].astype("string").fillna("")
            prep_col = prep_col.where(prep_col.ne(""), ap)
        prep_vals = [p if p else "unknown" for p in prep_col.tolist()]

        mech_vals = [
            m or "unknown"
            for m in (
                df["reviewed_mechanism"].astype("string").fillna("").tolist()
                if "reviewed_mechanism" in df.columns
                else [""] * n
            )
        ]
        det_vals = [
            d or "unknown"
            for d in (
                df["reviewed_detector"].astype("string").fillna("").tolist()
                if "reviewed_detector" in df.columns
                else [""] * n
            )
        ]
        temp_arr = (
            pd.to_numeric(df["assay_temperature_c"], errors="coerce").to_numpy(dtype=np.float32)
            if "assay_temperature_c" in df.columns
            else np.full(n, np.nan, dtype=np.float32)
        )
        ph_arr = (
            pd.to_numeric(df["assay_ph"], errors="coerce").to_numpy(dtype=np.float32)
            if "assay_ph" in df.columns
            else np.full(n, np.nan, dtype=np.float32)
        )
        mhc_sp = [
            _normalize_species_clean(v)
            for v in (df["mhc_species"].tolist() if "mhc_species" in df.columns else [""] * n)
        ]
        b_pep_list = peps.tolist()
        b_ptm_mods, b_proforma, b_has_ptm = _normalize_ptm_batch(
            b_pep_list,
            df["peptide_modifications"].astype("string").fillna("").tolist()
            if "peptide_modifications" in df.columns
            else None,
            existing_has_ptm=df["has_ptm"].tolist() if "has_ptm" in df.columns else None,
        )

        cols: dict[str, Any] = {
            "observation_id": obs_ids,
            "modality": ["binding_and_stability"] * n,
            "endpoint": df["measurement_kind"]
            .astype("string")
            .fillna("pmhc_stability" if is_stability else "binding_affinity")
            .tolist()
            if "measurement_kind" in df.columns
            else ["pmhc_stability" if is_stability else "binding_affinity"] * n,
            "study_id": df["study_id"].astype("string").fillna("").tolist()
            if "study_id" in df.columns
            else [""] * n,
            "dataset_id": ds_ids,
            "pmid": pmids,
            "reference_year": years,
            "benchmark_partition": bench_parts,
            "external_overlap_flags": ov_flags,
            "run_group_id": df["study_id"].astype("string").fillna("").tolist()
            if "study_id" in df.columns
            else [""] * n,
            "source_record_id": df["source_record_id"].astype("string").fillna("").tolist()
            if "source_record_id" in df.columns
            else ev_ids,
            "split": splits,
            "unseen_study_val": [s == "validation" for s in splits],
            "peptide": b_pep_list,
            "wt_peptide": [""] * n,
            "peptide_proforma": b_proforma,
            "peptide_modifications": b_ptm_mods,
            "has_ptm": b_has_ptm,
            "mhc_ids": mhc_ids_list,
            "mhc_class": mhc_cls_final,
            "mhc_resolution_status": mhc_res_list,
            "value": vals,
            "qualifier": df["measurement_inequality"].astype("string").fillna("").tolist()
            if "measurement_inequality" in df.columns
            else [""] * n,
            "unit": df["measurement_unit"].astype("string").fillna("").tolist()
            if "measurement_unit" in df.columns
            else [""] * n,
            "value_status": vstat,
            "is_below_lod": is_lod,
            "lod_value": np.full(n, np.nan, dtype=np.float64),
            "species_apc": mhc_sp,
            "species_mhc": mhc_sp,
            "species_antigen": [""] * n,
            "assay_preparation": prep_vals,
            "assay_mechanism": mech_vals,
            "assay_detector": det_vals,
            "delivery_mode": ["peptide"] * n,
            "temperature_c": temp_arr,
            "ph": ph_arr,
            "incubation_time_min": np.full(n, np.nan, dtype=np.float32),
            "unit_review_status": df["unit_review_status"].astype("string").fillna("").tolist()
            if "unit_review_status" in df.columns
            else [""] * n,
            **{ax: ["unknown"] * n for ax in MS_TEN_AXIS_COLUMNS},
            "processing_pathway": df["processing_pathway"].astype("string").fillna("").tolist()
            if "processing_pathway" in df.columns
            else [""] * n,
            "active_machinery": df["active_machinery"].astype("string").fillna("").tolist()
            if "active_machinery" in df.columns
            else [""] * n,
            "absent_machinery": df["absent_machinery"].astype("string").fillna("").tolist()
            if "absent_machinery" in df.columns
            else [""] * n,
        }
        tbl = _dict_to_observations_table(cols, n)
        writer.write_table(tbl)
        n_out += tbl.num_rows
        del df, tbl
    return n_in, n_out


def _deterministic_study_split(study_id: str) -> str:
    """Deterministic (0.8 / 0.1 / 0.1) study-level split fallback for qualitative-only studies."""
    digest = hashlib.sha256(f"hitlist-training-corpus-v1:{study_id}".encode()).digest()
    frac = int.from_bytes(digest[:8], "big") / float(1 << 64)
    if frac < 0.8:
        return "train"
    if frac < 0.9:
        return "validation"
    return "test"


def _parse_qual_binding_method(method_raw: str) -> tuple[str, str, str]:
    """Derive (assay_preparation, assay_mechanism, assay_detector) from IEDB assay_method text."""
    low = method_raw.lower()
    if "purified" in low:
        prep = "purified"
    elif "cellular" in low or "cell" in low:
        prep = "cellular"
    elif "lysate" in low:
        prep = "lysate"
    else:
        prep = "unknown"

    if "competitive" in low or "competition" in low:
        mech = "competitive"
    elif "direct" in low:
        mech = "direct"
    elif "refold" in low:
        mech = "refolding"
    elif "exchange" in low:
        mech = "peptide_exchange"
    else:
        mech = "unknown"

    if "radioactiv" in low:
        det = "radioactivity"
    elif "fluorescen" in low:
        det = "fluorescence"
    elif "mass spec" in low or "lc-ms" in low or "lc/ms" in low:
        det = "mass_spectrometry"
    elif "elisa" in low or "absorbance" in low:
        det = "elisa"
    elif "luminescen" in low:
        det = "luminescence"
    else:
        det = "unknown"
    return prep, mech, det


def _stream_qualitative_binding(
    *,
    path: Path,
    writer: _ModalityStreamWriter,
    mhc_builder: MhcCatalogBuilder,
    pmid_to_year: Mapping[int, int],
    overlap_index: _ExternalOverlapIndex,
    emitted_provenance_ids: set[str],
    study_split_map: dict[str, str],
) -> tuple[int, int]:
    """Stream non-quantitative IEDB/CEDAR qualitative binding rows into binding_and_stability (#1733)."""
    pf = pq.ParquetFile(path)
    avail = set(pf.schema_arrow.names)
    want_cols = [
        c
        for c in (
            "provenance_id",
            "source",
            "mhc_class",
            "mhc_species",
            "mhc_restriction",
            "mhc_allele_set",
            "peptide",
            "peptide_modifications",
            "has_ptm",
            "is_non_peptide_ligand",
            "qualitative_measurement",
            "quantitative_value",
            "assay_method",
            "assay_iri",
            "reference_iri",
            "pmid",
            "reference_year",
            "benchmark_partition",
            "split_partition",
            "study_id",
        )
        if c in avail
    ]
    n_in = 0
    n_out = 0
    row_offset = 0
    ptm_cache: dict[tuple[str, str], tuple[str, str, bool | None]] = {}
    method_cache: dict[str, tuple[str, str, str]] = {}

    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=want_cols).to_pandas()
        if df.empty:
            continue
        mask = pd.Series(True, index=df.index, dtype=bool)
        if "quantitative_value" in df.columns:
            mask &= pd.to_numeric(df["quantitative_value"], errors="coerce").isna()
        if "is_non_peptide_ligand" in df.columns:
            mask &= ~coerce_nullable_boolean_series(df["is_non_peptide_ligand"]).fillna(False)
        if "qualitative_measurement" in df.columns:
            q_ser = df["qualitative_measurement"].astype("string").fillna("").str.strip()
            mask &= q_ser.isin(_QUALITATIVE_BINDING_VALID)
        else:
            continue
        if "peptide" in df.columns:
            mask &= df["peptide"].astype("string").fillna("").str.strip().ne("")
        else:
            continue
        if "provenance_id" in df.columns and emitted_provenance_ids:
            pid_ser = df["provenance_id"].astype("string").fillna("").str.strip()
            mask &= ~pid_ser.isin(emitted_provenance_ids)

        sub = df.loc[mask].reset_index(drop=True)
        n = len(sub)
        if n == 0:
            continue
        n_in += n

        aset_s = (
            sub["mhc_allele_set"].astype("string").fillna("").str.strip()
            if "mhc_allele_set" in sub.columns
            else pd.Series("", index=sub.index, dtype="string")
        )
        if "mhc_restriction" in sub.columns:
            rest_s = sub["mhc_restriction"].astype("string").fillna("").str.strip()
            aset_eff = aset_s.where(aset_s.ne(""), rest_s)
        else:
            aset_eff = aset_s

        mhc_ids_list, mhc_res_list, mhc_cls_cat = _resolve_allele_column(aset_eff, mhc_builder)
        raw_cls = (
            sub["mhc_class"].astype("string").fillna("").tolist()
            if "mhc_class" in sub.columns
            else [""] * n
        )
        mhc_cls_final = [
            "nonclassical"
            if (cat_c or normalize_mhc_class_token(rc)) == "non-classical"
            else (cat_c or normalize_mhc_class_token(rc) or "")
            for cat_c, rc in zip(mhc_cls_cat, raw_cls, strict=False)
        ]

        pmids = (
            [parse_pmid(v) for v in sub["pmid"].tolist()] if "pmid" in sub.columns else [None] * n
        )
        years = _resolve_years_for_chunk(
            sub, pmid_to_year, study_label_col=None, dataset_id_col=None
        )
        src_l = (
            sub["source"].astype("string").fillna("iedb").str.lower().tolist()
            if "source" in sub.columns
            else ["iedb"] * n
        )
        ref_l = (
            sub["reference_iri"].astype("string").fillna("").tolist()
            if "reference_iri" in sub.columns
            else [""] * n
        )
        if "study_id" in sub.columns:
            study_ids = sub["study_id"].astype("string").fillna("").tolist()
        else:
            study_ids = [
                f"pmid:{p}" if p is not None else (r or f"dataset:{s}_qualitative_binding")
                for p, r, s in zip(pmids, ref_l, src_l, strict=False)
            ]

        if "split_partition" in sub.columns:
            splits = [_normalize_split_label(v) for v in sub["split_partition"].tolist()]
        else:
            splits = []
            for sid in study_ids:
                sp = study_split_map.get(sid)
                if sp is None:
                    sp = _deterministic_study_split(sid)
                    study_split_map[sid] = sp
                splits.append(sp)

        pids = (
            sub["provenance_id"].astype("string").fillna("").tolist()
            if "provenance_id" in sub.columns
            else [""] * n
        )
        airis = (
            sub["assay_iri"].astype("string").fillna("").tolist()
            if "assay_iri" in sub.columns
            else [""] * n
        )
        obs_ids = [
            f"qba:{row_offset + i}:{pid}" if pid else f"qba:{row_offset + i}"
            for i, pid in enumerate(pids)
        ]
        row_offset += n

        peps = sub["peptide"].astype("string").fillna("").str.strip().str.upper()
        pep_list = peps.tolist()
        bp_raw = (
            sub["benchmark_partition"].astype("string").fillna("").str.strip().tolist()
            if "benchmark_partition" in sub.columns
            else [""] * n
        )
        ov_flags = overlap_index.flags_for_peptides(peps, own_partitions=bp_raw)

        qual_vals = sub["qualitative_measurement"].astype("string").fillna("").str.strip().tolist()
        vals = np.array(
            [1.0 if q in _QUALITATIVE_BINDING_POSITIVE else 0.0 for q in qual_vals],
            dtype=np.float64,
        )
        vstat = [
            "positive" if q in _QUALITATIVE_BINDING_POSITIVE else "negative" for q in qual_vals
        ]

        prep_vals: list[str] = []
        mech_vals: list[str] = []
        det_vals: list[str] = []
        pways: list[str] = []
        methods = (
            sub["assay_method"].astype("string").fillna("").tolist()
            if "assay_method" in sub.columns
            else [""] * n
        )
        for m_str in methods:
            parsed = method_cache.get(m_str)
            if parsed is None:
                parsed = _parse_qual_binding_method(m_str)
                method_cache[m_str] = parsed
            pr, mc, dt = parsed
            prep_vals.append(pr)
            mech_vals.append(mc)
            det_vals.append(dt)
            pways.append("purified_mhc_binding" if pr == "purified" else "cellular_mhc_binding")

        q_ptm_mods, q_proforma, q_has_ptm = _normalize_ptm_batch(
            pep_list,
            sub["peptide_modifications"].astype("string").fillna("").tolist()
            if "peptide_modifications" in sub.columns
            else None,
            existing_has_ptm=sub["has_ptm"].tolist() if "has_ptm" in sub.columns else None,
            cache=ptm_cache,
        )
        mhc_sp = [
            _normalize_species_clean(v)
            for v in (sub["mhc_species"].tolist() if "mhc_species" in sub.columns else [""] * n)
        ]

        cols: dict[str, Any] = {
            "observation_id": obs_ids,
            "modality": ["binding_and_stability"] * n,
            "endpoint": ["qualitative_binding"] * n,
            "study_id": study_ids,
            "dataset_id": [
                f"{s}_qualitative_binding" if s else "qualitative_binding" for s in src_l
            ],
            "pmid": pmids,
            "reference_year": years,
            "benchmark_partition": bp_raw,
            "external_overlap_flags": ov_flags,
            "run_group_id": study_ids,
            "source_record_id": [a or pid for a, pid in zip(airis, pids, strict=False)],
            "split": splits,
            "unseen_study_val": [s == "validation" for s in splits],
            "peptide": pep_list,
            "wt_peptide": [""] * n,
            "peptide_proforma": q_proforma,
            "peptide_modifications": q_ptm_mods,
            "has_ptm": q_has_ptm,
            "mhc_ids": mhc_ids_list,
            "mhc_class": mhc_cls_final,
            "mhc_resolution_status": mhc_res_list,
            "value": vals,
            "qualifier": ["="] * n,
            "unit": ["binary"] * n,
            "value_status": vstat,
            "is_below_lod": [False] * n,
            "lod_value": np.full(n, np.nan, dtype=np.float64),
            "species_apc": mhc_sp,
            "species_mhc": mhc_sp,
            "species_antigen": [""] * n,
            "assay_preparation": prep_vals,
            "assay_mechanism": mech_vals,
            "assay_detector": det_vals,
            "delivery_mode": ["peptide"] * n,
            "temperature_c": np.full(n, np.nan, dtype=np.float32),
            "ph": np.full(n, np.nan, dtype=np.float32),
            "incubation_time_min": np.full(n, np.nan, dtype=np.float32),
            "unit_review_status": [""] * n,
            **{ax: ["unknown"] * n for ax in MS_TEN_AXIS_COLUMNS},
            "processing_pathway": pways,
        }
        tbl = _dict_to_observations_table(cols, n)
        writer.write_table(tbl)
        n_out += tbl.num_rows
        del df, sub, tbl
    return n_in, n_out


def _stream_tcell_immunogenicity(
    *,
    path: Path,
    writer: _ModalityStreamWriter,
    mhc_builder: MhcCatalogBuilder,
    pmid_to_year: Mapping[int, int],
    overlap_index: _ExternalOverlapIndex,
    flank_lookup: _PeptideFlankLookup | None = None,
    study_split_map: Mapping[str, str] | None = None,
    pmid_split_map: Mapping[int, str] | None = None,
    split_fractions: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: str = "hitlist-training-corpus-v1",
) -> tuple[int, int]:
    pf = pq.ParquetFile(path)
    n_in = 0
    n_out = 0
    row_offset = 0

    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg).to_pandas()
        n = len(df)
        if n == 0:
            continue
        n_in += n

        aset_raw = (
            df["mhc_allele_set"].astype("string").fillna("").str.strip()
            if "mhc_allele_set" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        mallele_raw = (
            df["mhc_allele"].astype("string").fillna("").str.strip()
            if "mhc_allele" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        host_mhc_raw = (
            df["host_mhc_genotype"].astype("string").fillna("").str.strip()
            if "host_mhc_genotype" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        is_pred_l = (
            _flag_values(df["is_predicted_restriction"])
            if "is_predicted_restriction" in df.columns
            else [False] * n
        )
        # Fallback chain: mhc_allele_set -> mhc_allele -> host_mhc_genotype (never promote predicted-only rows)
        aset_eff = pd.Series(
            [
                a or m or ("" if pred is True else h)
                for a, m, h, pred in zip(
                    aset_raw.tolist(),
                    mallele_raw.tolist(),
                    host_mhc_raw.tolist(),
                    is_pred_l,
                    strict=False,
                )
            ],
            index=df.index,
            dtype="string",
        )
        mhc_ids_list, mhc_res_list, mhc_cls_cat = _resolve_allele_column(
            aset_eff, mhc_builder, is_untyped_modality=True
        )
        raw_cls = (
            df["mhc_class"].astype("string").fillna("").tolist()
            if "mhc_class" in df.columns
            else (
                df["reported_mhc_class"].astype("string").fillna("").tolist()
                if "reported_mhc_class" in df.columns
                else [""] * n
            )
        )
        corec_list = (
            df["coreceptor"].astype("string").fillna("").tolist()
            if "coreceptor" in df.columns
            else [""] * n
        )
        mhc_cls_final: list[str] = []
        for cat_c, rc, cr in zip(mhc_cls_cat, raw_cls, corec_list, strict=False):
            c = cat_c or normalize_mhc_class_token(rc)
            if not c:
                cr_up = cr.strip().upper()
                if cr_up == "CD8":
                    c = "I"
                elif cr_up == "CD4":
                    c = "II"
            mhc_cls_final.append("nonclassical" if c == "non-classical" else (c or ""))

        pmid_col = "pmid" if "pmid" in df.columns else "reference_pmid"
        pmids = (
            [parse_pmid(v) for v in df[pmid_col].tolist()] if pmid_col in df.columns else [None] * n
        )
        years = _resolve_years_for_chunk(
            df,
            pmid_to_year,
            pmid_col=pmid_col,
            study_label_col=None,
            dataset_id_col="source_dataset",
        )
        ex_ids = (
            df["example_id"].astype("string").fillna("").tolist()
            if "example_id" in df.columns
            else [""] * n
        )
        obs_ids = [
            f"tc:{row_offset + i}:{eid}" if eid else f"tc:{row_offset + i}"
            for i, eid in enumerate(ex_ids)
        ]
        row_offset += n

        src_ds = (
            df["source_dataset"].astype("string").fillna("iedb_tcell").tolist()
            if "source_dataset" in df.columns
            else ["iedb_tcell"] * n
        )
        study_ids = (
            df["study_id"].astype("string").fillna("").tolist()
            if "study_id" in df.columns
            else [
                f"pmid:{p}" if p is not None else f"dataset:{ds}"
                for p, ds in zip(pmids, src_ds, strict=False)
            ]
        )
        if "split_partition" in df.columns:
            splits = [_normalize_split_label(v) for v in df["split_partition"].tolist()]
        else:
            splits = []
            for pm, sid_v in zip(pmids, study_ids, strict=False):
                sp_hit = (
                    pmid_split_map.get(pm) if (pmid_split_map and pm is not None) else None
                ) or (study_split_map.get(sid_v) if study_split_map else None)
                if sp_hit is None:
                    grp = f"pmid:{pm}" if pm is not None else (sid_v or "tcell")
                    sp_hit = _deterministic_split_for_group(
                        grp, split_fractions=split_fractions, seed=seed
                    )
                splits.append(sp_hit)
        bench_parts = [s.lower() if s.lower() in {"iedb", "cedar"} else s for s in src_ds]
        peps = (
            df["peptide"].astype("string").fillna("").str.strip().str.upper()
            if "peptide" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        ov_flags = overlap_index.flags_for_peptides(peps, own_partitions=bench_parts)

        # Numeric target value: 1.0 positive / 0.0 negative (binary immunogenicity)
        tvals = df["target_value"].tolist() if "target_value" in df.columns else [None] * n
        vals = np.array(
            [1.0 if v is True else (0.0 if v is False else np.nan) for v in tvals],
            dtype=np.float64,
        )
        vstat = [
            "positive" if v is True else ("negative" if v is False else "unknown") for v in tvals
        ]

        deliv_primary = (
            df["antigen_delivery"].astype("string").fillna("").tolist()
            if "antigen_delivery" in df.columns
            else [""] * n
        )
        deliv_mode = (
            df["antigen_delivery_mode"].astype("string").fillna("").tolist()
            if "antigen_delivery_mode" in df.columns
            else [""] * n
        )
        deliv_raw = [d1 or d2 for d1, d2 in zip(deliv_primary, deliv_mode, strict=False)]
        deliv_map = {
            "preformed_pmhc_multimer": "preformed_pmhc",
            "exogenous_peptide": "peptide",
            "whole_protein_or_organism": "protein",
            "endogenous": "endogenous",
            "endogenous_processed": "endogenous",
        }
        deliv = [deliv_map.get(d, "unknown") for d in deliv_raw]
        fam = (
            df["immunogenicity_modality"].astype("string").fillna("").tolist()
            if "immunogenicity_modality" in df.columns
            else (
                df["assay_family"].astype("string").fillna("tcell_immunogenicity").tolist()
                if "assay_family" in df.columns
                else ["tcell_immunogenicity"] * n
            )
        )
        sp_ant = [
            _normalize_species_clean(v)
            for v in (
                df["epitope_source_organism"].tolist()
                if "epitope_source_organism" in df.columns
                else [""] * n
            )
        ]
        pep_list = peps.tolist()
        if flank_lookup is not None and flank_lookup.ready:
            f_sn, f_sc, f_nt, f_ct, f_pid, f_prot, f_gid, f_gname = flank_lookup.lookup_batch(
                pep_list, sp_ant
            )
        else:
            f_sn, f_sc = [""] * n, [""] * n
            f_nt, f_ct = [None] * n, [None] * n
            f_pid, f_prot, f_gid, f_gname = [""] * n, [""] * n, [""] * n, [""] * n
        cols: dict[str, Any] = {
            "observation_id": obs_ids,
            "modality": ["tcell_and_tcr"] * n,
            "endpoint": [f or "tcell_immunogenicity" for f in fam],
            "study_id": study_ids,
            "dataset_id": src_ds,
            "pmid": pmids,
            "reference_year": years,
            "benchmark_partition": bench_parts,
            "external_overlap_flags": ov_flags,
            "run_group_id": df["study_group_id"].astype("string").fillna("").tolist()
            if "study_group_id" in df.columns
            else study_ids,
            "source_record_id": df["source_assay_id"].astype("string").fillna("").tolist()
            if "source_assay_id" in df.columns
            else ex_ids,
            "split": splits,
            "unseen_study_val": [s == "validation" for s in splits],
            "peptide": pep_list,
            "wt_peptide": df["wt_peptide"].astype("string").fillna("").tolist()
            if "wt_peptide" in df.columns
            else [""] * n,
            "peptide_proforma": [p.upper() if p else "" for p in pep_list],
            "peptide_modifications": [""] * n,
            "has_ptm": [False if p else None for p in pep_list],
            "source_n": f_sn,
            "source_c": f_sc,
            "n_terminus": f_nt,
            "c_terminus": f_ct,
            "proteome_id": f_pid,
            "source_protein": f_prot,
            "gene_id": f_gid,
            "gene_name": f_gname,
            "mhc_ids": mhc_ids_list,
            "mhc_class": mhc_cls_final,
            "mhc_resolution_status": mhc_res_list,
            "value": vals,
            "qualifier": ["="] * n,
            "unit": ["binary"] * n,
            "value_status": vstat,
            "is_below_lod": [False] * n,
            "species_apc": [
                _normalize_species_clean(v)
                for v in (df["host_species"].tolist() if "host_species" in df.columns else [""] * n)
            ],
            "species_mhc": [
                _normalize_species_clean(v)
                for v in (df["mhc_species"].tolist() if "mhc_species" in df.columns else [""] * n)
            ],
            "species_antigen": sp_ant,
            "assay_preparation": [
                "purified" if d == "preformed_pmhc" else "cellular" for d in deliv
            ],
            "assay_mechanism": [
                "multimer" if d == "preformed_pmhc" else "cellular_activation" for d in deliv
            ],
            "assay_detector": [
                "flow_cytometry" if d == "preformed_pmhc" else "unknown" for d in deliv
            ],
            "delivery_mode": deliv,
            **{ax: ["unknown"] * n for ax in MS_TEN_AXIS_COLUMNS},
            "processing_pathway": df["processing_pathway"].astype("string").fillna("").tolist()
            if "processing_pathway" in df.columns
            else [""] * n,
            "coreceptor": df["coreceptor"].astype("string").fillna("").tolist()
            if "coreceptor" in df.columns
            else [""] * n,
            "receptor_gene": df["receptor_gene"].astype("string").fillna("").tolist()
            if "receptor_gene" in df.columns
            else [""] * n,
            "tcell_assay_family": df["assay_family"].astype("string").fillna("").tolist()
            if "assay_family" in df.columns
            else fam,
            "in_vivo_exposure": df["in_vivo_exposure"].astype("string").fillna("").tolist()
            if "in_vivo_exposure" in df.columns
            else [""] * n,
            "apc_context": df["apc_context"].astype("string").fillna("").tolist()
            if "apc_context" in df.columns
            else [""] * n,
            "antigen_origin": df["antigen_origin"].astype("string").fillna("").tolist()
            if "antigen_origin" in df.columns
            else [""] * n,
            "effector_tcr_name": df["effector_tcr_name"].astype("string").fillna("").tolist()
            if "effector_tcr_name" in df.columns
            else [""] * n,
            "tcr_alpha": df["tcr_alpha"].astype("string").fillna("").tolist()
            if "tcr_alpha" in df.columns
            else [""] * n,
            "tcr_beta": df["tcr_beta"].astype("string").fillna("").tolist()
            if "tcr_beta" in df.columns
            else [""] * n,
            "host_mhc_genotype": df["host_mhc_genotype"].astype("string").fillna("").tolist()
            if "host_mhc_genotype" in df.columns
            else [""] * n,
        }
        tbl = _dict_to_observations_table(cols, n)
        writer.write_table(tbl)
        n_out += tbl.num_rows
        del df, tbl
    return n_in, n_out


def _stream_processing_assays(
    *,
    substrates: SubstrateIndex,
    path: Path,
    writers: Mapping[str, _ModalityStreamWriter],
    mhc_builder: MhcCatalogBuilder,
    pmid_to_year: Mapping[int, int],
    overlap_index: _ExternalOverlapIndex,
    contrast_collector: list[pd.DataFrame],
) -> tuple[int, int]:
    pf = pq.ParquetFile(path)
    n_in = 0
    n_out = 0
    row_offset = 0

    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg).to_pandas()
        n = len(df)
        if n == 0:
            continue
        n_in += n

        ds_s = (
            df["dataset_id"].astype("string").fillna("")
            if "dataset_id" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        pway_s = (
            df["processing_pathway"].astype("string").fillna("")
            if "processing_pathway" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        mkind_s = (
            df["measurement_kind"].astype("string").fillna("")
            if "measurement_kind" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        ef_s = (
            df["effector_receptor_family"].astype("string").fillna("").str.lower()
            if "effector_receptor_family" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )

        is_yeast = (
            mkind_s.eq("yeast_display_mhc_binding") | ds_s.isin(_YEAST_DISPLAY_DATASETS)
        ).to_numpy(dtype=bool)
        nk_raw = (
            pway_s.isin({"innate_receptor_binding", "innate_receptor_activation"})
            | ef_s.isin({"kir", "nkg2a_cd94", "nkg2c_cd94", "lilrb"})
        ).to_numpy(dtype=bool)
        is_nk = (~is_yeast) & nk_raw
        is_proc = (~is_yeast) & (~is_nk)

        aset_s = (
            df["mhc_allele_set"].astype("string").fillna("").str.strip()
            if "mhc_allele_set" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        mhc_ids_list, mhc_res_list, mhc_cls_cat = _resolve_allele_column(
            aset_s, mhc_builder, is_untyped_modality=True
        )
        raw_cls = (
            df["mhc_class"].astype("string").fillna("").tolist()
            if "mhc_class" in df.columns
            else [""] * n
        )
        mhc_cls_final = [
            "nonclassical"
            if (cat_c or normalize_mhc_class_token(rc)) == "non-classical"
            else (cat_c or normalize_mhc_class_token(rc) or "")
            for cat_c, rc in zip(mhc_cls_cat, raw_cls, strict=False)
        ]

        pmids = [parse_pmid(v) for v in df["pmid"].tolist()] if "pmid" in df.columns else [None] * n
        years = _resolve_years_for_chunk(df, pmid_to_year)
        rec_ids = (
            df["assay_record_id"].astype("string").fillna("").tolist()
            if "assay_record_id" in df.columns
            else [""] * n
        )
        obs_ids = [
            f"pa:{row_offset + i}:{rid}" if rid else f"pa:{row_offset + i}"
            for i, rid in enumerate(rec_ids)
        ]
        row_offset += n

        splits = [
            _normalize_split_label(v)
            for v in (
                df["split_partition"].tolist() if "split_partition" in df.columns else ["train"] * n
            )
        ]
        ds_list = ds_s.tolist()
        bench_parts = [
            d if d in {"deeptap_2023_tap_classification", "peters_2003_tap_affinity"} else ""
            for d in ds_list
        ]
        peps = (
            df["peptide"].astype("string").fillna("").str.strip().str.upper()
            if "peptide" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        ov_flags = overlap_index.flags_for_peptides(peps, own_partitions=bench_parts)

        vals = (
            pd.to_numeric(df["measurement_value"], errors="coerce").to_numpy(dtype=np.float64)
            if "measurement_value" in df.columns
            else np.full(n, np.nan, dtype=np.float64)
        )
        vstat = (
            df["value_status"].astype("string").fillna("observed").tolist()
            if "value_status" in df.columns
            else ["observed"] * n
        )
        lod_vals = (
            pd.to_numeric(df["lod_value"], errors="coerce").to_numpy(dtype=np.float64)
            if "lod_value" in df.columns
            else np.full(n, np.nan, dtype=np.float64)
        )
        is_lod = [vs in {"below_lod", "below_lloq"} for vs in vstat]

        # Derive source_n / source_c from n_flank_15 / c_flank_15 or precursor_sequence
        nf_list = (
            df["n_flank_15"].astype("string").fillna("").tolist()
            if "n_flank_15" in df.columns
            else [""] * n
        )
        cf_list = (
            df["c_flank_15"].astype("string").fillna("").tolist()
            if "c_flank_15" in df.columns
            else [""] * n
        )
        if "precursor_sequence" in df.columns:
            precs = df["precursor_sequence"].astype("string").fillna("").tolist()
            for i, (pep, prec, nf, cf) in enumerate(
                zip(peps.tolist(), precs, nf_list, cf_list, strict=False)
            ):
                if not nf and not cf and prec and pep and pep in prec:
                    pos = prec.find(pep)
                    nf_list[i] = prec[max(0, pos - 15) : pos]
                    cf_list[i] = prec[pos + len(pep) : pos + len(pep) + 15]

        # 10-axis MS protocol for MS-backed processing assays (proteasome/ERAP digests, RPLD, etc.)
        inst_list = (
            df["instrument"].astype("string").fillna("").tolist()
            if "instrument" in df.columns
            else [""] * n
        )
        acq_list = (
            df["acquisition_mode"].astype("string").fillna("").tolist()
            if "acquisition_mode" in df.columns
            else [""] * n
        )
        prep_list = (
            df["prep_protocol"].astype("string").fillna("").tolist()
            if "prep_protocol" in df.columns
            else [""] * n
        )
        se_list = (
            df["search_engine"].astype("string").fillna("").tolist()
            if "search_engine" in df.columns
            else [""] * n
        )
        ev_list = (
            df["ms_id_evidence"].astype("string").fillna("").tolist()
            if "ms_id_evidence" in df.columns
            else [""] * n
        )
        ms_axes: dict[str, list[str]] = {ax: [] for ax in MS_TEN_AXIS_COLUMNS}
        for inst, acq, prp, se, ev in zip(
            inst_list, acq_list, prep_list, se_list, ev_list, strict=False
        ):
            sch = normalize_ms_acquisition_scheme(acq)
            ms_axes["ms_acquisition_scheme"].append(sch)
            ms_axes["ms_analyzer_family"].append(normalize_ms_analyzer_family(inst))
            ms_axes["ms_ion_mobility"].append(normalize_ms_ion_mobility("", inst, acq))
            ms_axes["ms_fragmentation_mode"].append("unknown")
            ms_axes["ms_alkylation_state"].append("unknown")
            ms_axes["ms_labeling_chemistry"].append("label_free" if sch != "unknown" else "unknown")
            ms_axes["ms_prep_protocol"].append(normalize_ms_prep_protocol(prp))
            ms_axes["ms_search_mode"].append(normalize_ms_search_mode("", se, sch))
            ms_axes["ms_rescoring_method"].append(normalize_ms_rescoring_method(se))
            ms_axes["ms_id_evidence"].append(normalize_ms_id_evidence(ev))

        pways = pway_s.tolist()
        assay_prep = [
            "cell_free"
            if "cell_free" in pw
            else (
                "purified"
                if "purified" in pw
                else ("cellular" if "whole_cell" in pw else "unknown")
            )
            for pw in pways
        ]
        assay_mech = [
            "yeast_display"
            if y
            else (
                "proteolysis"
                if ("proteasome" in pw or "proteolysis" in pw)
                else ("trimming" if "erap" in pw else ("transport" if "tap" in pw else "direct"))
            )
            for y, pw in zip(is_yeast, pways, strict=False)
        ]
        assay_det = [
            "flow_cytometry" if (y or nk) else ("lc_ms_ms" if sch != "unknown" else "unknown")
            for y, nk, sch in zip(is_yeast, is_nk, ms_axes["ms_acquisition_scheme"], strict=False)
        ]

        substrate_proteomes, substrate_proteins = substrates.links(df)

        pa_pep_list = peps.tolist()
        pa_ptm_mods, pa_proforma, pa_has_ptm = _normalize_ptm_batch(
            pa_pep_list,
            df["peptide_modifications_raw"].astype("string").fillna("").tolist()
            if "peptide_modifications_raw" in df.columns
            else None,
        )

        cols: dict[str, Any] = {
            "observation_id": obs_ids,
            "modality": [""] * n,
            "endpoint": mkind_s.tolist(),
            "study_id": df["study_id"].astype("string").fillna("").tolist()
            if "study_id" in df.columns
            else [""] * n,
            "dataset_id": ds_list,
            "pmid": pmids,
            "reference_year": years,
            "benchmark_partition": bench_parts,
            "external_overlap_flags": ov_flags,
            "run_group_id": [
                f"{d}:{a}" if a else d
                for d, a in zip(
                    ds_list,
                    df["arm_id"].astype("string").fillna("").tolist()
                    if "arm_id" in df.columns
                    else [""] * n,
                    strict=False,
                )
            ],
            "source_record_id": rec_ids,
            "split": splits,
            "unseen_study_val": [s == "validation" for s in splits],
            "peptide": pa_pep_list,
            "wt_peptide": [""] * n,
            "peptide_proforma": pa_proforma,
            "peptide_modifications": pa_ptm_mods,
            "has_ptm": pa_has_ptm,
            "source_n": nf_list,
            "source_c": cf_list,
            "n_terminus": _flag_values(df["is_substrate_n_term"])
            if "is_substrate_n_term" in df.columns
            else [None] * n,
            "c_terminus": _flag_values(df["is_substrate_c_term"])
            if "is_substrate_c_term" in df.columns
            else [None] * n,
            "proteome_id": substrate_proteomes,
            "source_protein": substrate_proteins,
            "mhc_ids": mhc_ids_list,
            "mhc_class": mhc_cls_final,
            "mhc_resolution_status": mhc_res_list,
            "value": vals,
            "qualifier": df["measurement_inequality"].astype("string").fillna("").tolist()
            if "measurement_inequality" in df.columns
            else [""] * n,
            "unit": df["measurement_unit"].astype("string").fillna("").tolist()
            if "measurement_unit" in df.columns
            else [""] * n,
            "value_status": vstat,
            "is_below_lod": is_lod,
            "lod_value": lod_vals,
            "species_apc": [
                _normalize_species_clean(v)
                for v in (
                    df["processing_species"].tolist()
                    if "processing_species" in df.columns
                    else (
                        df["organism_name"].tolist() if "organism_name" in df.columns else [""] * n
                    )
                )
            ],
            "species_mhc": [
                _normalize_species_clean(v)
                for v in (df["mhc_species"].tolist() if "mhc_species" in df.columns else [""] * n)
            ],
            "species_antigen": [
                _normalize_species_clean(v)
                for v in (
                    df["source_organism"].tolist() if "source_organism" in df.columns else [""] * n
                )
            ],
            "assay_preparation": assay_prep,
            "assay_mechanism": assay_mech,
            "assay_detector": assay_det,
            "delivery_mode": ["peptide"] * n,
            "temperature_c": pd.to_numeric(df["temperature_c"], errors="coerce").to_numpy(
                dtype=np.float32
            )
            if "temperature_c" in df.columns
            else np.full(n, np.nan, dtype=np.float32),
            "ph": pd.to_numeric(df["ph"], errors="coerce").to_numpy(dtype=np.float32)
            if "ph" in df.columns
            else np.full(n, np.nan, dtype=np.float32),
            "incubation_time_min": pd.to_numeric(
                df["incubation_time_min"], errors="coerce"
            ).to_numpy(dtype=np.float32)
            if "incubation_time_min" in df.columns
            else np.full(n, np.nan, dtype=np.float32),
            "unit_review_status": [""] * n,
            **ms_axes,
            "processing_pathway": pways,
            "active_machinery": df["active_machinery"].astype("string").fillna("").tolist()
            if "active_machinery" in df.columns
            else [""] * n,
            "absent_machinery": df["absent_machinery"].astype("string").fillna("").tolist()
            if "absent_machinery" in df.columns
            else [""] * n,
            "cell_line_name": df["cell_line_name"].astype("string").fillna("").tolist()
            if "cell_line_name" in df.columns
            else [""] * n,
            "perturbation_target": df["perturbation_target"].astype("string").fillna("").tolist()
            if "perturbation_target" in df.columns
            else [""] * n,
            "perturbation_mode": df["perturbation_mode"].astype("string").fillna("").tolist()
            if "perturbation_mode" in df.columns
            else [""] * n,
            "coreceptor": df["coreceptor"].astype("string").fillna("").tolist()
            if "coreceptor" in df.columns
            else [""] * n,
            "receptor_gene": df["receptor_gene"].astype("string").fillna("").tolist()
            if "receptor_gene" in df.columns
            else [""] * n,
        }

        full_tbl = _dict_to_observations_table(cols, n)
        for mod_name, mask in (
            ("yeast_display_binding", is_yeast),
            ("nk_receptor_binding", is_nk),
            ("antigen_processing", is_proc),
        ):
            if not mask.any():
                continue
            sub = full_tbl.filter(pa.array(mask))
            mod_idx = OBSERVATIONS_SCHEMA.get_field_index("modality")
            sub = sub.set_column(
                mod_idx,
                OBSERVATIONS_SCHEMA.field(mod_idx),
                pa.array([mod_name] * sub.num_rows, type=pa.string()),
            )
            writers[mod_name].write_table(sub)
            n_out += sub.num_rows

        # Collect compact contrast slice for datasets with paired control arms
        if "arm_id" in df.columns and "control_arm_id" in df.columns:
            ctrl_s = df["control_arm_id"].astype("string").fillna("").str.strip()
            arm_s = df["arm_id"].astype("string").fillna("").str.strip()
            # A control may precede its treatment by any number of row groups.
            keep_c = arm_s.ne("")
            if keep_c.any():
                idx_c = np.flatnonzero(keep_c.to_numpy(dtype=bool))
                c_dict: dict[str, Any] = {
                    "observation_id": [obs_ids[i] for i in idx_c],
                    "dataset_id": [ds_list[i] for i in idx_c],
                    "study_id": [cols["study_id"][i] for i in idx_c],
                    "pmid": [pmids[i] for i in idx_c],
                    "reference_year": [years[i] for i in idx_c],
                    "contrast_group_id": df["contrast_group_id"]
                    .astype("string")
                    .fillna("")
                    .iloc[idx_c]
                    .tolist()
                    if "contrast_group_id" in df.columns
                    else [""] * len(idx_c),
                    "arm_id": arm_s.iloc[idx_c].tolist(),
                    "control_arm_id": ctrl_s.iloc[idx_c].tolist(),
                    "perturbation_target": [cols["perturbation_target"][i] for i in idx_c],
                    "processing_pathway": [pways[i] for i in idx_c],
                    "endpoint": [cols["endpoint"][i] for i in idx_c],
                    "unit": [cols["unit"][i] for i in idx_c],
                    "peptide": [cols["peptide"][i] for i in idx_c],
                    "mhc_ids": [mhc_ids_list[i] for i in idx_c],
                    "value": [
                        None if math.isnan(float(vals[i])) else float(vals[i]) for i in idx_c
                    ],
                    "lod_value": [
                        None
                        if (cols["lod_value"][i] is None or math.isnan(float(cols["lod_value"][i])))
                        else float(cols["lod_value"][i])
                        for i in idx_c
                    ],
                    "value_status": [cols["value_status"][i] for i in idx_c],
                    "source_n": [cols["source_n"][i] for i in idx_c],
                    "source_c": [cols["source_c"][i] for i in idx_c],
                    "n_terminus": [cols["n_terminus"][i] for i in idx_c],
                    "c_terminus": [cols["c_terminus"][i] for i in idx_c],
                    "log2_fc_vs_control": (
                        pd.to_numeric(df["log2_fc_vs_control"], errors="coerce")
                        .iloc[idx_c]
                        .tolist()
                        if "log2_fc_vs_control" in df.columns
                        else [None] * len(idx_c)
                    ),
                    "split": [splits[i] for i in idx_c],
                }
                for ax in MS_TEN_AXIS_COLUMNS:
                    c_dict[ax] = [ms_axes[ax][i] for i in idx_c]
                contrast_collector.append(pd.DataFrame(c_dict))
        del df, full_tbl
    return n_in, n_out


def _stream_bulk_proteomics(
    *,
    path: Path,
    writer: _ModalityStreamWriter,
    pmid_to_year: Mapping[int, int],
    overlap_index: _ExternalOverlapIndex,
    flank_lookup: _PeptideFlankLookup | None = None,
) -> tuple[int, int]:
    pf = pq.ParquetFile(path)
    n_in = 0
    n_out = 0
    row_offset = 0

    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg).to_pandas()
        n = len(df)
        if n == 0:
            continue
        n_in += n

        splits = (
            [_normalize_split_label(v) for v in df["split_partition"]]
            if "split_partition" in df
            else ["train"] * n
        )
        gran = (
            df["granularity"].astype("string").fillna("peptide").tolist()
            if "granularity" in df.columns
            else ["peptide"] * n
        )
        pmids = [parse_pmid(v) for v in df["pmid"].tolist()] if "pmid" in df.columns else [None] * n
        years = _resolve_years_for_chunk(
            df, pmid_to_year, study_label_col="study_label", dataset_id_col="source"
        )
        obs_ids = [f"bp:{row_offset + i}" for i in range(n)]
        row_offset += n

        peps = (
            df["peptide"].astype("string").fillna("").str.strip().str.upper()
            if "peptide" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        ov_flags = overlap_index.flags_for_peptides(peps)

        log2_int = (
            pd.to_numeric(df["log2_intensity"], errors="coerce").to_numpy(dtype=np.float64)
            if "log2_intensity" in df.columns
            else np.full(n, np.nan, dtype=np.float64)
        )
        log2_norm = (
            pd.to_numeric(df["abundance_log2_normalized"], errors="coerce").to_numpy(
                dtype=np.float64
            )
            if "abundance_log2_normalized" in df.columns
            else np.full(n, np.nan, dtype=np.float64)
        )
        pct = (
            pd.to_numeric(df["abundance_percentile"], errors="coerce").to_numpy(dtype=np.float64)
            if "abundance_percentile" in df.columns
            else np.full(n, np.nan, dtype=np.float64)
        )
        src_vstat_l = (
            df["value_status"].astype("string").fillna("").str.strip().str.lower().tolist()
            if "value_status" in df.columns
            else [""] * n
        )
        src_qual_l = (
            df["qualifier"].astype("string").fillna("").str.strip().tolist()
            if "qualifier" in df.columns
            else (
                df["measurement_inequality"].astype("string").fillna("").str.strip().tolist()
                if "measurement_inequality" in df.columns
                else [""] * n
            )
        )

        vals_arr = np.full(n, np.nan, dtype=np.float64)
        units: list[str] = []
        quals: list[str] = []
        vstats: list[str] = []
        is_blod: list[bool] = []
        for i in range(n):
            sv = src_vstat_l[i]
            sq = src_qual_l[i]
            if gran[i] == "peptide":
                if sv in _UNOBSERVED_CONTRAST_STATUSES:
                    units.append("")
                    quals.append("")
                    vstats.append(sv)
                    is_blod.append(sv in {"below_lod", "below_lloq"})
                else:
                    vals_arr[i] = 1.0
                    units.append("binary")
                    quals.append(sq or "=")
                    vstats.append(sv or "observed")
                    is_blod.append(False)
            else:
                li = float(log2_int[i])
                ln = float(log2_norm[i])
                pv = float(pct[i])
                if math.isfinite(li):
                    vals_arr[i] = li
                    units.append("log2_intensity")
                    quals.append(sq or "=")
                    vstats.append(sv or "observed")
                    is_blod.append(sv in {"below_lod", "below_lloq"})
                elif math.isfinite(ln):
                    vals_arr[i] = ln
                    units.append("abundance_log2_normalized")
                    quals.append(sq or "=")
                    vstats.append(sv or "observed")
                    is_blod.append(sv in {"below_lod", "below_lloq"})
                elif math.isfinite(pv):
                    vals_arr[i] = pv
                    units.append("percentile")
                    quals.append(sq or "=")
                    vstats.append(sv or "observed")
                    is_blod.append(sv in {"below_lod", "below_lloq"})
                else:
                    # Unavailable abundance across all scales (#1756): never fabricate observed/exact/percentile.
                    units.append("")
                    quals.append("")
                    eff_vs = sv if (sv and sv != "observed") else "missing"
                    vstats.append(eff_vs)
                    is_blod.append(eff_vs in {"below_lod", "below_lloq"})
        vals = vals_arr
        endpoints = [
            "bulk_peptide_detection" if g == "peptide" else "bulk_protein_abundance" for g in gran
        ]
        src_list = (
            df["source"].astype("string").fillna("bulk_proteomics").tolist()
            if "source" in df.columns
            else ["bulk_proteomics"] * n
        )
        study_ids = [
            f"pmid:{p}" if p is not None else f"dataset:{s}"
            for p, s in zip(pmids, src_list, strict=False)
        ]
        sp_vals = [
            _normalize_species_clean(v)
            for v in (df["species"].tolist() if "species" in df.columns else ["Homo sapiens"] * n)
        ]
        inst_list = (
            df["instrument"].astype("string").fillna("").tolist()
            if "instrument" in df.columns
            else [""] * n
        )
        acq_list = (
            df["acquisition_mode"].astype("string").fillna("").tolist()
            if "acquisition_mode" in df.columns
            else [""] * n
        )
        frag_list = (
            df["fragmentation"].astype("string").fillna("").tolist()
            if "fragmentation" in df.columns
            else [""] * n
        )
        lab_list = (
            df["labeling"].astype("string").fillna("").tolist()
            if "labeling" in df.columns
            else [""] * n
        )
        se_list = (
            df["search_engine"].astype("string").fillna("").tolist()
            if "search_engine" in df.columns
            else [""] * n
        )
        ms_axes: dict[str, list[str]] = {ax: [] for ax in MS_TEN_AXIS_COLUMNS}
        for inst, acq, frg, lab, se in zip(
            inst_list, acq_list, frag_list, lab_list, se_list, strict=False
        ):
            sch = normalize_ms_acquisition_scheme(acq)
            ms_axes["ms_acquisition_scheme"].append(sch)
            ms_axes["ms_analyzer_family"].append(normalize_ms_analyzer_family(inst))
            ms_axes["ms_ion_mobility"].append(normalize_ms_ion_mobility("", inst, acq))
            ms_axes["ms_fragmentation_mode"].append(normalize_ms_fragmentation_mode(frg))
            ms_axes["ms_alkylation_state"].append("alkylated")
            ms_axes["ms_labeling_chemistry"].append(normalize_ms_labeling_chemistry(lab))
            ms_axes["ms_prep_protocol"].append("enzymatic_digest")
            ms_axes["ms_search_mode"].append(normalize_ms_search_mode("", se, sch))
            ms_axes["ms_rescoring_method"].append(normalize_ms_rescoring_method(se))
            ms_axes["ms_id_evidence"].append("msms_direct")

        pep_list = peps.tolist()
        raw_prot = (
            df["uniprot_acc"].astype("string").fillna("").tolist()
            if "uniprot_acc" in df.columns
            else [""] * n
        )
        raw_gname = (
            df["gene_name"].astype("string").fillna("").tolist()
            if "gene_name" in df.columns
            else (
                df["gene_symbol"].astype("string").fillna("").tolist()
                if "gene_symbol" in df.columns
                else [""] * n
            )
        )
        if flank_lookup is not None and flank_lookup.ready:
            f_sn, f_sc, f_nt, f_ct, f_pid, f_prot, f_gid, f_gname = flank_lookup.lookup_batch(
                pep_list, sp_vals
            )
            prot_out = [p or fp for p, fp in zip(raw_prot, f_prot, strict=False)]
            gname_out = [g or fg for g, fg in zip(raw_gname, f_gname, strict=False)]
        else:
            f_sn, f_sc = [""] * n, [""] * n
            f_nt, f_ct = [None] * n, [None] * n
            f_pid, f_gid = [""] * n, [""] * n
            prot_out, gname_out = raw_prot, raw_gname

        cols: dict[str, Any] = {
            "observation_id": obs_ids,
            "modality": ["bulk_proteomics"] * n,
            "endpoint": endpoints,
            "study_id": study_ids,
            "dataset_id": src_list,
            "pmid": pmids,
            "reference_year": years,
            "benchmark_partition": [""] * n,
            "external_overlap_flags": ov_flags,
            "run_group_id": df["sample_label"].astype("string").fillna("").tolist()
            if "sample_label" in df.columns
            else src_list,
            "source_record_id": obs_ids,
            "split": splits,
            "unseen_study_val": [split == "validation" for split in splits],
            "peptide": pep_list,
            "peptide_proforma": [p.upper() if p else "" for p in pep_list],
            "peptide_modifications": [""] * n,
            "has_ptm": [None] * n,
            "source_n": f_sn,
            "source_c": f_sc,
            "n_terminus": f_nt,
            "c_terminus": f_ct,
            "proteome_id": f_pid,
            "source_protein": prot_out,
            "gene_id": f_gid,
            "gene_name": gname_out,
            "mhc_ids": [[] for _ in range(n)],
            "mhc_class": [""] * n,
            "mhc_resolution_status": ["untyped_mhc"] * n,
            "value": vals,
            "qualifier": quals,
            "unit": units,
            "value_status": vstats,
            "is_below_lod": is_blod,
            "species_apc": sp_vals,
            "species_mhc": [""] * n,
            "species_antigen": sp_vals,
            "assay_preparation": ["lysate"] * n,
            "assay_mechanism": ["mass_spectrometry"] * n,
            "assay_detector": ["lc_ms_ms"] * n,
            "delivery_mode": ["endogenous"] * n,
            **ms_axes,
            "digestion_enzyme": (
                df["digestion_enzyme"]
                .astype("string")
                .fillna("")
                .where(
                    df["digestion_enzyme"].astype("string").fillna("").ne(""),
                    df["digestion"].astype("string").fillna("")
                    if "digestion" in df.columns
                    else "",
                )
                .tolist()
                if "digestion_enzyme" in df.columns
                else (
                    df["digestion"].astype("string").fillna("").tolist()
                    if "digestion" in df.columns
                    else [""] * n
                )
            ),
            "processing_pathway": ["bulk_proteome"] * n,
            "cell_line_name": df["cell_line_name"].astype("string").fillna("").tolist()
            if "cell_line_name" in df.columns
            else [""] * n,
        }
        tbl = _dict_to_observations_table(cols, n)
        writer.write_table(tbl)
        n_out += tbl.num_rows
        del df, tbl
    return n_in, n_out


def _stream_quantitative_ms(
    *,
    path: Path,
    writers: Mapping[str, _ModalityStreamWriter],
    mhc_builder: MhcCatalogBuilder,
    sample_cov_by_sid: Mapping[str, Mapping[str, str]],
    sample_cov_by_pmid: Mapping[int, Mapping[str, str]],
    pmid_to_year: Mapping[int, int],
    expr_lookup: _LineExpressionLookup,
    overlap_index: _ExternalOverlapIndex,
    flank_lookup: _PeptideFlankLookup | None = None,
    contrast_collector: list[pd.DataFrame],
) -> tuple[int, int, int, int]:
    """Stream 100% of ``quantitative_ms.parquet`` into abundance + RT + IM (zero caps)."""
    pf = pq.ParquetFile(path)
    # Pre-scan which datasets participate in contrasts (control_condition_id or multi-acquisition DIA+DDA)
    avail = set(pq.read_schema(path).names)
    scan_cols = [
        c
        for c in ("dataset_id", "control_condition_id", "measured_pool", "acquisition_mode")
        if c in avail
    ]
    scan_df = pd.read_parquet(path, columns=scan_cols)
    contrast_datasets: set[str] = set()
    if not scan_df.empty and "dataset_id" in scan_df.columns:
        if "control_condition_id" in scan_df.columns:
            has_c = scan_df["control_condition_id"].astype("string").fillna("").str.strip().ne("")
            contrast_datasets.update(scan_df.loc[has_c, "dataset_id"].astype(str).unique())
        if {"measured_pool", "acquisition_mode"} <= set(scan_df.columns):
            for (ds, _pool), g in scan_df.groupby(["dataset_id", "measured_pool"], sort=False):
                schemes = {
                    normalize_ms_acquisition_scheme(a)
                    for a in g["acquisition_mode"].dropna().astype(str).unique()
                }
                if (schemes & _DIA_ACQ_SCHEMES) and (schemes & {"dda", "dda_pasef"}):
                    contrast_datasets.add(str(ds))
    del scan_df

    n_in = 0
    n_out = 0
    n_rt_out = 0
    n_im_out = 0
    row_offset = 0

    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg).to_pandas()
        n = len(df)
        if n == 0:
            continue
        n_in += n

        aset_s = (
            df["mhc_allele_set"].astype("string").fillna("").str.strip()
            if "mhc_allele_set" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        mhc_ids_list, mhc_res_list, mhc_cls_cat = _resolve_allele_column(
            aset_s, mhc_builder, is_untyped_modality=True
        )
        raw_cls = (
            df["mhc_class"].astype("string").fillna("").tolist()
            if "mhc_class" in df.columns
            else [""] * n
        )
        mhc_cls_final = [
            "nonclassical"
            if (cat_c or normalize_mhc_class_token(rc)) == "non-classical"
            else (cat_c or normalize_mhc_class_token(rc) or "")
            for cat_c, rc in zip(mhc_cls_cat, raw_cls, strict=False)
        ]

        pmids = [parse_pmid(v) for v in df["pmid"].tolist()] if "pmid" in df.columns else [None] * n
        years = _resolve_years_for_chunk(df, pmid_to_year)
        mids = (
            df["measurement_id"].astype("string").fillna("").tolist()
            if "measurement_id" in df.columns
            else [""] * n
        )
        obs_ids = [
            f"qms:{row_offset + i}:{mid}" if mid else f"qms:{row_offset + i}"
            for i, mid in enumerate(mids)
        ]
        row_offset += n

        ds_list = (
            df["dataset_id"].astype("string").fillna("").tolist()
            if "dataset_id" in df.columns
            else [""] * n
        )
        splits = [
            _normalize_split_label(v)
            for v in (
                df["split_partition"].tolist() if "split_partition" in df.columns else ["train"] * n
            )
        ]
        unseen_val = [s == "validation" for s in splits]
        peps = (
            df["peptide"].astype("string").fillna("").str.strip().str.upper()
            if "peptide" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        ov_flags = overlap_index.flags_for_peptides(peps)

        run_ids = (
            df["run_id"].astype("string").fillna("").tolist()
            if "run_id" in df.columns
            else [""] * n
        )
        cond_ids = (
            df["condition_id"].astype("string").fillna("").tolist()
            if "condition_id" in df.columns
            else [""] * n
        )
        ms_sids = (
            df["ms_sample_id"].astype("string").fillna("").tolist()
            if "ms_sample_id" in df.columns
            else [""] * n
        )
        sample_labels = (
            df["sample_label"].astype("string").fillna("").tolist()
            if "sample_label" in df.columns
            else [""] * n
        )
        run_groups = [
            f"{d}:{r or sl or c}"
            for d, r, sl, c in zip(ds_list, run_ids, sample_labels, cond_ids, strict=False)
        ]

        # Complete 10-axis MS protocol: combine row-level fields with samples.parquet & PMID fallback (#1727 item 3)
        inst_l = (
            df["instrument"].astype("string").fillna("").tolist()
            if "instrument" in df.columns
            else [""] * n
        )
        acq_l = (
            df["acquisition_mode"].astype("string").fillna("").tolist()
            if "acquisition_mode" in df.columns
            else [""] * n
        )
        qmeth_l = (
            df["quantification_method"].astype("string").fillna("").tolist()
            if "quantification_method" in df.columns
            else [""] * n
        )
        im_l = (
            df["ion_mobility_mode"].astype("string").fillna("").tolist()
            if "ion_mobility_mode" in df.columns
            else [""] * n
        )
        frag_l = (
            df["fragmentation"].astype("string").fillna("").tolist()
            if "fragmentation" in df.columns
            else [""] * n
        )
        alk_l = (
            df["alkylation_state"].astype("string").fillna("").tolist()
            if "alkylation_state" in df.columns
            else [""] * n
        )
        prep_l = (
            df["prep_protocol"].astype("string").fillna("").tolist()
            if "prep_protocol" in df.columns
            else [""] * n
        )
        pool_l = (
            df["measured_pool"].astype("string").fillna("").tolist()
            if "measured_pool" in df.columns
            else [""] * n
        )
        se_l = (
            df["search_engine"].astype("string").fillna("").tolist()
            if "search_engine" in df.columns
            else [""] * n
        )
        ev_l = (
            df["ms_id_evidence"].astype("string").fillna("").tolist()
            if "ms_id_evidence" in df.columns
            else [""] * n
        )
        qev_l = (
            df["quant_evidence_type"].astype("string").fillna("").tolist()
            if "quant_evidence_type" in df.columns
            else [""] * n
        )
        mbr_l = (
            _flag_values(df["is_match_between_runs"])
            if "is_match_between_runs" in df.columns
            else [None] * n
        )
        imp_l = _flag_values(df["is_imputed"]) if "is_imputed" in df.columns else [None] * n
        vstat_l = (
            df["value_status"].astype("string").fillna("observed").tolist()
            if "value_status" in df.columns
            else ["observed"] * n
        )

        ms_axes: dict[str, list[str]] = {ax: [] for ax in MS_TEN_AXIS_COLUMNS}
        proto_cache: dict[tuple[Any, ...], tuple[str, ...]] = {}
        ev_cache: dict[tuple[Any, ...], str] = {}
        for i in range(n):
            pkey = (
                ms_sids[i],
                pmids[i],
                inst_l[i],
                acq_l[i],
                qmeth_l[i],
                im_l[i],
                frag_l[i],
                alk_l[i],
                prep_l[i],
                pool_l[i],
                se_l[i],
            )
            cached_proto = proto_cache.get(pkey)
            if cached_proto is None:
                scov = sample_cov_by_sid.get(ms_sids[i])
                pcov = sample_cov_by_pmid.get(pmids[i]) if pmids[i] is not None else None

                def _fb(ax_name: str, val: str, _scov=scov, _pcov=pcov) -> str:
                    if val != "unknown":
                        return val
                    if _scov is not None and _scov.get(ax_name, "unknown") != "unknown":
                        return _scov[ax_name]
                    if _pcov is not None and _pcov.get(ax_name, "unknown") != "unknown":
                        return _pcov[ax_name]
                    return "unknown"

                sch = _fb(
                    "ms_acquisition_scheme", normalize_ms_acquisition_scheme(acq_l[i], qmeth_l[i])
                )
                cached_proto = (
                    sch,
                    _fb("ms_analyzer_family", normalize_ms_analyzer_family(inst_l[i])),
                    _fb("ms_ion_mobility", normalize_ms_ion_mobility(im_l[i], inst_l[i], acq_l[i])),
                    _fb("ms_fragmentation_mode", normalize_ms_fragmentation_mode(frag_l[i])),
                    _fb("ms_alkylation_state", normalize_ms_alkylation_state(alk_l[i])),
                    _fb("ms_labeling_chemistry", normalize_ms_labeling_chemistry("", qmeth_l[i])),
                    _fb("ms_prep_protocol", normalize_ms_prep_protocol(prep_l[i], pool_l[i])),
                    _fb("ms_search_mode", normalize_ms_search_mode("", se_l[i], sch)),
                    _fb("ms_rescoring_method", normalize_ms_rescoring_method(se_l[i])),
                )
                proto_cache[pkey] = cached_proto
            ms_axes["ms_acquisition_scheme"].append(cached_proto[0])
            ms_axes["ms_analyzer_family"].append(cached_proto[1])
            ms_axes["ms_ion_mobility"].append(cached_proto[2])
            ms_axes["ms_fragmentation_mode"].append(cached_proto[3])
            ms_axes["ms_alkylation_state"].append(cached_proto[4])
            ms_axes["ms_labeling_chemistry"].append(cached_proto[5])
            ms_axes["ms_prep_protocol"].append(cached_proto[6])
            ms_axes["ms_search_mode"].append(cached_proto[7])
            ms_axes["ms_rescoring_method"].append(cached_proto[8])

            ekey = (ev_l[i], qev_l[i], mbr_l[i] is True, imp_l[i] is True, vstat_l[i])
            ev_val = ev_cache.get(ekey)
            if ev_val is None:
                ev_val = normalize_ms_id_evidence(
                    ev_l[i],
                    quant_ev=qev_l[i],
                    is_mbr=mbr_l[i],
                    is_imputed=imp_l[i],
                    value_status=vstat_l[i],
                )
                ev_cache[ekey] = ev_val
            ms_axes["ms_id_evidence"].append(ev_val)

        line_key_s = (
            df["line_key"].astype("string").fillna("")
            if "line_key" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        parent_lk_s = (
            df["expression_parent_key"].astype("string").fillna("")
            if "expression_parent_key" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        gene_id_s = (
            df["gene_id"].astype("string").fillna("")
            if "gene_id" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        gene_name_s = (
            df["gene_name"].astype("string").fillna("")
            if "gene_name" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        disallowed_rna = np.array(
            [p.lower() in _SYNTHETIC_NO_RNA_POOLS for p in pool_l], dtype=bool
        )
        log2_tpm_arr = expr_lookup.lookup(
            line_key_s, parent_lk_s, gene_id_s, gene_name_s, disallowed_mask=disallowed_rna
        )

        vals = (
            pd.to_numeric(df["measurement_value"], errors="coerce").to_numpy(dtype=np.float64)
            if "measurement_value" in df.columns
            else np.full(n, np.nan, dtype=np.float64)
        )
        lod_vals = (
            pd.to_numeric(df["lod_value"], errors="coerce").to_numpy(dtype=np.float64)
            if "lod_value" in df.columns
            else np.full(n, np.nan, dtype=np.float64)
        )
        if "lloq_value" in df.columns:
            lloq_vals = pd.to_numeric(df["lloq_value"], errors="coerce").to_numpy(dtype=np.float64)
            lod_vals = np.where(~np.isnan(lod_vals), lod_vals, lloq_vals)
        is_lod = [vs in {"below_lod", "below_lloq"} for vs in vstat_l]

        charges = (
            [_opt_int(v) for v in df["precursor_charge"].tolist()]
            if "precursor_charge" in df.columns
            else [None] * n
        )
        charges = [c if (c is not None and 0 < c < 32767) else None for c in charges]

        qms_pep_list = peps.tolist()
        if "peptide_proforma" in df.columns and "peptide_modifications" in df.columns:
            ptm_str, qms_proforma, has_ptm = _normalize_ptm_batch(
                qms_pep_list,
                df["peptide_modifications"].astype("string").fillna("").tolist(),
                existing_proforma=df["peptide_proforma"].astype("string").fillna("").tolist(),
                existing_has_ptm=df["has_ptm"].tolist() if "has_ptm" in df.columns else None,
                already_canonical=True,
            )
        else:
            qms_raw_src = (
                df["peptide_modifications_raw"].astype("string").fillna("").tolist()
                if "peptide_modifications_raw" in df.columns
                else (
                    df["peptide_modification_sites"].astype("string").fillna("").tolist()
                    if "peptide_modification_sites" in df.columns
                    else (
                        df["peptide_modifications"].astype("string").fillna("").tolist()
                        if "peptide_modifications" in df.columns
                        else None
                    )
                )
            )
            ptm_str, qms_proforma, has_ptm = _normalize_ptm_batch(
                qms_pep_list,
                qms_raw_src,
                existing_has_ptm=df["has_ptm"].tolist() if "has_ptm" in df.columns else None,
            )

        qmetric = (
            df["quant_metric"].astype("string").fillna("").tolist()
            if "quant_metric" in df.columns
            else [""] * n
        )
        mkind = (
            df["measurement_kind"].astype("string").fillna("intensity").tolist()
            if "measurement_kind" in df.columns
            else ["intensity"] * n
        )
        endpoints = [
            qm if (qm and qm != "unknown") else mk for qm, mk in zip(qmetric, mkind, strict=False)
        ]

        sp_apc_qms = [
            _normalize_species_clean(v)
            for v in (df["organism_name"].tolist() if "organism_name" in df.columns else [""] * n)
        ]
        sp_mhc_qms = [
            _normalize_species_clean(v)
            for v in (df["mhc_species"].tolist() if "mhc_species" in df.columns else [""] * n)
        ]
        sp_ant_qms = [
            _normalize_species_clean(v)
            for v in (
                df["source_organism"].tolist() if "source_organism" in df.columns else [""] * n
            )
        ]
        sp_flank_qms = [
            a or m or c for a, m, c in zip(sp_ant_qms, sp_mhc_qms, sp_apc_qms, strict=False)
        ]
        raw_src_prot = (
            df["parent_protein_raw"].astype("string").fillna("").tolist()
            if "parent_protein_raw" in df.columns
            else [""] * n
        )
        raw_gid_l = gene_id_s.tolist()
        raw_gname_l = gene_name_s.tolist()
        if flank_lookup is not None and flank_lookup.ready:
            f_sn, f_sc, f_nt, f_ct, f_pid, f_prot, f_gid, f_gname = flank_lookup.lookup_batch(
                qms_pep_list, sp_flank_qms
            )
            qms_prot = [p or fp for p, fp in zip(raw_src_prot, f_prot, strict=False)]
            qms_gid = [g or fg for g, fg in zip(raw_gid_l, f_gid, strict=False)]
            qms_gname = [g or fg for g, fg in zip(raw_gname_l, f_gname, strict=False)]
        else:
            f_sn, f_sc = [""] * n, [""] * n
            f_nt, f_ct = [None] * n, [None] * n
            f_pid = [""] * n
            qms_prot, qms_gid, qms_gname = raw_src_prot, raw_gid_l, raw_gname_l

        cols: dict[str, Any] = {
            "observation_id": obs_ids,
            "modality": ["quantitative_ms_abundance"] * n,
            "endpoint": endpoints,
            "study_id": df["study_id"].astype("string").fillna("").tolist()
            if "study_id" in df.columns
            else [""] * n,
            "dataset_id": ds_list,
            "pmid": pmids,
            "reference_year": years,
            "benchmark_partition": [""] * n,
            "external_overlap_flags": ov_flags,
            "run_group_id": run_groups,
            "source_record_id": df["source_record_id"].astype("string").fillna("").tolist()
            if "source_record_id" in df.columns
            else mids,
            "split": splits,
            "unseen_study_val": unseen_val,
            "peptide": qms_pep_list,
            "peptide_proforma": qms_proforma,
            "peptide_modifications": ptm_str,
            "has_ptm": has_ptm,
            "source_n": f_sn,
            "source_c": f_sc,
            "n_terminus": f_nt,
            "c_terminus": f_ct,
            "proteome_id": f_pid,
            "source_protein": qms_prot,
            "gene_id": qms_gid,
            "gene_name": qms_gname,
            "line_key": line_key_s.tolist(),
            "parent_line_key": parent_lk_s.tolist(),
            "source_log2_tpm": log2_tpm_arr,
            "mhc_ids": mhc_ids_list,
            "mhc_class": mhc_cls_final,
            "mhc_resolution_status": mhc_res_list,
            "value": vals,
            "qualifier": df["measurement_inequality"].astype("string").fillna("").tolist()
            if "measurement_inequality" in df.columns
            else [""] * n,
            "unit": df["measurement_unit"].astype("string").fillna("").tolist()
            if "measurement_unit" in df.columns
            else [""] * n,
            "value_status": vstat_l,
            "is_below_lod": is_lod,
            "lod_value": lod_vals,
            "precursor_charge": charges,
            "species_apc": sp_apc_qms,
            "species_mhc": sp_mhc_qms,
            "species_antigen": sp_ant_qms,
            "assay_preparation": ["cellular"] * n,
            "assay_mechanism": ["mass_spectrometry"] * n,
            "assay_detector": ["lc_ms_ms"] * n,
            "delivery_mode": ["endogenous"] * n,
            **ms_axes,
            "processing_pathway": df["processing_pathway"].astype("string").fillna("").tolist()
            if "processing_pathway" in df.columns
            else [""] * n,
            "active_machinery": df["active_machinery"].astype("string").fillna("").tolist()
            if "active_machinery" in df.columns
            else [""] * n,
            "absent_machinery": df["absent_machinery"].astype("string").fillna("").tolist()
            if "absent_machinery" in df.columns
            else [""] * n,
            "cell_line_name": df["cell_line_name"].astype("string").fillna("").tolist()
            if "cell_line_name" in df.columns
            else [""] * n,
            "perturbation_target": df["perturbation_target"].astype("string").fillna("").tolist()
            if "perturbation_target" in df.columns
            else [""] * n,
            "perturbation_mode": df["perturbation_mode"].astype("string").fillna("").tolist()
            if "perturbation_mode" in df.columns
            else [""] * n,
        }

        abund_tbl = _dict_to_observations_table(cols, n)
        writers["quantitative_ms_abundance"].write_table(abund_tbl)
        n_out += abund_tbl.num_rows

        # Lossless ms_retention_time (100% of finite retention_time_min rows, ZERO caps!)
        if "retention_time_min" in df.columns:
            rt_arr = pd.to_numeric(df["retention_time_min"], errors="coerce").to_numpy(
                dtype=np.float64
            )
            rt_mask = np.isfinite(rt_arr)
            if rt_mask.any():
                rt_sub = abund_tbl.filter(pa.array(rt_mask))
                rt_idx = np.flatnonzero(rt_mask)
                rt_ids = [f"rt:{obs_ids[i]}" for i in rt_idx]
                rt_sub = _replace_physics_columns(
                    rt_sub,
                    obs_ids=rt_ids,
                    modality="ms_retention_time",
                    endpoint="retention_time_min",
                    values=rt_arr[rt_mask],
                    unit="min",
                )
                writers["ms_retention_time"].write_table(rt_sub)
                n_rt_out += rt_sub.num_rows

        # Lossless ms_ion_mobility (100% of finite ion_mobility_inv_k0 rows, ZERO caps!)
        if "ion_mobility_inv_k0" in df.columns:
            im_arr = pd.to_numeric(df["ion_mobility_inv_k0"], errors="coerce").to_numpy(
                dtype=np.float64
            )
            im_mask = np.isfinite(im_arr)
            if im_mask.any():
                im_sub = abund_tbl.filter(pa.array(im_mask))
                im_idx = np.flatnonzero(im_mask)
                im_ids = [f"im:{obs_ids[i]}" for i in im_idx]
                im_sub = _replace_physics_columns(
                    im_sub,
                    obs_ids=im_ids,
                    modality="ms_ion_mobility",
                    endpoint="ion_mobility_inv_k0",
                    values=im_arr[im_mask],
                    unit="inv_k0",
                )
                writers["ms_ion_mobility"].write_table(im_sub)
                n_im_out += im_sub.num_rows

        # Collect compact contrast slice for datasets participating in APC or DIA/DDA contrasts
        if contrast_datasets:
            keep_c = np.array([d in contrast_datasets for d in ds_list], dtype=bool)
            if keep_c.any():
                idx_c = np.flatnonzero(keep_c)
                c_dict: dict[str, Any] = {
                    "observation_id": [obs_ids[i] for i in idx_c],
                    "dataset_id": [ds_list[i] for i in idx_c],
                    "study_id": [cols["study_id"][i] for i in idx_c],
                    "pmid": [pmids[i] for i in idx_c],
                    "reference_year": [years[i] for i in idx_c],
                    "endpoint": [endpoints[i] for i in idx_c],
                    "measurement_kind": [mkind[i] for i in idx_c],
                    "measured_pool": [pool_l[i] for i in idx_c],
                    "acquisition_mode": [acq_l[i] for i in idx_c],
                    "sample_label": [sample_labels[i] for i in idx_c],
                    "biological_replicate": df["biological_replicate"]
                    .astype("string")
                    .fillna("")
                    .iloc[idx_c]
                    .tolist()
                    if "biological_replicate" in df.columns
                    else [""] * len(idx_c),
                    "condition_id": [cond_ids[i] for i in idx_c],
                    "control_condition_id": df["control_condition_id"]
                    .astype("string")
                    .fillna("")
                    .iloc[idx_c]
                    .tolist()
                    if "control_condition_id" in df.columns
                    else [""] * len(idx_c),
                    "contrast_group_id": df["contrast_group_id"]
                    .astype("string")
                    .fillna("")
                    .iloc[idx_c]
                    .tolist()
                    if "contrast_group_id" in df.columns
                    else [""] * len(idx_c),
                    "perturbation_target": [cols["perturbation_target"][i] for i in idx_c],
                    "processing_pathway": [cols["processing_pathway"][i] for i in idx_c],
                    "quantity_scale": df["quantity_scale"]
                    .astype("string")
                    .fillna("")
                    .iloc[idx_c]
                    .tolist()
                    if "quantity_scale" in df.columns
                    else [""] * len(idx_c),
                    "unit": [cols["unit"][i] for i in idx_c],
                    "peptide": [cols["peptide"][i] for i in idx_c],
                    "mhc_ids": [mhc_ids_list[i] for i in idx_c],
                    "value": [
                        None if math.isnan(float(vals[i])) else float(vals[i]) for i in idx_c
                    ],
                    "lod_value": [
                        None if math.isnan(float(lod_vals[i])) else float(lod_vals[i])
                        for i in idx_c
                    ],
                    "value_status": [vstat_l[i] for i in idx_c],
                    "source_n": [f_sn[i] for i in idx_c],
                    "source_c": [f_sc[i] for i in idx_c],
                    "n_terminus": [f_nt[i] for i in idx_c],
                    "c_terminus": [f_ct[i] for i in idx_c],
                    "log2_fc_vs_control": (
                        pd.to_numeric(df["log2_fc_vs_control"], errors="coerce")
                        .iloc[idx_c]
                        .tolist()
                        if "log2_fc_vs_control" in df.columns
                        else [None] * len(idx_c)
                    ),
                    "split": [splits[i] for i in idx_c],
                }
                for ax in MS_TEN_AXIS_COLUMNS:
                    c_dict[ax] = [ms_axes[ax][i] for i in idx_c]
                contrast_collector.append(pd.DataFrame(c_dict))
        del df, abund_tbl
    return n_in, n_out, n_rt_out, n_im_out


def _replace_physics_columns(
    tbl: pa.Table,
    *,
    obs_ids: list[str],
    modality: str,
    endpoint: str,
    values: np.ndarray,
    unit: str,
) -> pa.Table:
    n = tbl.num_rows
    updates = {
        "observation_id": pa.array(obs_ids, type=pa.string()),
        "modality": pa.array([modality] * n, type=pa.string()),
        "endpoint": pa.array([endpoint] * n, type=pa.string()),
        "value": pa.array(values.astype(np.float64), type=pa.float64()),
        "qualifier": pa.array(["="] * n, type=pa.string()),
        "unit": pa.array([unit] * n, type=pa.string()),
        "value_status": pa.array(["observed"] * n, type=pa.string()),
        "is_below_lod": pa.array([False] * n, type=pa.bool_()),
        "lod_value": pa.nulls(n, type=pa.float64()),
    }
    for name, arr in updates.items():
        idx = OBSERVATIONS_SCHEMA.get_field_index(name)
        tbl = tbl.set_column(idx, OBSERVATIONS_SCHEMA.field(idx), arr)
    return tbl


# ── Verifier (#1723-#1725) ─────────────────────────────────────────────────


_LINK_FIELDS = ("observation_id", *_CONTRAST_IDENTITY, "value")


def _verify_contrast_links(contrasts: pa.Table, matches: list[pa.Table]) -> None:
    """Resolve both arms once and compare the claims copied into each contrast.

    A control may be reused by many treatments. The observation it names must
    still be unique. Arrow equality compares null positions as well as values.
    """
    if not matches:
        raise ValueError("contrasts.parquet has dangling obs_id_a and obs_id_b FKs")
    observations = pa.concat_tables(matches)
    ids = observations["observation_id"].combine_chunks()
    if ids.null_count or len(pc.unique(ids)) != len(ids):
        raise ValueError("Ambiguous contrast observation IDs")
    if pc.any(pc.equal(contrasts["obs_id_a"], contrasts["obs_id_b"])).as_py():
        raise ValueError("A contrast cannot link an observation to itself")
    for side in ("a", "b"):
        key = f"obs_id_{side}"
        positions = pc.index_in(contrasts[key], value_set=ids)
        if positions.null_count:
            raise ValueError(f"contrasts.parquet has {positions.null_count} dangling {key} FK(s)")
        for field in (*_CONTRAST_IDENTITY, "value"):
            claim = f"value_{side}" if field == "value" else field
            if not pc.take(observations[field], positions).equals(contrasts[claim]):
                raise ValueError(f"Contrast {field} mismatch for {key}")


def verify_training_export(export_dir: str | Path) -> dict[str, Any]:
    """Verify SHA-256 digests, schemas, foreign keys, splits and row conservation.

    Each contrast arm must identify a distinct observation with the recorded
    split, dataset, study, peptide and measurement (including missing values).
    """
    root = Path(export_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Training export manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported training export schema_version: {manifest.get('schema_version')}"
        )
    if manifest.get("zero_export_caps") is not True:
        raise ValueError("Training export manifest must assert zero_export_caps=True")

    # 1. Row conservation check across every source table
    for src_name, stats in (manifest.get("row_conservation") or {}).items():
        if int(stats["n_accepted_rows"]) + int(stats["n_excluded_rows"]) != int(
            stats["n_input_rows"]
        ) or not bool(stats.get("conserved")):
            raise ValueError(f"Row conservation failed for {src_name}: {stats}")

    tables = manifest["tables"]

    # 2. Verify mhc_catalog.parquet
    mhc_info = tables["mhc_catalog"]
    mhc_path = root / mhc_info["path"]
    _verify_file_and_schema(mhc_path, mhc_info, MHC_CATALOG_SCHEMA)
    mhc_tbl = pq.read_table(mhc_path, columns=["mhc_id", "canonical_allele"])
    valid_mhc_ids = mhc_tbl["mhc_id"]
    if mhc_tbl.num_rows > 0:
        ids_np = valid_mhc_ids.to_numpy()
        if not np.array_equal(ids_np, np.arange(mhc_tbl.num_rows, dtype=np.int32)):
            raise ValueError("mhc_catalog.mhc_id must be contiguous 0..N-1 int32 keys")
        if len(pc.unique(mhc_tbl["canonical_allele"])) != mhc_tbl.num_rows:
            raise ValueError("mhc_catalog.canonical_allele contains duplicates")

    # 3. Verify proteomes.parquet
    prot_info = tables["proteomes"]
    _verify_file_and_schema(root / prot_info["path"], prot_info, PROTEOMES_SCHEMA)

    substrate_ids: set[tuple[str, str]] = set()
    for ref_batch in pq.ParquetFile(root / prot_info["path"]).iter_batches(
        columns=["proteome_id", "protein_id"]
    ):
        local = ref_batch.filter(pc.starts_with(ref_batch["proteome_id"], "processing_substrates:"))
        for key in zip(
            local["proteome_id"].to_pylist(), local["protein_id"].to_pylist(), strict=True
        ):
            if key in substrate_ids:
                raise ValueError(f"Duplicate substrate key {key}")
            substrate_ids.add(key)

    # 4. Verify contrasts.parquet schema, types, splits, mhc_ids FKs, & collect needed obs_id FKs
    ctr_info = tables["contrasts"]
    ctr_path = root / ctr_info["path"]
    _verify_file_and_schema(ctr_path, ctr_info, CONTRASTS_SCHEMA)
    needed_obs_arrow: pa.Array | None = None
    ctr_tbl: pa.Table | None = None
    if ctr_info["n_rows"] > 0:
        ctr_tbl = pq.read_table(
            ctr_path,
            columns=[
                "contrast_type",
                "fc_censor_status",
                "obs_id_a",
                "obs_id_b",
                "mhc_ids",
                *_CONTRAST_IDENTITY,
                "value_a",
                "value_b",
            ],
        )
        bad_types = set(pc.unique(ctr_tbl["contrast_type"]).to_pylist()) - CONTRAST_TYPES
        if bad_types:
            raise ValueError(
                f"contrasts.parquet contains invalid contrast_type: {sorted(bad_types)}"
            )
        bad_censor = (
            set(pc.unique(ctr_tbl["fc_censor_status"]).to_pylist()) - FC_CENSOR_STATUS_VALUES
        )
        if bad_censor:
            raise ValueError(
                f"contrasts.parquet contains invalid fc_censor_status: {sorted(bad_censor)}"
            )
        bad_splits = set(pc.unique(ctr_tbl["split"]).to_pylist()) - SPLIT_VALUES
        if bad_splits:
            raise ValueError(f"contrasts.parquet contains invalid split: {sorted(bad_splits)}")
        flat_c_ids = pc.list_flatten(ctr_tbl["mhc_ids"])
        if (
            len(flat_c_ids) > 0
            and not pc.all(pc.is_in(flat_c_ids, value_set=valid_mhc_ids)).as_py()
        ):
            raise ValueError(
                "contrasts.parquet contains dangling mhc_ids not in mhc_catalog.parquet"
            )
        uniq_a = pc.unique(ctr_tbl["obs_id_a"])
        uniq_b = pc.unique(ctr_tbl["obs_id_b"])
        needed_obs_arrow = pc.unique(pa.concat_arrays([uniq_a, uniq_b]))

    # 5. Keep only the linked rows and their verification fields across modalities.
    obs_info = tables["observations"]
    linked_rows: list[pa.Table] = []
    total_obs_rows = 0
    for mod in OBSERVATION_MODALITIES:
        rel = f"observations/{mod}.parquet"
        if rel not in obs_info["files"]:
            raise ValueError(f"Missing modality file in manifest: {rel}")
        finfo = obs_info["files"][rel]
        fpath = root / rel
        _verify_file_and_schema(fpath, finfo, OBSERVATIONS_SCHEMA)
        total_obs_rows += int(finfo["n_rows"])
        if finfo["n_rows"] == 0:
            continue
        pf = pq.ParquetFile(fpath)
        mod_id_chunks: list[pa.Array] = []
        check_substrates = mod in {
            "antigen_processing",
            "yeast_display_binding",
            "nk_receptor_binding",
        }
        columns = ["observation_id", "modality", "split", "mhc_ids"]
        if check_substrates:
            columns.extend(["proteome_id", "source_protein"])
        check_links = needed_obs_arrow is not None and (
            check_substrates or mod == "quantitative_ms_abundance"
        )
        if check_links:
            columns.extend(c for c in _LINK_FIELDS if c not in columns)
        for rg in range(pf.num_row_groups):
            batch = pf.read_row_group(rg, columns=columns)
            if check_substrates:
                keys = (
                    batch.select(["proteome_id", "source_protein"])
                    .group_by(["proteome_id", "source_protein"])
                    .aggregate([])
                )
                for proteome, protein in zip(
                    keys["proteome_id"].to_pylist(), keys["source_protein"].to_pylist(), strict=True
                ):
                    if proteome and (proteome, protein) not in substrate_ids:
                        raise ValueError(f"Dangling substrate key {proteome}/{protein} in {rel}")
            bad_mod = pc.any(pc.not_equal(batch["modality"], mod)).as_py()
            if bad_mod:
                raise ValueError(f"{rel} contains mismatched modality value(s)")
            splits_seen = set(pc.unique(batch["split"]).to_pylist())
            if not (splits_seen <= SPLIT_VALUES):
                raise ValueError(
                    f"{rel} contains invalid split values: {sorted(splits_seen - SPLIT_VALUES)}"
                )
            id_col = batch["observation_id"].combine_chunks()
            mod_id_chunks.append(id_col)
            if check_links:
                linked = batch.select(list(_LINK_FIELDS)).filter(
                    pc.is_in(id_col, value_set=needed_obs_arrow)
                )
                if linked.num_rows:
                    linked_rows.append(linked)
            flat_ids = pc.list_flatten(batch["mhc_ids"])
            if len(flat_ids) > 0:
                in_cat = pc.is_in(flat_ids, value_set=valid_mhc_ids)
                if not pc.all(in_cat).as_py():
                    raise ValueError(f"{rel} contains dangling mhc_ids not in mhc_catalog.parquet")
        all_mod_ids = pa.chunked_array(mod_id_chunks)
        if len(pc.unique(all_mod_ids)) != int(finfo["n_rows"]):
            raise ValueError(f"Duplicate observation_id detected in {rel}")

    if total_obs_rows != int(obs_info["n_rows"]):
        raise ValueError(
            f"Total observation row count mismatch: {total_obs_rows} != {obs_info['n_rows']}"
        )
    if ctr_tbl is not None:
        _verify_contrast_links(ctr_tbl, linked_rows)

    return {
        "verified": True,
        "schema_version": SCHEMA_VERSION,
        "n_mhc_catalog_entries": mhc_tbl.num_rows,
        "n_proteome_entries": int(prot_info["n_rows"]),
        "n_total_observations": total_obs_rows,
        "n_contrasts": int(ctr_info["n_rows"]),
        "n_modality_files": len(OBSERVATION_MODALITIES),
    }


def _verify_file_and_schema(
    path: Path, info: Mapping[str, Any], expected_schema: pa.Schema
) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing training export file: {path}")
    actual = _file_digest(path)
    if actual["sha256"] != info["sha256"] or actual["size_bytes"] != info["size_bytes"]:
        raise ValueError(
            f"SHA-256 or byte size mismatch for {path.name}: expected {info['sha256']}, got {actual['sha256']}"
        )
    pf = pq.ParquetFile(path)
    if pf.metadata.num_rows != int(info["n_rows"]):
        raise ValueError(
            f"Row count mismatch for {path.name}: {pf.metadata.num_rows} != {info['n_rows']}"
        )
    if pf.schema_arrow.names != expected_schema.names:
        raise ValueError(f"Column names mismatch for {path.name}")
    for field in expected_schema:
        actual_field = pf.schema_arrow.field(field.name)
        if actual_field.type != field.type:
            raise ValueError(
                f"Arrow type mismatch for {path.name}.{field.name}: "
                f"expected {field.type}, got {actual_field.type}"
            )
