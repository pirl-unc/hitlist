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

"""General-purpose IEDB/CEDAR MHC ligand CSV scanner.

Scans IEDB and CEDAR MHC ligand full exports, resolves column indices
dynamically from CSV headers, and applies source classification via
the curation module.

Supports both targeted peptide scanning and full dataset profiling,
with class I/II separation and tqdm progress bars.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
import warnings
import zipfile
from functools import lru_cache
from pathlib import Path

import pandas as pd

try:
    from tqdm.auto import tqdm as _tqdm
except ImportError:
    _tqdm = None

from .assays import ASSAY_TYPE_COLUMNS, assay_type_fields
from .curation import (
    _arm_antigen_mode,
    apply_pmid_mhc_restriction_rewrite,
    classify_ms_row,
    expand_allele_set,
    load_pmid_overrides,
    promote_class_candidates,
    restriction_evidence_for_row,
)
from .ligand_types import LIGAND_COLUMNS, NONLINEAR_TYPES, OBJECT_TYPES
from .peptide_modifications import parse_peptide_modifications
from .provenance import _parse_standard_assay_id
from .related_objects import (
    MATERIAL_COLUMNS,
    MATERIAL_HEADERS,
    POSITION_COLUMNS,
    material_indices,
    material_values,
)

# Sentinel so we can tell "user didn't pass mhc_species" apart from
# "user explicitly passed mhc_species=None (disable filter)".
_UNSET: object = object()

#: source_tissue values that mean "no anatomical site recorded" — treated as
#: unresolved so a curated per-PMID source_tissue can replace them (#307/#314).
_UNRESOLVED_TISSUE: frozenset[str] = frozenset(
    {"", "other", "unidentified", "unknown", "n/a", "na"}
)

# ── Column name → index resolution ─────────────────────────────────────────

_COLUMN_NAMES: dict[str, list[str]] = {
    "assay_iri": [
        "Assay ID | IEDB IRI",
        "Assay ID | CEDAR IRI",
        "Assay IRI",
        "Assay - Assay IRI",
    ],
    "ref_iri": [
        "Reference | IEDB IRI",
        "Reference | CEDAR IRI",
        "Reference IRI",
        "Reference - Reference IRI",
    ],
    "pmid": ["Reference | PMID", "PMID"],
    "submission_id": ["Reference | Submission ID", "Submission ID"],
    "ref_title": ["Reference | Title", "Title"],
    "epitope_name": ["Epitope | Name", "Epitope Name"],
    "source_organism": ["Epitope | Source Organism", "Source Organism"],
    "species": ["Epitope | Species", "Species"],
    "host": ["Host | Name", "Host"],
    "host_age": ["Host | Age", "Host Age"],
    "host_mhc_types": ["Host | MHC Types Present", "MHC Types Present"],
    "process_type": [
        "in vivo Process | Process Type",
        "Host | Process Type",
        "Process Type",
    ],
    "disease": [
        "in vivo Process | Disease",
        "Host | Disease",
        "Disease",
    ],
    "disease_stage": [
        "in vivo Process | Disease Stage",
        "Host | Disease Stage",
        "Disease Stage",
    ],
    "antigen_processing_comments": [
        "Antigen Processing | Comments",
        "Antigen Processing Comments",
    ],
    "qualitative_measurement": [
        "Assay | Qualitative Measurement",
        "Qualitative Measurement",
    ],
    "assay_method": ["Assay | Method", "Method"],
    "response_measured": ["Assay | Response measured", "Response measured"],
    "measurement_units": ["Assay | Units", "Units", "Measurement Units"],
    "measurement_inequality": [
        "Assay | Measurement Inequality",
        "Measurement Inequality",
    ],
    "quantitative_measurement": [
        "Assay | Quantitative measurement",
        "Quantitative measurement",
    ],
    "assay_comments": ["Assay | Comments", "Assay Comments"],
    "source_tissue": [
        "Antigen Presenting Cell | Source Tissue",
        "Effector Cells | Source Tissue",
        "Source Tissue",
    ],
    "cell_name": [
        "Antigen Presenting Cell | Name",
        "Effector Cells | Cell Name",
        "Cell Name",
    ],
    "culture_condition": [
        "Antigen Presenting Cell | Culture Condition",
        "Assay | Culture Condition",
        "Culture Condition",
    ],
    "mhc_restriction": ["MHC Restriction | Name", "MHC Restriction Name"],
    "mhc_class": [
        "MHC Restriction | Class",
        "MHC Allele Class",
        "Class",
    ],
}

_OPTIONAL_COLUMN_NAMES: dict[str, list[str]] = {
    **MATERIAL_HEADERS,
    "assay_type_iri": ["Assay | IRI"],
    "in_vitro_process_type": [
        "In vitro Process | Process Type",
        "In vitro Process Type",
    ],
    "epitope_mutation_raw": ["Epitope | Mutation"],
    "cedar_parent_raw": ["Epitope | Molecule Parent"],
    "cedar_source_molecule_raw": ["Epitope | Source Molecule"],
    "mhc_restriction_evidence_code": ["MHC Restriction | Evidence Code"],
    "mhc_restriction_evidence_iri": ["MHC Restriction | Evidence IRI"],
    "host_sex": ["Host | Sex"],
    "host_geolocation": ["Host | Geolocation"],
    "n_subjects_tested": ["Assay | Number of Subjects Tested"],
    "n_subjects_responded": ["Assay | Number of Subjects Responded"],
    "response_frequency_pct": ["Assay | Response Frequency (%)"],
    "assay_location_in_reference": ["Assay | Location of assay data in reference"],
    "iedb_modified_residues": ["Epitope | Modified residues"],
    "iedb_modifications": ["Epitope | Modifications"],
    "pdb_id": ["Assay | PDB ID"],
    "reference_authors": ["Reference | Authors"],
    "reference_journal": ["Reference | Journal"],
    "reference_date": ["Reference | Date"],
    "source_molecule": ["Epitope | Source Molecule"],
    "source_molecule_iri": ["Epitope | Source Molecule IRI"],
    "molecule_parent": ["Epitope | Molecule Parent"],
    "molecule_parent_iri": ["Epitope | Molecule Parent IRI"],
    "epitope_start_pos": ["Epitope | Starting Position"],
    "epitope_end_pos": ["Epitope | Ending Position"],
}


def _norm_header_token(text: str) -> str:
    return " ".join(text.strip().split()).lower()


def _parse_candidate_pair(candidate: str) -> tuple[str, str]:
    if "|" in candidate:
        left, right = candidate.split("|", 1)
        return _norm_header_token(left), _norm_header_token(right)
    return "", _norm_header_token(candidate)


_FALLBACK_INDICES: dict[str, int] = {
    "assay_iri": 0,
    "ref_iri": 1,
    "pmid": 3,
    "submission_id": 4,
    "ref_title": 8,
    "epitope_name": 11,
    "source_organism": 23,
    "species": 25,
    "host": 43,
    "host_age": 48,
    "host_mhc_types": 49,
    "process_type": 50,
    "disease": 51,
    "disease_stage": 53,
    "antigen_processing_comments": 88,
    "qualitative_measurement": 94,
    "assay_method": 90,
    "response_measured": 91,
    "measurement_units": 92,
    "measurement_inequality": 95,
    "quantitative_measurement": 96,
    "assay_comments": 101,
    "source_tissue": 102,
    "cell_name": 104,
    "culture_condition": 106,
    "mhc_restriction": 107,
    "mhc_class": 111,
}


def _resolve_columns(cat_header: list[str], field_header: list[str]) -> dict[str, int]:
    """Resolve column indices from IEDB/CEDAR header rows using exact section+field matching (#470, #1384).

    Builds a normalized ``(category, field) -> list[int]`` index once and matches
    explicit section+field pairs before documented legacy blank-category aliases.
    Never performs substring matching, never satisfies a text field with its IRI
    sibling, never crosses in-vivo/in-vitro stages, and fails closed with an
    ambiguity diagnostic if a qualified header is duplicated.
    """
    column_count = max(len(cat_header), len(field_header))
    non_empty_cats = {_norm_header_token(c) for c in cat_header if c and _norm_header_token(c)}
    dummy_category_row = non_empty_cats == {"category"}
    by_pair: dict[tuple[str, str], list[int]] = {}
    for i in range(column_count):
        cat = (
            ""
            if dummy_category_row
            else (_norm_header_token(cat_header[i]) if i < len(cat_header) else "")
        )
        fld = _norm_header_token(field_header[i]) if i < len(field_header) else ""
        if "|" in fld:
            left, right = fld.split("|", 1)
            pair = (_norm_header_token(left), _norm_header_token(right))
        else:
            pair = (cat, fld)
        by_pair.setdefault(pair, []).append(i)

    def _match_key(key: str, candidates: list[str]) -> int | None:
        for raw_candidate in candidates:
            pair = _parse_candidate_pair(raw_candidate)
            positions = by_pair.get(pair)
            if not positions:
                continue
            if len(positions) > 1:
                raise ValueError(
                    f"ambiguous header for {key!r}: exact section/field {pair!r} "
                    f"matched multiple columns at positions {positions} (#1384)"
                )
            return positions[0]
        return None

    indices: dict[str, int] = {}
    for key, candidates in _COLUMN_NAMES.items():
        pos = _match_key(key, candidates)
        if pos is not None:
            indices[key] = pos

    unresolved = sorted(set(_COLUMN_NAMES) - set(indices))
    if unresolved:
        raise ValueError(
            f"could not resolve column(s) {unresolved} by name against a "
            f"{column_count}-column header. _COLUMN_NAMES' candidates for "
            f"{unresolved} need a new entry matching this file's header text "
            f"-- a positional fallback here would be a guess with no way to "
            f"detect if it lands on the wrong column (#470, #1384). "
            f"Nearby header text: "
            + "; ".join(
                f"[{i}] {cat_header[i] if i < len(cat_header) else ''!r} | "
                f"{field_header[i] if i < len(field_header) else ''!r}"
                for i in sorted(
                    {
                        j
                        for key in unresolved
                        for j in range(
                            max(0, _FALLBACK_INDICES.get(key, 0) - 1),
                            min(column_count, _FALLBACK_INDICES.get(key, 0) + 2),
                        )
                    }
                )
            )
        )

    for key, candidates in _OPTIONAL_COLUMN_NAMES.items():
        pos = _match_key(key, candidates)
        if pos is not None:
            indices[key] = pos
    return indices


_GAZ_SUFFIX_RE = re.compile(r"\s*\[ID:[^\]]+\]\s*$")
_PDB_CODE_RE = re.compile(r"^[0-9][A-Z0-9]{3}$")
_YEAR_RE = re.compile(r"(?:^|\D)((?:19|20)\d{2})(?:\D|$)")


@lru_cache(maxsize=256)
def normalize_host_sex(raw: str) -> str:
    """Normalize IEDB/CEDAR ``Host | Sex`` to ``"M"``, ``"F"``, or ``""`` (#1064)."""
    val = str(raw or "").strip().lower()
    if val in ("m", "male"):
        return "M"
    if val in ("f", "female"):
        return "F"
    return ""


@lru_cache(maxsize=2048)
def normalize_host_geolocation(raw: str) -> str:
    """Normalize ``Host | Geolocation`` by stripping trailing ``[ID: GAZ_...]`` tags (#1064)."""
    if not raw:
        return ""
    return _GAZ_SUFFIX_RE.sub("", str(raw).strip()).strip()


@lru_cache(maxsize=4096)
def normalize_pdb_id(raw: str) -> str:
    """Normalize ``Assay | PDB ID`` into validated uppercase 4-character PDB code(s) (#1064)."""
    if not raw:
        return ""
    codes: list[str] = []
    for tok in re.split(r"[;,\s]+", str(raw).strip().upper()):
        if _PDB_CODE_RE.match(tok) and tok not in codes:
            codes.append(tok)
    return ";".join(codes)


@lru_cache(maxsize=512)
def parse_reference_year(raw: str) -> int | None:
    """Parse a validated 4-digit publication year in ``[1950, 2100]`` (#1064)."""
    if not raw:
        return None
    m = _YEAR_RE.search(str(raw).strip())
    if not m:
        return None
    year = int(m.group(1))
    return year if 1950 <= year <= 2100 else None


def _parse_nonneg_int(raw: str) -> int | None:
    if not raw:
        return None
    try:
        val = int(float(str(raw).strip()))
    except (TypeError, ValueError):
        return None
    return val if val >= 0 else None


@lru_cache(maxsize=4096)
def parse_subject_counts(
    tested_raw: str, responded_raw: str, freq_raw: str
) -> tuple[int | None, int | None, float]:
    """Parse and sanity-check subject counts and response frequency (#1064).

    Enforces ``0 <= n_subjects_responded <= n_subjects_tested`` and
    ``0.0 <= response_frequency_pct <= 100.0``; invalid values are nullified
    rather than propagated into downstream tables.
    """
    n_tested = _parse_nonneg_int(tested_raw)
    n_resp = _parse_nonneg_int(responded_raw)
    if n_tested is not None and n_resp is not None and n_resp > n_tested:
        n_resp = None
    freq = _parse_float(freq_raw) if freq_raw else float("nan")
    if freq == freq and (freq < 0.0 or freq > 100.0):
        freq = float("nan")
    return n_tested, n_resp, freq


@lru_cache(maxsize=16384)
def parse_epitope_positions(start_raw: str, end_raw: str) -> tuple[int | None, int | None]:
    """Parse and sanity-check 1-based epitope coordinates (``1 <= start <= end``) (#1064)."""
    start = _parse_nonneg_int(start_raw)
    end = _parse_nonneg_int(end_raw)
    if start is not None and start < 1:
        start = None
    if end is not None and end < 1:
        end = None
    if start is not None and end is not None and start > end:
        return None, None
    return start, end


def _safe_col(row: list[str], idx: int) -> str:
    return row[idx] if len(row) > idx else ""


def _parse_float(value: str) -> float:
    """Parse a cell to ``float``; return NaN for empty or non-numeric values.

    IEDB's quantitative-measurement column is mostly numeric but contains
    stray empty strings, whitespace, and occasional free-text notes.
    Callers downstream filter with ``value.notna()`` + ``value.between(...)``,
    so NaN is the right sentinel.
    """
    if not value:
        return float("nan")
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return float("nan")


class _BoundedBinaryStream(io.RawIOBase):
    """Read-only binary slice over ``[start_offset, end_offset)`` of an open file (#1737)."""

    def __init__(self, raw_fh, start_offset: int, end_offset: int):
        self._fh = raw_fh
        self._start = start_offset
        self._end = end_offset
        self._pos = start_offset
        self._fh.seek(start_offset)

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos - self._start

    def readinto(self, b) -> int:
        remaining = self._end - self._pos
        if remaining <= 0:
            return 0
        view = memoryview(b)
        if len(view) > remaining:
            view = view[:remaining]
        n = self._fh.readinto(view)
        if n is None or n <= 0:
            return 0
        self._pos += n
        return n

    def close(self) -> None:
        try:
            self._fh.close()
        finally:
            super().close()


def _open_csv(path: Path, *, byte_range: tuple[int, int] | None = None):
    if zipfile.is_zipfile(path):
        if byte_range is not None:
            raise ValueError(f"{path}: byte_range chunk scanning requires an uncompressed CSV")
        with zipfile.ZipFile(path) as archive:
            members = [member for member in archive.infolist() if not member.is_dir()]
            if len(members) != 1 or members[0].filename != "mhc_ligand_full.csv":
                raise ValueError(f"{path}: expected a single mhc_ligand_full.csv in the ZIP export")
            member = members[0]
            # ZipExtFile owns its read handle after the parent archive closes.
            fh = io.TextIOWrapper(archive.open(member), encoding="utf-8-sig", newline="")
            total = member.file_size
    else:
        fh = open(path, encoding="utf-8-sig", newline="", buffering=1024 * 1024)  # noqa: SIM115
        total = path.stat().st_size
    try:
        reader = csv.reader(fh)
        cols = _resolve_columns(next(reader, []), next(reader, []))
        if byte_range is not None:
            start_byte, end_byte = byte_range
            fh.close()
            raw_fh = open(path, "rb", buffering=0)  # noqa: SIM115
            bounded = _BoundedBinaryStream(raw_fh, start_byte, end_byte)
            buf_fh = io.BufferedReader(bounded, buffer_size=1024 * 1024)
            fh = io.TextIOWrapper(buf_fh, encoding="utf-8", newline="")
            reader = csv.reader(fh)
            total = max(0, end_byte - start_byte)
        return reader, cols, total, fh
    except BaseException:
        fh.close()
        raise


def _progress(reader, total: int, desc: str, fh=None):
    """Yield rows with a tqdm progress bar.

    Updates progress using ``fh.buffer.tell()`` every ``update_every`` rows so
    ``csv.reader`` stays in pure C line-iteration instead of crossing into a
    Python wrapper ``__next__`` on every line (#63).
    """
    if _tqdm is None:
        yield from reader
        return
    update_every = 4096
    raw_buf = getattr(fh, "buffer", None) if fh is not None else None
    tell = getattr(raw_buf, "tell", None) if raw_buf is not None else None
    with _tqdm(total=total, unit="B", unit_scale=True, desc=desc, leave=False) as pbar:
        last_bytes = 0
        next_update = update_every
        for i, row in enumerate(reader, 1):
            yield row
            if tell is not None and i >= next_update:
                next_update = i + update_every
                now = tell()
                if now > last_bytes:
                    pbar.update(now - last_bytes)
                    last_bytes = now
        if tell is not None and total > last_bytes:
            pbar.update(total - last_bytes)


# ── Public API ──────────────────────────────────────────────────────────────


_NULLABLE_INT_COLUMNS: frozenset[str] = frozenset(
    {
        "n_subjects_tested",
        "n_subjects_responded",
        "reference_year",
        "epitope_start_pos",
        "epitope_end_pos",
        *POSITION_COLUMNS,
        "ms_psm_count",
    }
)
_FLOAT_SCAN_COLUMNS: frozenset[str] = frozenset(
    {
        "quantitative_value",
        "response_frequency_pct",
        "ms_qvalue",
        "ms_pep",
    }
)
_INT64_SCAN_COLUMNS: frozenset[str] = frozenset({"mhc_allele_set_size"})
_BOOL_SCAN_COLUMNS: frozenset[str] = frozenset(
    {
        "has_ptm",
        "mhc_species_context_disagrees",
        "mhc_class_corrected",
        "is_binding_assay",
        "is_ms_observation",
        "is_non_peptide_ligand",
        "is_non_peptide_restriction",
        "src_cancer",
        "src_adjacent_to_tumor",
        "src_activated_apc",
        "src_healthy_tissue",
        "src_healthy_thymus",
        "src_healthy_reproductive",
        "src_healthy_reproductive_female",
        "src_healthy_reproductive_male",
        "src_cell_line",
        "src_ebv_lcl",
        "src_ex_vivo",
        "is_monoallelic",
    }
)
DEFAULT_SCAN_CHUNK_SIZE: int = 100_000


def _coerce_nullable_int(value: object) -> int | None:
    if value is None or value == "":
        return None
    if type(value) is int:
        return value
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else int(value)
    try:
        return int(str(value).strip())
    except ValueError:
        try:
            f = float(str(value).strip())
        except ValueError:
            return None
        return None if math.isnan(f) or math.isinf(f) else int(f)


class _AssaySeenTracker:
    """Compact within-scan Assay IRI deduplicator (#1222).

    Stores standard ``http(s)://<host>/assay/<int>`` IDs in a per-origin 4 MiB
    bitset (matching ``ContributorCollector._assay_bitset``) and keeps only
    non-standard or out-of-range IRIs in a fallback set, reducing memory from
    ~900 MB to ~4-8 MB across a full IEDB scan while preserving exact raw-IRI
    dedup semantics.
    """

    _BITSET_BITS = 1 << 25  # 33,554,432 bits = 4 MiB per origin

    def __init__(self) -> None:
        self._bitsets: dict[str, bytearray] = {}
        self._other: set[str] = set()

    def seen_or_add(self, iri: str) -> bool:
        aid = _parse_standard_assay_id(iri)
        if 0 <= aid < self._BITSET_BITS:
            origin = iri[: iri.find("/assay/")]
            bitset = self._bitsets.get(origin)
            if bitset is None:
                bitset = bytearray(self._BITSET_BITS >> 3)
                self._bitsets[origin] = bitset
            byte_idx = aid >> 3
            mask = 1 << (aid & 7)
            if bitset[byte_idx] & mask:
                return True
            bitset[byte_idx] |= mask
            return False
        if iri in self._other:
            return True
        self._other.add(iri)
        return False


class _ScanRows:
    """Chunked row-tuple buffer with C-level transpose on flush (#1222).

    Appends pre-built row tuples in O(1) without per-column Python loops, then
    transposes each bounded chunk in C via ``zip(*self._rows)`` when flushing
    to a PyArrow Table. Preserves DataFrame's first-seen column order and
    absent-key NaNs if a later row introduces new columns.
    """

    def __init__(self) -> None:
        self.columns: tuple[str, ...] = ()
        self._rows: list[tuple] = []
        self._col_index: dict[str, int] = {}
        self.n_rows: int = 0

    def append(self, record: dict) -> None:
        missing = float("nan")
        if self.n_rows == 0 and not self.columns:
            if record:
                self.columns = tuple(record)
                self._col_index = {name: i for i, name in enumerate(self.columns)}
                self._rows.append(tuple(record.values()))
            self.n_rows = 1
            return
        added = [name for name in record if name not in self._col_index]
        if added:
            start = len(self.columns)
            self.columns += tuple(added)
            for offset, name in enumerate(added):
                self._col_index[name] = start + offset
            pad = (missing,) * len(added)
            if self._rows:
                self._rows = [row + pad for row in self._rows]
            elif self.n_rows > 0:
                self._rows = [pad] * self.n_rows
        if self.columns:
            self._rows.append(tuple(record.get(name, missing) for name in self.columns))
        self.n_rows += 1

    def append_tuple(self, columns: tuple[str, ...], values: tuple) -> None:
        if columns is self.columns:
            self._rows.append(values)
            self.n_rows += 1
            return
        if self.n_rows == 0 and not self.columns:
            self.columns = columns
            self._col_index = {name: i for i, name in enumerate(columns)}
            self._rows.append(values)
            self.n_rows = 1
            return
        if columns == self.columns:
            self.columns = columns
            self._rows.append(values)
            self.n_rows += 1
            return
        self.append(dict(zip(columns, values)))

    def clear(self) -> None:
        self._rows.clear()
        self.n_rows = 0

    def to_frame(self) -> pd.DataFrame:
        if self.n_rows == 0:
            if not self.columns:
                return pd.DataFrame()
            return pd.DataFrame(columns=list(self.columns))
        if not self.columns:
            return pd.DataFrame(index=range(self.n_rows), columns=[])
        df = pd.DataFrame(dict(zip(self.columns, zip(*self._rows))))
        for col in _NULLABLE_INT_COLUMNS:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
        # An entirely absent optional field otherwise infers object in the
        # frame scanner but nullable text in the partitioned Arrow scanner.
        for col in (*MATERIAL_COLUMNS, *ASSAY_TYPE_COLUMNS, "mhc_restriction_evidence_iri"):
            if col in df and df[col].dtype == object:
                df[col] = df[col].astype("string")
        return df

    def to_arrow_table(
        self,
        *,
        extra_constants: dict[str, str] | None = None,
        dictionary_columns: frozenset[str] = frozenset(),
        nullable_int_columns: frozenset[str] = _NULLABLE_INT_COLUMNS,
    ):
        """Transpose buffered row tuples in C and build a PyArrow Table (#1222)."""
        import numpy as np
        import pyarrow as pa

        n = self.n_rows
        if n == 0:
            return None

        arrays = []
        names: list[str] = []
        nullable_int_present: list[str] = []

        if self.columns and self._rows:
            for col, col_vals in zip(self.columns, zip(*self._rows)):
                names.append(col)
                if col in nullable_int_columns:
                    nullable_int_present.append(col)
                    coerced = [v if type(v) is int else _coerce_nullable_int(v) for v in col_vals]
                    arrays.append(pa.array(coerced, type=pa.int64()))
                elif col in _FLOAT_SCAN_COLUMNS:
                    arrays.append(pa.array(col_vals, type=pa.float64()))
                elif col in _INT64_SCAN_COLUMNS:
                    try:
                        arrays.append(pa.array(col_vals, type=pa.int64()))
                    except (pa.ArrowTypeError, pa.ArrowInvalid):
                        coerced = [
                            v if type(v) is int else _coerce_nullable_int(v) for v in col_vals
                        ]
                        arrays.append(pa.array(coerced, type=pa.int64()))
                elif col in _BOOL_SCAN_COLUMNS:
                    try:
                        arrays.append(pa.array(col_vals, type=pa.bool_()))
                    except (pa.ArrowTypeError, pa.ArrowInvalid):
                        arrays.append(pa.array(col_vals))
                else:
                    try:
                        arr = pa.array(col_vals, type=pa.string())
                    except (pa.ArrowTypeError, pa.ArrowInvalid):
                        cleaned = [
                            None
                            if (v is None or (isinstance(v, float) and math.isnan(v)))
                            else str(v)
                            for v in col_vals
                        ]
                        arr = pa.array(cleaned, type=pa.string())
                    if col in dictionary_columns:
                        arr = arr.dictionary_encode()
                    arrays.append(arr)

        if extra_constants:
            for col, const_val in extra_constants.items():
                if col in self._col_index:
                    continue
                names.append(col)
                if col in dictionary_columns:
                    arr = pa.DictionaryArray.from_arrays(
                        pa.array(np.zeros(n, dtype=np.int8)),
                        pa.array([const_val], type=pa.string()),
                    )
                else:
                    arr = pa.array([const_val] * n, type=pa.string())
                arrays.append(arr)

        table = pa.Table.from_arrays(arrays, names=names)
        if nullable_int_present:
            pandas_meta = {
                "index_columns": [],
                "column_indexes": [],
                "columns": [
                    {
                        "name": col,
                        "field_name": col,
                        "pandas_type": "int64",
                        "numpy_type": "Int64",
                        "metadata": None,
                    }
                    for col in nullable_int_present
                ],
            }
            table = table.replace_schema_metadata(
                {b"pandas": json.dumps(pandas_meta).encode("utf-8")}
            )
        return table


def _empty_schema_from_table(table) -> pd.DataFrame:
    """Build a zero-row schema DataFrame without retaining Arrow dictionary buffers."""
    import pyarrow as pa

    nullable_ints = _NULLABLE_INT_COLUMNS | {"pmid"}
    cols: dict[str, pd.Series] = {}
    for field in table.schema:
        name = field.name
        ftype = field.type
        if name in nullable_ints:
            cols[name] = pd.Series(dtype="Int64")
        elif pa.types.is_integer(ftype):
            cols[name] = pd.Series(dtype="int64")
        elif pa.types.is_floating(ftype):
            cols[name] = pd.Series(dtype="float64")
        elif pa.types.is_boolean(ftype):
            cols[name] = pd.Series(dtype="bool")
        else:
            cols[name] = pd.Series(dtype="str")
    return pd.DataFrame(cols)


def scan(
    peptides: set[str] | None = None,
    iedb_path: str | Path | None = None,
    cedar_path: str | Path | None = None,
    mhc_species: str | object | None = _UNSET,
    species_fallback: bool = True,
    mhc_class: str | None = None,
    classify_source: bool = True,
    min_allele_resolution: str | None = None,
    human_only: bool | None = None,
    *,
    provenance=None,
    known_assays=None,
) -> pd.DataFrame:
    """Scan IEDB/CEDAR for matching peptides, or profile entire dataset.

    Parameters
    ----------
    peptides
        Peptide sequences to match. If None, scans ALL rows (profile mode).
    iedb_path, cedar_path
        Paths to IEDB/CEDAR exports.
    mhc_species
        Keep only rows where the MHC molecule belongs to this species
        (e.g. ``"Homo sapiens"``, ``"Mus musculus"``).  Uses mhcgnomes on
        the MHC restriction annotation as the authoritative species source.
        Default ``"Homo sapiens"``.  Pass ``None`` to disable species
        filtering entirely.
    species_fallback
        When mhcgnomes cannot resolve the species from the MHC restriction
        string (e.g. bare ``"HLA class I"``), fall back to the ``host`` /
        ``species`` text columns for the species decision.  Default ``True``
        — matches historical behavior.  Pass ``False`` for strict
        mhcgnomes-only filtering; rows with unparseable restrictions are
        dropped.
    mhc_class
        Filter to ``"I"`` or ``"II"``. None = both.
    classify_source
        Run source classification (default True).
    min_allele_resolution
        Minimum allele resolution to keep. One of ``"four_digit"``,
        ``"two_digit"``, ``"serological"``, ``"class_only"``. Rows
        with coarser resolution are dropped. None = no filtering.
    human_only
        .. deprecated:: 1.9.0
            Use ``mhc_species`` instead.  ``human_only=True`` maps to
            ``mhc_species="Homo sapiens"``; ``human_only=False`` maps to
            ``mhc_species=None``.  If both are passed, ``mhc_species`` wins.
            Slated for removal in hitlist 2.0.

    Returns
    -------
    pd.DataFrame
        Deduplicated by assay IRI. Includes source classification columns
        when ``classify_source=True``.
    """
    return _scan_sources_core(
        peptides=peptides,
        iedb_path=iedb_path,
        cedar_path=cedar_path,
        mhc_species=mhc_species,
        species_fallback=species_fallback,
        mhc_class=mhc_class,
        classify_source=classify_source,
        min_allele_resolution=min_allele_resolution,
        human_only=human_only,
        provenance=provenance,
        known_assays=known_assays,
        partitioned=False,
    )


def scan_partitioned_tables(
    source_name: str,
    source_path: str | Path,
    *,
    provenance=None,
    known_assays=None,
    dictionary_columns: frozenset[str] = frozenset(),
    chunk_size: int = DEFAULT_SCAN_CHUNK_SIZE,
    byte_range: tuple[int, int] | None = None,
    start_row_number: int = 1,
    source_digest: dict[str, str | int] | None = None,
):
    """Stream-scan one IEDB/CEDAR source directly into partitioned PyArrow Tables (#1222).

    Flushes every ``chunk_size`` rows per partition (MS, binding, other) directly
    into compact dictionary-encoded PyArrow arrays and clears the Python buffers
    so peak scan memory stays bounded to one chunk rather than holding all 6M+
    rows in Python structures.

    When ``byte_range=(start_byte, end_byte)`` and ``start_row_number`` are
    provided (#1737), scans only that exact RFC-4180 byte slice while preserving
    true 1-based physical ``row_number`` provenance identities.

    Returns ``(ms_table, binding_table, other_table, empty_schema, (n_ms, n_binding, n_other))``.
    """
    return _scan_sources_core(
        peptides=None,
        iedb_path=source_path if source_name == "iedb" else None,
        cedar_path=source_path if source_name == "cedar" else None,
        mhc_species=None,
        classify_source=True,
        provenance=provenance,
        known_assays=known_assays,
        partitioned=True,
        source_name=source_name,
        dictionary_columns=dictionary_columns,
        chunk_size=chunk_size,
        byte_range=byte_range,
        start_row_number=start_row_number,
        source_digest=source_digest,
    )


def _scan_sources_core(
    *,
    peptides: set[str] | None = None,
    iedb_path: str | Path | None = None,
    cedar_path: str | Path | None = None,
    mhc_species: str | object | None = _UNSET,
    species_fallback: bool = True,
    mhc_class: str | None = None,
    classify_source: bool = True,
    min_allele_resolution: str | None = None,
    human_only: bool | None = None,
    provenance=None,
    known_assays=None,
    partitioned: bool = False,
    source_name: str | None = None,
    dictionary_columns: frozenset[str] = frozenset(),
    chunk_size: int = DEFAULT_SCAN_CHUNK_SIZE,
    byte_range: tuple[int, int] | None = None,
    start_row_number: int = 1,
    source_digest: dict[str, str | int] | None = None,
):
    # ── Deprecation / migration for human_only ────────────────────────────
    if human_only is not None:
        warnings.warn(
            "human_only is deprecated and will be removed in hitlist 2.0; "
            "use mhc_species='Homo sapiens' (or mhc_species=None to disable "
            "species filtering).",
            DeprecationWarning,
            stacklevel=3,
        )
        if mhc_species is _UNSET:
            mhc_species = "Homo sapiens" if human_only else None
        # else: both passed — mhc_species wins silently (explicit new kwarg).
    if mhc_species is _UNSET:
        mhc_species = "Homo sapiens"
    source_paths: list[Path] = []
    if iedb_path is not None:
        source_paths.append(Path(iedb_path))
    if cedar_path is not None:
        source_paths.append(Path(cedar_path))

    from .assays import assay_annotations
    from .cell_name_parser import _UNINFORMATIVE_CELL_NAMES
    from .curation import (
        allele_resolution_rank,
        attribute_peptide_to_per_sample_typings,
        capture_locations_for_assay,
        classify_allele_resolution,
        is_non_peptide_ligand,
        normalize_species,
        peptide_attribution_applies_to_row,
        peptide_ms_confidence_for_sample,
        pmid_mhc_species_context,
        pmid_provenance,
        pmid_source_organism,
        resolve_mhc_annotation,
    )

    try:
        import inspect as _inspect

        _attr_accepts_scope = {"mhc_class", "source_tissue", "disease"} <= set(
            _inspect.signature(attribute_peptide_to_per_sample_typings).parameters
        )
    except (TypeError, ValueError):
        _attr_accepts_scope = False

    if mhc_species is not None:
        mhc_species = normalize_species(mhc_species)
    min_res_rank = allele_resolution_rank(min_allele_resolution) if min_allele_resolution else None

    rows = _ScanRows()
    part_buffers = (_ScanRows(), _ScanRows(), _ScanRows()) if partitioned else None
    part_chunks: tuple[list, list, list] | None = ([], [], []) if partitioned else None
    part_counts = [0, 0, 0]
    first_flushed_table = None
    extra_constants = {"source": source_name} if (partitioned and source_name is not None) else None
    part_nullable_ints = _NULLABLE_INT_COLUMNS | {"pmid"}

    def _flush_partition(bucket_idx: int) -> None:
        nonlocal first_flushed_table
        assert part_buffers is not None and part_chunks is not None
        buf = part_buffers[bucket_idx]
        if buf.n_rows == 0:
            return
        import pyarrow as pa

        tbl = buf.to_arrow_table(
            extra_constants=extra_constants,
            dictionary_columns=dictionary_columns,
            nullable_int_columns=part_nullable_ints,
        )
        part_counts[bucket_idx] += buf.n_rows
        buf.clear()
        if tbl is not None:
            if first_flushed_table is None:
                first_flushed_table = tbl
            part_chunks[bucket_idx].append(tbl)
        pa.default_memory_pool().release_unused()

    seen = _AssaySeenTracker()
    scan_id = provenance.begin_scan() if provenance is not None else None
    empty_frozenset: frozenset[str] = frozenset()
    has_provenance = provenance is not None

    _PREFIX_COLS = ("peptide", "peptide_modifications", "has_ptm", "peptide_extended")
    _MIDDLE_COLS = (
        "epitope_mutation_raw",
        "cedar_parent_raw",
        "cedar_source_molecule_raw",
        "assay_iri",
        "reference_iri",
        "pmid",
        "submission_id",
        "reference_title",
        "reference_authors",
        "reference_journal",
        "reference_year",
        "source_molecule",
        "source_molecule_iri",
        "molecule_parent",
        "molecule_parent_iri",
        "epitope_start_pos",
        "epitope_end_pos",
        "iedb_modified_residues",
        "iedb_modifications",
        *MATERIAL_COLUMNS,
        *LIGAND_COLUMNS,
        "source_organism",
        "species",
        "host",
        "host_sex",
        "host_age",
        "host_geolocation",
        "host_mhc_types",
        "process_type",
        "in_vitro_process_type",
        "disease",
        "disease_stage",
        "source_tissue",
        "cell_name",
        "culture_condition",
        "antigen_processing_comments",
        "assay_location_in_reference",
        "assay_comments",
        "qualitative_measurement",
        "assay_method",
        "response_measured",
        *ASSAY_TYPE_COLUMNS,
        "measurement_units",
        "measurement_inequality",
        "quantitative_measurement",
        "quantitative_value",
        "n_subjects_tested",
        "n_subjects_responded",
        "response_frequency_pct",
        "pdb_id",
        "mhc_restriction_evidence_code",
        "mhc_restriction_evidence_iri",
    )
    _SUFFIX_COLS = (
        (
            "restriction_evidence",
            "mhc_allele_set",
            "mhc_allele_provenance",
            "mhc_allele_set_size",
            "attributed_sample_label",
            "ms_confidence_tier",
            "ms_id_evidence",
            "ms_psm_count",
            "ms_qvalue",
            "ms_pep",
            "ms_confidence_source",
            "provenance_id",
        )
        if has_provenance
        else (
            "restriction_evidence",
            "mhc_allele_set",
            "mhc_allele_provenance",
            "mhc_allele_set_size",
            "attributed_sample_label",
            "ms_confidence_tier",
            "ms_id_evidence",
            "ms_psm_count",
            "ms_qvalue",
            "ms_pep",
            "ms_confidence_source",
        )
    )
    _RESERVED_COLS = frozenset(_PREFIX_COLS) | frozenset(_MIDDLE_COLS) | {"is_non_peptide_ligand"}

    from dataclasses import replace

    from .ms_targets import corrected_target, target_index

    reviewed_targets = target_index()
    for source_path in source_paths:
        if not source_path.exists():
            continue
        dataset = "iedb" if iedb_path is not None and source_path == Path(iedb_path) else "cedar"
        if provenance is not None:
            provenance.register_source(dataset, source_path, digest=source_digest)
        reader, c, source_bytes, fh = _open_csv(source_path, byte_range=byte_range)
        material_positions = material_indices(c)
        max_column = max(c.values())
        i_iri = c["assay_iri"]
        i_ref_iri = c["ref_iri"]
        i_pmid = c["pmid"]
        i_sub_id = c["submission_id"]
        i_ref_title = c["ref_title"]
        mutation_col = c.get("epitope_mutation_raw") if dataset == "cedar" else None
        i_epitope = c["epitope_name"]
        i_object_type = c.get("epitope_object_type_raw")
        i_src_org = c["source_organism"]
        i_species = c["species"]
        i_host = c["host"]
        i_host_age = c["host_age"]
        i_host_mhc = c["host_mhc_types"]
        i_proc_type = c["process_type"]
        i_in_vitro_proc = c.get("in_vitro_process_type")
        i_disease = c["disease"]
        i_disease_stage = c["disease_stage"]
        i_ag_comments = c["antigen_processing_comments"]
        i_qual = c["qualitative_measurement"]
        i_method = c["assay_method"]
        i_resp = c["response_measured"]
        i_type = c.get("assay_type_iri")
        i_units = c["measurement_units"]
        i_ineq = c["measurement_inequality"]
        i_quant = c["quantitative_measurement"]
        i_assay_comments = c["assay_comments"]
        i_tissue = c["source_tissue"]
        i_cell_name = c["cell_name"]
        i_culture = c["culture_condition"]
        i_mhc_res = c["mhc_restriction"]
        i_mhc_class = c["mhc_class"]
        i_mhc_ev_code = c.get("mhc_restriction_evidence_code")
        i_mhc_ev_iri = c.get("mhc_restriction_evidence_iri")
        i_host_sex = c.get("host_sex")
        i_host_geo = c.get("host_geolocation")
        i_n_tested = c.get("n_subjects_tested")
        i_n_resp = c.get("n_subjects_responded")
        i_resp_freq = c.get("response_frequency_pct")
        i_assay_loc = c.get("assay_location_in_reference")
        i_iedb_mod_res = c.get("iedb_modified_residues")
        i_iedb_mods = c.get("iedb_modifications")
        i_pdb_id = c.get("pdb_id")
        i_ref_authors = c.get("reference_authors")
        i_ref_journal = c.get("reference_journal")
        i_ref_date = c.get("reference_date")
        i_src_mol = c.get("source_molecule")
        i_src_mol_iri = c.get("source_molecule_iri")
        i_mol_parent = c.get("molecule_parent")
        i_mol_parent_iri = c.get("molecule_parent_iri")
        i_start_pos = c.get("epitope_start_pos")
        i_end_pos = c.get("epitope_end_pos")
        record_csv = provenance.csv_record_writer(dataset, c) if provenance is not None else None
        cache_max = 65536
        early_skip_active = (
            known_assays is not None
            and has_provenance
            and peptides is None
            and mhc_species is None
            and mhc_class is None
            and min_res_rank is None
        )
        pmid_cache: dict[str, tuple[str | int, str]] = {}
        mhc_cache: dict[tuple, tuple] = {}
        assay_cache: dict[tuple, tuple] = {}
        classify_cache: dict[tuple, tuple] = {}
        ag_comment_rule_keys = frozenset(
            key
            for key, entry in load_pmid_overrides().items()
            if any(
                "Antigen Processing Comments" in (rule.get("condition") or {})
                for rule in (entry.get("rules") or ())
            )
        )
        restrict_cache: dict[tuple, str] = {}
        attr_cache: dict[tuple, bool] = {}
        expand_cache: dict[tuple, tuple] = {}
        promoted_cache: dict[tuple, dict[str, bool | str]] = {}
        merged_mhc_cache: dict[tuple, tuple] = {}
        cell_unresolved_cache: dict[str, bool] = {"": True}
        tissue_unresolved_cache: dict[str, bool] = {"": True}
        assay_keys: tuple[str, ...] = ()
        mhc_keys: tuple[str, ...] = ()
        classify_result: dict = {}
        classify_extra_keys: tuple[str, ...] = ()
        classify_extra_vals: tuple = ()
        fast_columns: tuple[str, ...] | None = None
        fast_path_ok = True
        raw_buf = getattr(fh, "buffer", None)
        tell = getattr(raw_buf, "tell", None)
        pbar = (
            _tqdm(
                total=source_bytes,
                unit="B",
                unit_scale=True,
                desc=f"Scanning {source_path.name}",
                leave=False,
            )
            if _tqdm is not None
            else None
        )
        last_bytes = 0
        next_update = start_row_number + 4096
        try:
            for row_number, row in enumerate(reader, start_row_number):
                if pbar is not None and tell is not None and row_number >= next_update:
                    next_update = row_number + 4096
                    now = tell()
                    if now > last_bytes:
                        pbar.update(now - last_bytes)
                        last_bytes = now
                row_len = len(row)
                raw_type = (
                    row[i_object_type].strip()
                    if i_object_type is not None and i_object_type < row_len
                    else ""
                )
                ligand_type = OBJECT_TYPES.get(raw_type, "unknown")
                if peptides is not None:
                    pep_raw = row[i_epitope] if i_epitope < row_len else ""
                    # Match the targeted-peptide filter against either the
                    # raw string (back-compat) or the bare PTM-stripped form
                    # (so callers passing bare AA sequences still match
                    # rows that IEDB has annotated with PTMs).
                    if pep_raw not in peptides:
                        if ligand_type in NONLINEAR_TYPES:
                            continue
                        bare = parse_peptide_modifications(pep_raw)[0]
                        if bare not in peptides:
                            continue
                # Dedup only on a *present* Assay IRI. A blank IRI is not an
                # identity — deduping on "" would collapse every blank-IRI row
                # (distinct observations) into one.
                if row_len > max_column:
                    iri = row[i_iri]
                    raw_pmid = row[i_pmid]
                    mhc_res_raw = row[i_mhc_res]
                    reported_mhc_class = row[i_mhc_class]
                    src_org = row[i_src_org]
                    species = row[i_species]
                    host = row[i_host]
                    process_type = row[i_proc_type]
                    in_vitro_process_type = (
                        row[i_in_vitro_proc] if i_in_vitro_proc is not None else ""
                    )
                    disease = row[i_disease]
                    culture_condition = row[i_culture]
                    source_tissue = row[i_tissue]
                    cell_name = row[i_cell_name]
                    epitope_name = row[i_epitope]
                    qual_meas = row[i_qual]
                    assay_comments = row[i_assay_comments]
                    assay_method = row[i_method]
                    response_measured = row[i_resp]
                    ref_iri = row[i_ref_iri]
                    submission_id = row[i_sub_id]
                    ref_title = row[i_ref_title]
                    host_age = row[i_host_age]
                    host_mhc_types = row[i_host_mhc]
                    disease_stage = row[i_disease_stage]
                    ag_comments = row[i_ag_comments]
                    meas_units = row[i_units]
                    meas_ineq = row[i_ineq]
                    quant_meas = row[i_quant]
                else:
                    iri = _safe_col(row, i_iri)
                    raw_pmid = _safe_col(row, i_pmid)
                    mhc_res_raw = _safe_col(row, i_mhc_res)
                    reported_mhc_class = _safe_col(row, i_mhc_class)
                    src_org = _safe_col(row, i_src_org)
                    species = _safe_col(row, i_species)
                    host = _safe_col(row, i_host)
                    process_type = _safe_col(row, i_proc_type)
                    in_vitro_process_type = (
                        _safe_col(row, i_in_vitro_proc) if i_in_vitro_proc is not None else ""
                    )
                    disease = _safe_col(row, i_disease)
                    culture_condition = _safe_col(row, i_culture)
                    source_tissue = _safe_col(row, i_tissue)
                    cell_name = _safe_col(row, i_cell_name)
                    epitope_name = _safe_col(row, i_epitope)
                    qual_meas = _safe_col(row, i_qual)
                    assay_comments = _safe_col(row, i_assay_comments)
                    assay_method = _safe_col(row, i_method)
                    response_measured = _safe_col(row, i_resp)
                    ref_iri = _safe_col(row, i_ref_iri)
                    submission_id = _safe_col(row, i_sub_id)
                    ref_title = _safe_col(row, i_ref_title)
                    host_age = _safe_col(row, i_host_age)
                    host_mhc_types = _safe_col(row, i_host_mhc)
                    disease_stage = _safe_col(row, i_disease_stage)
                    ag_comments = _safe_col(row, i_ag_comments)
                    meas_units = _safe_col(row, i_units)
                    meas_ineq = _safe_col(row, i_ineq)
                    quant_meas = _safe_col(row, i_quant)

                record_id = ""
                if provenance is not None and record_csv is not None:
                    record_id = record_csv(row_number, row)
                if iri:
                    if provenance is not None:
                        if provenance.duplicate_assay(scan_id, iri, record_id):
                            continue
                    else:
                        if seen.seen_or_add(iri):
                            continue

                pmid_entry = pmid_cache.get(raw_pmid)
                if pmid_entry is None:
                    stripped_pmid = raw_pmid.strip()
                    if stripped_pmid:
                        try:
                            pmid: str | int = int(stripped_pmid)
                        except ValueError:
                            pmid = stripped_pmid
                    else:
                        pmid = ""
                    mhc_species_context = pmid_mhc_species_context(pmid)
                    if len(pmid_cache) >= cache_max:
                        pmid_cache.clear()
                    pmid_cache[raw_pmid] = (pmid, mhc_species_context)
                else:
                    pmid, mhc_species_context = pmid_entry

                assay_fields = (
                    qual_meas,
                    assay_comments,
                    assay_method,
                    response_measured,
                )
                assay_entry = assay_cache.get(assay_fields)
                if assay_entry is None:
                    assay_record = assay_annotations(*assay_fields)
                    new_assay_keys = tuple(assay_record)
                    assay_vals = tuple(assay_record.values())
                    is_binding_flag = bool(assay_record["is_binding_assay"])
                    assay_bucket = (
                        0 if assay_record["is_ms_observation"] else (1 if is_binding_flag else 2)
                    )
                    if len(assay_cache) >= cache_max:
                        assay_cache.clear()
                    assay_cache[assay_fields] = (
                        assay_record,
                        new_assay_keys,
                        assay_vals,
                        is_binding_flag,
                        assay_bucket,
                    )
                else:
                    (
                        assay_record,
                        new_assay_keys,
                        assay_vals,
                        is_binding_flag,
                        assay_bucket,
                    ) = assay_entry

                attr_key = (pmid, mhc_res_raw)
                attr_applies = attr_cache.get(attr_key)
                if attr_applies is None:
                    attr_applies = peptide_attribution_applies_to_row(pmid, mhc_res_raw)
                    if len(attr_cache) >= cache_max:
                        attr_cache.clear()
                    attr_cache[attr_key] = attr_applies

                mutation = _safe_col(row, mutation_col) if mutation_col is not None else ""
                parent = (
                    _safe_col(row, c["cedar_parent_raw"])
                    if mutation and "cedar_parent_raw" in c
                    else ""
                )
                molecule = (
                    _safe_col(row, c["cedar_source_molecule_raw"])
                    if mutation and "cedar_source_molecule_raw" in c
                    else ""
                )
                # Claim-bearing duplicates must reach the cross-source merge.
                if (
                    early_skip_active
                    and provenance is not None
                    and iri
                    and not attr_applies
                    and not mutation
                ):
                    known_target = known_assays.lookup(iri, assay_bucket)
                    if known_target is not None:
                        provenance.redirect(record_id, known_target, "database_copy")
                        continue

                if new_assay_keys != assay_keys:
                    assay_keys = new_assay_keys
                    fast_columns = None

                mhc_res_effective = apply_pmid_mhc_restriction_rewrite(pmid, mhc_res_raw)
                mhc_key = (mhc_res_effective, reported_mhc_class, mhc_species_context)
                mhc_entry = mhc_cache.get(mhc_key)
                if mhc_entry is None:
                    mhc_annotation = resolve_mhc_annotation(
                        mhc_res_effective,
                        reported_mhc_class,
                        mhc_species_context,
                    )
                    mhc_fields = mhc_annotation.as_record_fields()
                    mhc_non_pep = is_non_peptide_ligand(mhc_annotation.restriction)
                    new_mhc_keys = tuple(mhc_fields)
                    if len(mhc_cache) >= cache_max:
                        mhc_cache.clear()
                    mhc_cache[mhc_key] = (mhc_annotation, mhc_fields, mhc_non_pep, new_mhc_keys)
                else:
                    mhc_annotation, mhc_fields, mhc_non_pep, new_mhc_keys = mhc_entry
                if (
                    iri in reviewed_targets
                    and assay_bucket == 0
                    and qual_meas == "Positive"
                    and (i_iedb_mods is None or not _safe_col(row, i_iedb_mods).strip())
                    and i_assay_loc is not None
                    and i_mhc_ev_code is not None
                ):
                    target = corrected_target(
                        iri,
                        pmid,
                        dataset,
                        ref_iri,
                        assay_method,
                        _safe_col(row, i_assay_loc),
                        _safe_col(row, i_epitope),
                        _safe_col(row, i_mhc_ev_code),
                        reported_mhc_class,
                        mhc_res_raw,
                    )
                    if target:
                        # Never change the shared annotation for the deposited class.
                        mhc_annotation = replace(
                            resolve_mhc_annotation(
                                target["restriction"], target["class"], mhc_species_context
                            ),
                            mhc_class_reported=reported_mhc_class,
                            mhc_class_source="reviewed_target",
                            mhc_class_corrected=True,
                        )
                        mhc_fields = mhc_annotation.as_record_fields()
                if new_mhc_keys != mhc_keys:
                    mhc_keys = new_mhc_keys
                    fast_columns = None
                mhc_res = mhc_annotation.restriction

                # Species filtering: use MHC allele name (via mhcgnomes) as the
                # authoritative species source; when species_fallback=True and
                # mhcgnomes can't parse, fall back to host/species text columns.
                mhc_sp = mhc_annotation.mhc_species

                if mhc_species is not None:
                    if mhc_sp:
                        if mhc_sp != mhc_species:
                            continue
                    elif species_fallback:
                        if mhc_species not in (
                            normalize_species(host),
                            normalize_species(species),
                        ):
                            continue
                    else:
                        # Strict mode: unparseable MHC restriction → drop.
                        continue
                if mhc_class is not None and mhc_annotation.mhc_class != mhc_class:
                    continue
                if min_res_rank is not None:
                    res = classify_allele_resolution(mhc_res)
                    if allele_resolution_rank(res) > min_res_rank:
                        continue

                # Defer optional-column normalization until after duplicate,
                # cross-source early-skip, species, class, and resolution filters.
                mhc_ev_iri = (
                    (_safe_col(row, i_mhc_ev_iri).strip() or None)
                    if i_mhc_ev_iri is not None
                    else None
                )
                mhc_ev_code = (
                    row[i_mhc_ev_code].strip()
                    if i_mhc_ev_code is not None and i_mhc_ev_code < row_len and row[i_mhc_ev_code]
                    else ""
                )
                host_sex = (
                    normalize_host_sex(row[i_host_sex])
                    if i_host_sex is not None and i_host_sex < row_len and row[i_host_sex]
                    else ""
                )
                host_geo = (
                    normalize_host_geolocation(row[i_host_geo])
                    if i_host_geo is not None and i_host_geo < row_len and row[i_host_geo]
                    else ""
                )
                raw_n_tested = (
                    row[i_n_tested] if i_n_tested is not None and i_n_tested < row_len else ""
                )
                raw_n_resp = row[i_n_resp] if i_n_resp is not None and i_n_resp < row_len else ""
                raw_resp_freq = (
                    row[i_resp_freq] if i_resp_freq is not None and i_resp_freq < row_len else ""
                )
                if raw_n_tested or raw_n_resp or raw_resp_freq:
                    n_subj_tested, n_subj_resp, resp_freq_pct = parse_subject_counts(
                        raw_n_tested, raw_n_resp, raw_resp_freq
                    )
                else:
                    n_subj_tested, n_subj_resp, resp_freq_pct = None, None, float("nan")
                assay_loc = (
                    row[i_assay_loc].strip()
                    if i_assay_loc is not None and i_assay_loc < row_len and row[i_assay_loc]
                    else ""
                )
                iedb_mod_res = (
                    row[i_iedb_mod_res].strip()
                    if i_iedb_mod_res is not None
                    and i_iedb_mod_res < row_len
                    and row[i_iedb_mod_res]
                    else ""
                )
                iedb_mods = (
                    row[i_iedb_mods].strip()
                    if i_iedb_mods is not None and i_iedb_mods < row_len and row[i_iedb_mods]
                    else ""
                )
                pdb_id = (
                    normalize_pdb_id(row[i_pdb_id])
                    if i_pdb_id is not None and i_pdb_id < row_len and row[i_pdb_id]
                    else ""
                )
                ref_authors = (
                    row[i_ref_authors].strip()
                    if i_ref_authors is not None and i_ref_authors < row_len and row[i_ref_authors]
                    else ""
                )
                ref_journal = (
                    row[i_ref_journal].strip()
                    if i_ref_journal is not None and i_ref_journal < row_len and row[i_ref_journal]
                    else ""
                )
                ref_year = (
                    parse_reference_year(row[i_ref_date])
                    if i_ref_date is not None and i_ref_date < row_len and row[i_ref_date]
                    else None
                )
                src_mol = (
                    row[i_src_mol].strip()
                    if i_src_mol is not None and i_src_mol < row_len and row[i_src_mol]
                    else ""
                )
                src_mol_iri = (
                    row[i_src_mol_iri].strip()
                    if i_src_mol_iri is not None and i_src_mol_iri < row_len and row[i_src_mol_iri]
                    else ""
                )
                mol_parent = (
                    row[i_mol_parent].strip()
                    if i_mol_parent is not None and i_mol_parent < row_len and row[i_mol_parent]
                    else ""
                )
                mol_parent_iri = (
                    row[i_mol_parent_iri].strip()
                    if i_mol_parent_iri is not None
                    and i_mol_parent_iri < row_len
                    and row[i_mol_parent_iri]
                    else ""
                )
                raw_start_pos = (
                    row[i_start_pos] if i_start_pos is not None and i_start_pos < row_len else ""
                )
                raw_end_pos = (
                    row[i_end_pos] if i_end_pos is not None and i_end_pos < row_len else ""
                )
                if raw_start_pos or raw_end_pos:
                    ep_start_pos, ep_end_pos = parse_epitope_positions(raw_start_pos, raw_end_pos)
                else:
                    ep_start_pos, ep_end_pos = None, None

                # Per-PMID source-organism curation (#307): fill the source proteome
                # for self-peptidome datasets IEDB left blank / "unidentified".  Only
                # fills genuinely-unresolved rows, and only for PMIDs explicitly
                # curated in pmid_overrides.yaml (NOT a blanket source=host rule).
                if not src_org or src_org.strip().lower() == "unidentified":
                    curated_src, curated_spc = pmid_source_organism(pmid)
                    if curated_src:
                        src_org = curated_src
                        if not species or species.strip().lower() == "unidentified":
                            species = curated_spc

                # Per-PMID provenance curation (#314): fill blank source_tissue /
                # cell_name / disease / culture_condition for epitope-ID papers IEDB
                # left unlabeled, from the PMID's pmid_overrides entry.  Fills before
                # classification so a curated cell line classifies correctly.  Only
                # fills unresolved values.  IEDB's "Other"/"unidentified" sentinels
                # (for source_tissue or cell_name) count as unresolved, so curating
                # the real value replaces them (#36 / "Other"-tissue papers).
                _cell_unresolved = cell_unresolved_cache.get(cell_name)
                if _cell_unresolved is None:
                    _cell_unresolved = cell_name.strip().lower() in _UNINFORMATIVE_CELL_NAMES
                    if len(cell_unresolved_cache) >= cache_max:
                        cell_unresolved_cache.clear()
                        cell_unresolved_cache[""] = True
                    cell_unresolved_cache[cell_name] = _cell_unresolved
                _tissue_unresolved = tissue_unresolved_cache.get(source_tissue)
                if _tissue_unresolved is None:
                    _tissue_unresolved = source_tissue.strip().lower() in _UNRESOLVED_TISSUE
                    if len(tissue_unresolved_cache) >= cache_max:
                        tissue_unresolved_cache.clear()
                        tissue_unresolved_cache[""] = True
                    tissue_unresolved_cache[source_tissue] = _tissue_unresolved
                if not (
                    not _tissue_unresolved
                    and not _cell_unresolved
                    and disease
                    and culture_condition
                ):
                    _prov = pmid_provenance(pmid)
                    if _prov:
                        if _tissue_unresolved and _prov.get("source_tissue"):
                            source_tissue = _prov["source_tissue"]
                        if _cell_unresolved and _prov.get("cell_name"):
                            cell_name = _prov["cell_name"]
                        disease = disease or _prov.get("disease", "")
                        culture_condition = culture_condition or _prov.get("culture_condition", "")

                # IEDB embeds PTMs inline in the Epitope|Name column
                # (e.g. "LQPFPQPQLPY + DEAM(Q8)"). Pull them into structured
                # columns so length filters, AA validation, and model
                # training inputs see clean sequences while PTM information
                # is preserved alongside (#194).
                # A charge or a component separator in a chemical name is not a PTM.
                if "+" not in epitope_name or ligand_type in NONLINEAR_TYPES:
                    bare_peptide = epitope_name.strip() if epitope_name else ""
                    peptide_modifications_str = ""
                    has_ptm = False
                    peptide_extended = bare_peptide
                else:
                    (
                        bare_peptide,
                        peptide_modifications_str,
                        has_ptm,
                        peptide_extended,
                    ) = parse_peptide_modifications(epitope_name)

                classify_key = None
                is_monoallelic_flag = False
                if classify_source:
                    classify_ag_comments = (
                        ag_comments
                        if (pmid in ag_comment_rule_keys or submission_id in ag_comment_rule_keys)
                        else ""
                    )
                    classify_key = (
                        process_type,
                        in_vitro_process_type,
                        disease,
                        culture_condition,
                        source_tissue,
                        cell_name,
                        pmid,
                        mhc_res,
                        mhc_species_context,
                        submission_id,
                        assay_comments,
                        classify_ag_comments,
                    )
                    classify_entry = classify_cache.get(classify_key)
                    if classify_entry is None:
                        classify_result = classify_ms_row(
                            process_type,
                            disease,
                            culture_condition,
                            source_tissue,
                            cell_name,
                            pmid,
                            mhc_restriction=mhc_res,
                            mhc_species_context=mhc_species_context,
                            submission_id=submission_id,
                            assay_comments=assay_comments,
                            antigen_processing_comments=classify_ag_comments,
                            in_vitro_process_type=in_vitro_process_type,
                        )
                        if not classify_extra_keys:
                            classify_extra_keys = tuple(
                                k for k in classify_result if k not in mhc_fields
                            )
                            fast_columns = None
                            if set(classify_result) & _RESERVED_COLS:
                                fast_path_ok = False
                        classify_extra_vals = tuple(
                            map(classify_result.__getitem__, classify_extra_keys)
                        )
                        is_monoallelic_flag = bool(classify_result.get("is_monoallelic", False))
                        if len(classify_cache) >= cache_max:
                            classify_cache.clear()
                        classify_cache[classify_key] = (
                            classify_result,
                            classify_extra_vals,
                            is_monoallelic_flag,
                        )
                    else:
                        classify_result, classify_extra_vals, is_monoallelic_flag = classify_entry

                restrict_key = (
                    mhc_res,
                    pmid,
                    submission_id,
                    is_binding_flag,
                    is_monoallelic_flag,
                    process_type,
                    disease,
                    culture_condition,
                    source_tissue,
                    cell_name,
                    assay_comments,
                    assay_method,
                    response_measured,
                    qual_meas,
                    mhc_ev_code,
                )
                restrict_result = restrict_cache.get(restrict_key)
                if restrict_result is None:
                    restrict_result = restriction_evidence_for_row(
                        mhc_res,
                        pmid=pmid,
                        submission_id=submission_id,
                        is_binding_assay=is_binding_flag,
                        is_monoallelic=is_monoallelic_flag,
                        process_type=process_type,
                        disease=disease,
                        culture_condition=culture_condition,
                        source_tissue=source_tissue,
                        cell_name=cell_name,
                        assay_comments=assay_comments,
                        assay_method=assay_method,
                        response_measured=response_measured,
                        qualitative_measurement=qual_meas,
                        mhc_restriction_evidence_code=mhc_ev_code,
                    )
                    if len(restrict_cache) >= cache_max:
                        restrict_cache.clear()
                    restrict_cache[restrict_key] = restrict_result

                row_mhc_class = str(
                    classify_result.get("mhc_class", mhc_fields.get("mhc_class", ""))
                    if classify_source
                    else mhc_fields.get("mhc_class", "")
                )
                per_sample_typings: tuple[tuple[str, frozenset[str]], ...] = ()
                capture_locations = None
                if bare_peptide and attr_applies:
                    capture_locations = capture_locations_for_assay(
                        pmid, iri, bare_peptide, mhc_res_raw
                    )
                    if _attr_accepts_scope:
                        per_sample_typings = attribute_peptide_to_per_sample_typings(
                            pmid,
                            bare_peptide,
                            mhc_class=row_mhc_class,
                            source_tissue=source_tissue,
                            disease=disease,
                        )
                    else:
                        per_sample_typings = attribute_peptide_to_per_sample_typings(
                            pmid, bare_peptide
                        )
                    if capture_locations is not None:
                        per_sample_typings = tuple(
                            pair for pair in per_sample_typings if pair[0] in capture_locations
                        )
                        if capture_locations and (
                            assay_bucket != 0
                            or row_mhc_class != "II"
                            or len(per_sample_typings) != len(capture_locations)
                        ):
                            raise ValueError(f"Inconsistent MS capture attribution for {iri}")
                is_predicted_row = restrict_result == "predicted" and not is_monoallelic_flag
                quant_val = _parse_float(quant_meas) if quant_meas else float("nan")
                materials = material_values(row, material_positions)
                exclude_ligand = mhc_non_pep or ligand_type == "non_peptidic"
                type_iri, ontology_code = assay_type_fields(
                    row[i_type] if i_type is not None and i_type < row_len else ""
                )

                if per_sample_typings or not fast_path_ok:
                    record: dict = {
                        "peptide": bare_peptide,
                        "peptide_modifications": peptide_modifications_str,
                        "has_ptm": has_ptm,
                        "peptide_extended": peptide_extended,
                        **mhc_fields,
                        "epitope_mutation_raw": mutation,
                        "cedar_parent_raw": parent,
                        "cedar_source_molecule_raw": molecule,
                        "assay_iri": iri,
                        "reference_iri": ref_iri,
                        "pmid": pmid,
                        "submission_id": submission_id,
                        "reference_title": ref_title,
                        "reference_authors": ref_authors,
                        "reference_journal": ref_journal,
                        "reference_year": ref_year,
                        "source_molecule": src_mol,
                        "source_molecule_iri": src_mol_iri,
                        "molecule_parent": mol_parent,
                        "molecule_parent_iri": mol_parent_iri,
                        "epitope_start_pos": ep_start_pos,
                        "epitope_end_pos": ep_end_pos,
                        "iedb_modified_residues": iedb_mod_res,
                        "iedb_modifications": iedb_mods,
                        **dict(zip(MATERIAL_COLUMNS, materials, strict=True)),
                        "ligand_type": ligand_type,
                        "is_non_peptide_restriction": mhc_non_pep,
                        "source_organism": src_org,
                        "species": species,
                        "host": host,
                        "host_sex": host_sex,
                        "host_age": host_age,
                        "host_geolocation": host_geo,
                        "host_mhc_types": host_mhc_types,
                        "process_type": process_type,
                        "in_vitro_process_type": in_vitro_process_type,
                        "disease": disease,
                        "disease_stage": disease_stage,
                        "source_tissue": source_tissue,
                        "cell_name": cell_name,
                        "culture_condition": culture_condition,
                        "antigen_processing_comments": ag_comments,
                        "assay_location_in_reference": assay_loc,
                        "assay_comments": assay_comments,
                        "qualitative_measurement": qual_meas,
                        "assay_method": assay_method,
                        "response_measured": response_measured,
                        "assay_type_iri": type_iri,
                        "assay_ontology_code": ontology_code,
                        "measurement_units": meas_units,
                        "measurement_inequality": meas_ineq,
                        "quantitative_measurement": quant_meas,
                        "quantitative_value": quant_val,
                        "n_subjects_tested": n_subj_tested,
                        "n_subjects_responded": n_subj_resp,
                        "response_frequency_pct": resp_freq_pct,
                        "pdb_id": pdb_id,
                        "mhc_restriction_evidence_code": mhc_ev_code,
                        "mhc_restriction_evidence_iri": mhc_ev_iri,
                        **assay_record,
                        "is_non_peptide_ligand": exclude_ligand,
                    }
                    if classify_source:
                        record.update(classify_result)
                    record["restriction_evidence"] = restrict_result

                    if per_sample_typings:
                        # Multi-donor split: one emitted record per matched donor.
                        for sample_label, donor_alleles in per_sample_typings:
                            donor_allele_set, donor_prov, donor_size = expand_allele_set(
                                mhc_res,
                                host_mhc_types,
                                pmid,
                                row_mhc_class,
                                donor_alleles,
                                species_context=mhc_species_context,
                                predicted_restriction=is_predicted_row,
                            )
                            donor_record = dict(record)
                            donor_record["mhc_allele_set"] = donor_allele_set
                            donor_record["mhc_allele_provenance"] = donor_prov
                            donor_record["mhc_allele_set_size"] = donor_size
                            donor_record["attributed_sample_label"] = sample_label
                            if capture_locations is not None:
                                if (
                                    not donor_size
                                    or set(donor_allele_set.split(";")) != donor_alleles
                                ):
                                    raise ValueError(f"Incompatible capture candidates for {iri}")
                                donor_record["assay_location_in_reference"] = ", ".join(
                                    filter(None, (assay_loc, capture_locations[sample_label]))
                                )
                            ms_conf = peptide_ms_confidence_for_sample(
                                pmid, bare_peptide, sample_label
                            )
                            if ms_conf is not None:
                                donor_record["ms_confidence_tier"] = ms_conf["ms_confidence_tier"]
                                donor_record["ms_id_evidence"] = ms_conf["ms_id_evidence"]
                                donor_record["ms_psm_count"] = ms_conf["ms_psm_count"]
                                donor_record["ms_qvalue"] = ms_conf["ms_qvalue"]
                                donor_record["ms_pep"] = ms_conf["ms_pep"]
                                donor_record["ms_confidence_source"] = ms_conf[
                                    "ms_confidence_source"
                                ]
                            else:
                                donor_record["ms_confidence_tier"] = "unreported"
                                donor_record["ms_id_evidence"] = "unreported"
                                donor_record["ms_psm_count"] = None
                                donor_record["ms_qvalue"] = float("nan")
                                donor_record["ms_pep"] = float("nan")
                                donor_record["ms_confidence_source"] = ""
                            if classify_source:
                                sample_mode = _arm_antigen_mode(
                                    load_pmid_overrides().get(pmid, {}), sample_label
                                )
                                if sample_mode != "unknown":
                                    donor_record["antigen_expression_mode"] = sample_mode
                            if provenance is not None:
                                donor_record["provenance_id"] = provenance.observe(
                                    record_id, sample_label
                                )
                            # Promote a narrowed class-only set to ``mhc_restriction``
                            # (#45). Keep source restrictions separate from reviewed
                            # capture candidates (#1534) and predictions (#414, #1067).
                            if (
                                capture_locations is None
                                and not is_predicted_row
                                and promote_class_candidates(
                                    donor_prov,
                                    donor_size,
                                    is_ms=assay_bucket == 0,
                                    monoallelic=is_monoallelic_flag,
                                )
                            ):
                                donor_annotation = resolve_mhc_annotation(
                                    donor_allele_set,
                                    reported_mhc_class,
                                    mhc_species_context,
                                )
                                donor_record.update(donor_annotation.as_record_fields())
                            if part_buffers is not None:
                                target_buf = part_buffers[assay_bucket]
                                target_buf.append(donor_record)
                                if target_buf.n_rows >= chunk_size:
                                    _flush_partition(assay_bucket)
                            else:
                                rows.append(donor_record)
                        continue

                    expand_key = (
                        mhc_res,
                        host_mhc_types,
                        pmid,
                        row_mhc_class,
                        mhc_species_context,
                        is_predicted_row,
                    )
                    expand_result = expand_cache.get(expand_key)
                    if expand_result is None:
                        expand_result = expand_allele_set(
                            mhc_res,
                            host_mhc_types,
                            pmid,
                            row_mhc_class,
                            empty_frozenset,
                            species_context=mhc_species_context,
                            predicted_restriction=is_predicted_row,
                        )
                        if len(expand_cache) >= cache_max:
                            expand_cache.clear()
                        expand_cache[expand_key] = expand_result
                    allele_set, set_provenance, set_size = expand_result
                    record["mhc_allele_set"] = allele_set
                    record["mhc_allele_provenance"] = set_provenance
                    record["mhc_allele_set_size"] = set_size
                    record["attributed_sample_label"] = ""
                    record["ms_confidence_tier"] = "unreported"
                    record["ms_id_evidence"] = "unreported"
                    record["ms_psm_count"] = None
                    record["ms_qvalue"] = float("nan")
                    record["ms_pep"] = float("nan")
                    record["ms_confidence_source"] = ""
                    if provenance is not None:
                        record["provenance_id"] = provenance.observe(record_id)
                    if not is_predicted_row and promote_class_candidates(
                        set_provenance,
                        set_size,
                        is_ms=assay_bucket == 0,
                        monoallelic=is_monoallelic_flag,
                    ):
                        promoted_annotation = resolve_mhc_annotation(
                            allele_set,
                            reported_mhc_class,
                            mhc_species_context,
                        )
                        record.update(promoted_annotation.as_record_fields())
                    if part_buffers is not None:
                        target_buf = part_buffers[assay_bucket]
                        target_buf.append(record)
                        if target_buf.n_rows >= chunk_size:
                            _flush_partition(assay_bucket)
                    else:
                        rows.append(record)
                    continue

                expand_key = (
                    mhc_res,
                    host_mhc_types,
                    pmid,
                    row_mhc_class,
                    mhc_species_context,
                    is_predicted_row,
                )
                expand_result = expand_cache.get(expand_key)
                if expand_result is None:
                    expand_result = expand_allele_set(
                        mhc_res,
                        host_mhc_types,
                        pmid,
                        row_mhc_class,
                        empty_frozenset,
                        species_context=mhc_species_context,
                        predicted_restriction=is_predicted_row,
                    )
                    if len(expand_cache) >= cache_max:
                        expand_cache.clear()
                    expand_cache[expand_key] = expand_result
                allele_set, set_provenance, set_size = expand_result

                # Retain historical class-only promotion (#45). New gene/locus
                # inference remains a separate candidate set even for a singleton;
                # predicted single-allele rows preserve mhc_restriction (#1067).
                use_promoted = not is_predicted_row and promote_class_candidates(
                    set_provenance,
                    set_size,
                    is_ms=assay_bucket == 0,
                    monoallelic=is_monoallelic_flag,
                )
                if use_promoted:
                    promoted_key = (allele_set, reported_mhc_class, mhc_species_context)
                    promoted_fields = promoted_cache.get(promoted_key)
                    if promoted_fields is None:
                        promoted_fields = resolve_mhc_annotation(
                            allele_set,
                            reported_mhc_class,
                            mhc_species_context,
                        ).as_record_fields()
                        if len(promoted_cache) >= cache_max:
                            promoted_cache.clear()
                        promoted_cache[promoted_key] = promoted_fields
                else:
                    promoted_key = None
                    promoted_fields = None

                merged_mhc_state = (mhc_key, classify_key, promoted_key)
                effective_mhc_vals = merged_mhc_cache.get(merged_mhc_state)
                if effective_mhc_vals is None:
                    if use_promoted and promoted_fields is not None:
                        merged_mhc = (
                            {**mhc_fields, **classify_result, **promoted_fields}
                            if classify_source
                            else {**mhc_fields, **promoted_fields}
                        )
                        effective_mhc_vals = tuple(map(merged_mhc.__getitem__, mhc_keys))
                    elif classify_source:
                        merged_mhc = {**mhc_fields, **classify_result}
                        effective_mhc_vals = tuple(map(merged_mhc.__getitem__, mhc_keys))
                    else:
                        effective_mhc_vals = tuple(mhc_fields.values())
                    if len(merged_mhc_cache) >= cache_max:
                        merged_mhc_cache.clear()
                    merged_mhc_cache[merged_mhc_state] = effective_mhc_vals

                if fast_columns is None:
                    fast_columns = (
                        _PREFIX_COLS
                        + mhc_keys
                        + _MIDDLE_COLS
                        + assay_keys
                        + ("is_non_peptide_ligand",)
                        + classify_extra_keys
                        + _SUFFIX_COLS
                    )

                target_buf = part_buffers[assay_bucket] if part_buffers is not None else rows
                if has_provenance:
                    prov_id = provenance.observe(record_id)
                    target_buf.append_tuple(
                        fast_columns,
                        (
                            bare_peptide,
                            peptide_modifications_str,
                            has_ptm,
                            peptide_extended,
                            *effective_mhc_vals,
                            mutation,
                            parent,
                            molecule,
                            iri,
                            ref_iri,
                            pmid,
                            submission_id,
                            ref_title,
                            ref_authors,
                            ref_journal,
                            ref_year,
                            src_mol,
                            src_mol_iri,
                            mol_parent,
                            mol_parent_iri,
                            ep_start_pos,
                            ep_end_pos,
                            iedb_mod_res,
                            iedb_mods,
                            *materials,
                            ligand_type,
                            mhc_non_pep,
                            src_org,
                            species,
                            host,
                            host_sex,
                            host_age,
                            host_geo,
                            host_mhc_types,
                            process_type,
                            in_vitro_process_type,
                            disease,
                            disease_stage,
                            source_tissue,
                            cell_name,
                            culture_condition,
                            ag_comments,
                            assay_loc,
                            assay_comments,
                            qual_meas,
                            assay_method,
                            response_measured,
                            type_iri,
                            ontology_code,
                            meas_units,
                            meas_ineq,
                            quant_meas,
                            quant_val,
                            n_subj_tested,
                            n_subj_resp,
                            resp_freq_pct,
                            pdb_id,
                            mhc_ev_code,
                            mhc_ev_iri,
                            *assay_vals,
                            exclude_ligand,
                            *classify_extra_vals,
                            restrict_result,
                            allele_set,
                            set_provenance,
                            set_size,
                            "",
                            "unreported",
                            "unreported",
                            None,
                            float("nan"),
                            float("nan"),
                            "",
                            prov_id,
                        ),
                    )
                else:
                    target_buf.append_tuple(
                        fast_columns,
                        (
                            bare_peptide,
                            peptide_modifications_str,
                            has_ptm,
                            peptide_extended,
                            *effective_mhc_vals,
                            mutation,
                            parent,
                            molecule,
                            iri,
                            ref_iri,
                            pmid,
                            submission_id,
                            ref_title,
                            ref_authors,
                            ref_journal,
                            ref_year,
                            src_mol,
                            src_mol_iri,
                            mol_parent,
                            mol_parent_iri,
                            ep_start_pos,
                            ep_end_pos,
                            iedb_mod_res,
                            iedb_mods,
                            *materials,
                            ligand_type,
                            mhc_non_pep,
                            src_org,
                            species,
                            host,
                            host_sex,
                            host_age,
                            host_geo,
                            host_mhc_types,
                            process_type,
                            in_vitro_process_type,
                            disease,
                            disease_stage,
                            source_tissue,
                            cell_name,
                            culture_condition,
                            ag_comments,
                            assay_loc,
                            assay_comments,
                            qual_meas,
                            assay_method,
                            response_measured,
                            type_iri,
                            ontology_code,
                            meas_units,
                            meas_ineq,
                            quant_meas,
                            quant_val,
                            n_subj_tested,
                            n_subj_resp,
                            resp_freq_pct,
                            pdb_id,
                            mhc_ev_code,
                            mhc_ev_iri,
                            *assay_vals,
                            exclude_ligand,
                            *classify_extra_vals,
                            restrict_result,
                            allele_set,
                            set_provenance,
                            set_size,
                            "",
                            "unreported",
                            "unreported",
                            None,
                            float("nan"),
                            float("nan"),
                            "",
                        ),
                    )
                if part_buffers is not None and target_buf.n_rows >= chunk_size:
                    _flush_partition(assay_bucket)
        finally:
            if pbar is not None:
                if tell is not None and source_bytes > last_bytes:
                    pbar.update(source_bytes - last_bytes)
                pbar.close()
            # Close the wrapped file handle explicitly — relying on garbage
            # collection produced ResourceWarnings under pytest's strict-
            # warning filters (the noqa: SIM115 in _open_csv signals the
            # close lives at the call site).
            fh.close()

    if partitioned:
        import pyarrow as pa

        assert part_chunks is not None
        for bucket_idx in range(3):
            _flush_partition(bucket_idx)
        tables = []
        for bucket_idx in range(3):
            chunks = part_chunks[bucket_idx]
            if not chunks:
                tables.append(None)
            elif len(chunks) == 1:
                tables.append(chunks[0])
            else:
                tables.append(pa.concat_tables(chunks, promote_options="permissive"))
            chunks.clear()
        pa.default_memory_pool().release_unused()
        empty_schema = (
            _empty_schema_from_table(first_flushed_table)
            if first_flushed_table is not None
            else pd.DataFrame()
        )
        return (
            tables[0],
            tables[1],
            tables[2],
            empty_schema,
            (part_counts[0], part_counts[1], part_counts[2]),
        )

    return rows.to_frame()
