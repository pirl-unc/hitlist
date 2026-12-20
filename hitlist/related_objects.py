"""IEDB/CEDAR experimental material evidence, separate from record lineage (#1422)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

from .assays import ASSAY_TYPE_COLUMNS, assay_type_fields
from .ligand_types import LIGAND_COLUMNS, ligand_types
from .provenance import _verified_ligand_columns

RELATED_FIELDS = {
    "related_object_epitope_relation": "Epitope Relation",
    "related_object_type": "Object Type",
    "related_object_name": "Name",
    "related_object_start_pos": "Starting Position",
    "related_object_end_pos": "Ending Position",
    "related_object_iri": "IRI",
    "related_object_synonyms": "Synonyms",
    "related_object_source_molecule": "Source Molecule",
    "related_object_source_molecule_iri": "Source Molecule IRI",
    "related_object_molecule_parent": "Molecule Parent",
    "related_object_molecule_parent_iri": "Molecule Parent IRI",
    "related_object_source_organism": "Source Organism",
    "related_object_source_organism_iri": "Source Organism IRI",
    "related_object_species": "Species",
    "related_object_species_iri": "Species IRI",
}
MATERIAL_HEADERS = {
    "epitope_object_type_raw": ["Epitope | Object Type"],
    "epitope_comments": ["Epitope | Comments"],
    "epitope_reference_name": ["Epitope | Reference Name"],
    "epitope_iri": ["Epitope | Epitope IRI"],
    "epitope_object_iri": ["Epitope | IRI"],
    **{name: [f"Related Object | {field}"] for name, field in RELATED_FIELDS.items()},
}
POSITION_COLUMNS = ("related_object_start_pos", "related_object_end_pos")
MATERIAL_COLUMNS = ("epitope_name_raw", "reported_mhc_name_raw", *MATERIAL_HEADERS)
MATERIAL_CONTEXT = (
    *MATERIAL_COLUMNS,
    *LIGAND_COLUMNS,
    "iedb_modifications",
    "iedb_modified_residues",
)
_SOURCE_NAMES = {
    "epitope_name_raw": "epitope_name",
    "reported_mhc_name_raw": "mhc_restriction",
    "reference_iri": "ref_iri",
}
_POSITIONS = tuple(MATERIAL_COLUMNS.index(key) for key in POSITION_COLUMNS)


def material_indices(columns: dict[str, int]) -> tuple[int | None, ...]:
    return tuple(columns.get(_SOURCE_NAMES.get(name, name)) for name in MATERIAL_COLUMNS)


def material_values(row: list[str], indices: tuple[int | None, ...]) -> tuple:
    """Read the tested form even for records with no related material."""
    size = len(row)
    result: list[str | int | None] = [
        (row[i].strip() or None) if i is not None and i < size else None for i in indices
    ]
    for index in _POSITIONS:
        value = result[index]
        if isinstance(value, str):
            result[index] = int(value) if value.isdecimal() else None
    return tuple(result)


_LOCATORS = ("provenance_id", "source_record_id", "source_dataset", "source_row")
_CONTEXT = (
    "assay_iri",
    "reference_iri",
    "assay_method",
    "response_measured",
    "assay_location_in_reference",
    "assay_comments",
    "pdb_id",
    "iedb_modified_residues",
    "iedb_modifications",
)


def project_contributor_materials(
    contributors: pd.DataFrame, *, source_csv: Path | None = None, source_sha256: str | None = None
) -> pd.DataFrame:
    """Return material evidence at contributor grain, retaining both source keys.

    Use one provider at a time. Older bundles require the original CSV header
    and its digest from observations_meta.json. The values come from the
    captured contributor payload, including copies redirected during a build.
    """
    if (
        not set(contributors.source_dataset).issubset({"iedb", "cedar"})
        or contributors.source_dataset.nunique() > 1
    ):
        raise ValueError("Select contributors from a single IEDB or CEDAR source")
    layout = None
    if source_csv is not None:
        columns = _verified_ligand_columns(source_csv, source_sha256)
        layout = material_indices(columns)
    records = []
    for row in contributors.itertuples(index=False):
        fields = json.loads(str(row.original_fields))
        if layout is None:
            if (
                "related_object_epitope_relation" not in fields
                and "epitope_object_type_raw" not in fields
            ):
                raise ValueError(
                    "This capture requires source_csv and source_sha256 for the original headers"
                )
            cells = [fields.get(_SOURCE_NAMES.get(k, k), "") for k in MATERIAL_COLUMNS]
            material = material_values(cells, tuple(range(len(cells))))
            raw_type = fields.get("assay_type_iri", "")
        else:
            cells = json.loads(str(row.source_row_values))
            for field in ("assay_iri", "ref_iri", "epitope_name", "mhc_restriction"):
                i = columns[field]
                if i >= len(cells) or cells[i] != fields[field]:
                    raise ValueError(f"Contributor field disagrees with supplied header: {field}")
            material = material_values(cells, layout)
            type_index = columns.get("assay_type_iri")
            raw_type = (
                cells[type_index] if type_index is not None and type_index < len(cells) else ""
            )
        context = tuple(fields.get(_SOURCE_NAMES.get(k, k), "").strip() or None for k in _CONTEXT)
        records.append((*context, *assay_type_fields(raw_type), *material))
    out = pd.DataFrame(
        records,
        columns=[*_CONTEXT, *ASSAY_TYPE_COLUMNS, *MATERIAL_COLUMNS],
        index=contributors.index,
    )
    for key in out:
        out[key] = (
            out[key].astype("Int64") if key in POSITION_COLUMNS else out[key].astype("string")
        )
    out["ligand_type"] = ligand_types(out)
    return pd.concat([contributors[list(_LOCATORS)], out], axis=1)


_KEY = ("reference_iri", "reported_mhc_name_raw", "assay_method")


def _text(frame: pd.DataFrame, name: str) -> pd.Series:
    return frame[name].astype("string").fillna("").str.strip()


def _candidate_positions(
    frame: pd.DataFrame, queries: pd.DataFrame, *, match_response: bool
) -> dict[int, list[int]]:
    """Index only requested forms. Positions are independent of caller index labels."""
    keys = [*_KEY, *(["response_measured"] if match_response else [])]
    names = _text(queries, "related_object_name")
    # The raw name includes the source's modification suffix. A bare peptide
    # produced by a sequence parser cannot substitute for the tested form.
    forms = _text(frame, "epitope_name_raw")
    selected = forms.ne("") & forms.isin(names.unique())
    pool = frame.loc[selected]

    def records(table, name, iri):
        cols = [*keys, name, "provenance_id", "assay_iri"]
        identifiers = _text(table, iri) if iri in table else [""] * len(table)
        return zip(table.index, *(_text(table, c) for c in cols), identifiers, strict=True)

    index: dict[tuple, list[tuple[int, str, str, str]]] = {}
    for pos, *key, provenance, assay, iri in records(
        pool, "epitope_name_raw", "epitope_object_iri"
    ):
        if all(key) and provenance:
            index.setdefault(tuple(key), []).append((pos, provenance, assay, iri))
    matches = {}
    for pos, *key, provenance, assay, iri in records(
        queries, "related_object_name", "related_object_iri"
    ):
        if not all(key) or not provenance:
            continue
        matches[pos] = [
            i
            for i, other, other_assay, other_iri in index.get(tuple(key), ())
            if other != provenance
            and (not assay or other_assay != assay)
            and (not iri or not other_iri or iri == other_iri)
        ]
    return matches


def annotate_related_objects(frame: pd.DataFrame, *, match_response: bool = True) -> pd.DataFrame:
    """Screen reported material names within the supplied observation table.

    Keep one row per input, even for multiple candidates. A single hit links
    to a material and its observation provenance only. Set match_response=False
    for a cross-endpoint material search within the same method and target.
    """
    rows = frame.reset_index(drop=True)
    has_relation = _text(rows, "related_object_epitope_relation").ne("")
    selected = has_relation & _text(rows, "related_object_name").ne("")
    status = pd.Series("no_relation", index=rows.index, dtype="string")
    status.loc[has_relation] = "missing_name"
    status.loc[selected] = "incomplete_context"
    counts = pd.Series(pd.NA, index=rows.index, dtype="Int64")
    links = pd.Series(pd.NA, index=rows.index, dtype="string")
    iris = links.copy()
    if selected.any():
        matches = _candidate_positions(rows, rows.loc[selected], match_response=match_response)
        sizes = pd.Series({i: len(v) for i, v in matches.items()}, dtype="int64")
        counts.loc[sizes.index] = sizes
        status.loc[sizes.index] = "none"
        status.loc[sizes.index[sizes.gt(1)]] = "many"
        singles = sizes.index[sizes.eq(1)]
        status.loc[singles] = "one"
        candidates = rows.iloc[[matches[i][0] for i in singles]]
        links.loc[singles] = candidates.provenance_id.astype("string").array
        iris.loc[singles] = candidates.assay_iri.astype("string").array
    return frame.assign(
        related_object_match_status=status.array,
        n_related_candidates=counts.array,
        related_candidate_provenance_id=links.array,
        related_candidate_assay_iri=iris.array,
    )


def reference_measurement(
    frame: pd.DataFrame, provenance_id: str, *, panel: str | None = None
) -> pd.Series:
    """Return a unique numeric observation at an explicitly supplied source panel.

    The panel is an exact assay_location_in_reference. A material link by
    itself never chooses a denominator or transfers a value between panels.
    """
    if (
        not isinstance(panel, str)
        or not panel.strip()
        or "assay_location_in_reference" not in frame
    ):
        raise ValueError("An explicit reference panel is required")
    rows = frame.reset_index(drop=True)
    query = rows.loc[rows.provenance_id.eq(provenance_id)]
    if len(query) != 1 or not _text(query, "related_object_epitope_relation").ne("").all():
        raise ValueError("Expected one source observation reporting a relation")
    matches = _candidate_positions(rows, query, match_response=False)
    hits = rows.iloc[matches.get(query.index[0], [])]
    hits = hits.loc[_text(hits, "assay_location_in_reference").eq(panel.strip())]
    if len(hits) != 1:
        raise ValueError("Expected one reference measurement in the specified panel")
    result = hits.iloc[0]
    for key in ("quantitative_value", "quantitative_measurement", "measurement_value"):
        try:
            value = float(str(result.get(key)))
        except ValueError:
            continue
        if math.isfinite(value):
            return result.copy()
    raise ValueError("Reference panel does not contain a reported measurement")
