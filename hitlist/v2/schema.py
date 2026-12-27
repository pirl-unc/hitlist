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

"""Canonical Arrow schemas and referential-integrity verifiers for Hitlist v2 (#1740).

Star-schema layout inside a single canonical release directory (``releases/vN/``):

- **5 reference / dimension tables** (small, pre-resolved once, integer FKs):
  1. ``mhc.parquet`` (PK: ``mhc_id: int32``)
  2. ``proteins.parquet`` (PK: ``protein_id: int32`` — content-deduplicated across releases)
  3. ``peptide_mappings.parquet`` (bridge: ``peptide`` <-> ``protein_id`` + flanks)
  4. ``expression.parquet`` (RNA TPM + bulk protein abundance keyed by ``expression_profile_id``)
  5. ``samples.parquet`` (PK: ``sample_id: int32`` — shared study/protocol/APC/split/embargo hub)

- **6 physics-scoped fact tables** sharing one identical 8-column core prefix:
  1. ``mhc_ms_peptides.parquet`` (MHC-eluted MS: presence, quant, replicates, LoD, charge, RT, 1/K0)
  2. ``bulk_ms_peptides.parquet`` (identical schema for non-MHC shotgun & synthetic MS libraries)
  3. ``pmhc_assays.parquet`` (quantitative affinity, qualitative binding, yeast display, stability)
  4. ``processing_assays.parquet`` (proteasome, TAP, ERAP, tapasin/TAPBPR, cathepsin)
  5. ``receptor_assays.parquet`` (T-cell, TCR, KIR, NKG2)
  6. ``contrasts.parquet`` (paired KO/OE, DIA-vs-DDA, +/-HLA-DM, cytokine, isoform/allotype)

- **Optional audit sidecar:** ``provenance.parquet`` (not required for ML training).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as _pa_compute
import pyarrow.parquet as pq

pc: Any = _pa_compute

FORMAT_NAME: str = "hitlist-release-v2"
SCHEMA_VERSION: int = 4

DIMENSION_TABLES: tuple[str, ...] = (
    "mhc.parquet",
    "proteins.parquet",
    "peptide_mappings.parquet",
    "expression.parquet",
    "samples.parquet",
)

FACT_TABLES: tuple[str, ...] = (
    "mhc_ms_peptides.parquet",
    "bulk_ms_peptides.parquet",
    "pmhc_assays.parquet",
    "processing_assays.parquet",
    "receptor_assays.parquet",
    "contrasts.parquet",
)

OBSERVATION_FACT_TABLES: tuple[str, ...] = (
    "mhc_ms_peptides.parquet",
    "bulk_ms_peptides.parquet",
    "pmhc_assays.parquet",
    "processing_assays.parquet",
    "receptor_assays.parquet",
)

OPTIONAL_TABLES: tuple[str, ...] = ("provenance.parquet",)

REQUIRED_TABLES: tuple[str, ...] = (*DIMENSION_TABLES, *FACT_TABLES)

SPLIT_VALUES: frozenset[str] = frozenset({"train", "validation", "test"})

ALLELE_SET_COMPLETENESS_VALUES: frozenset[str] = frozenset(
    {"complete", "pooled_or_over_diploid", "partial_subset", "untyped", ""}
)

TYPING_RESOLUTION_VALUES: frozenset[str] = frozenset(
    {"single_allele", "multi_allele", "locus_only", "serotype_only", "class_only", ""}
)

MS_SCOPE_VALUES: frozenset[str] = frozenset(
    {"mhc_elution", "bulk_shotgun", "synthetic_library", ""}
)

EXPRESSION_MODALITY_VALUES: frozenset[str] = frozenset(
    {"rna_gene", "rna_transcript", "bulk_protein"}
)

CONTRAST_TYPE_VALUES: frozenset[str] = frozenset(
    {
        "apc_perturbation",
        "dia_vs_dda",
        "dm_editing",
        "cytokine_stimulation",
        "proteasome_isoform",
        "erap_allotype",
    }
)

FC_CENSOR_STATUS_VALUES: frozenset[str] = frozenset(
    {"exact", "left_censored", "right_censored", "both_missing"}
)

# ── 5 Reference / Dimension Table Schemas ────────────────────────────────────

MHC_SCHEMA: pa.Schema = pa.schema(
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

PROTEINS_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("protein_id", pa.int32(), nullable=False),
        pa.field("species", pa.string(), nullable=False),
        pa.field("sequence", pa.string(), nullable=False),
        pa.field("sequence_sha256", pa.string(), nullable=False),
        pa.field("sequence_length", pa.int32(), nullable=False),
        pa.field("canonical_accession", pa.string(), nullable=False),
        pa.field("gene_id", pa.string(), nullable=False),
        pa.field("gene_name", pa.string(), nullable=False),
        pa.field("gene_biotype", pa.string(), nullable=False),
        pa.field("transcript_id", pa.string(), nullable=False),
        pa.field("is_canonical_transcript", pa.bool_(), nullable=False),
        pa.field("source_releases", pa.list_(pa.string()), nullable=False),
        pa.field("is_default_background", pa.bool_(), nullable=False),
        pa.field("subcellular_localization", pa.string(), nullable=False),
        pa.field("primary_subcellular_localization", pa.string(), nullable=False),
    ]
)

PEPTIDE_MAPPINGS_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("peptide", pa.string(), nullable=False),
        pa.field("protein_id", pa.int32(), nullable=False),
        pa.field("start_pos", pa.int32(), nullable=False),
        pa.field("n_flank", pa.string(), nullable=False),
        pa.field("c_flank", pa.string(), nullable=False),
        pa.field("n_terminus", pa.bool_(), nullable=False),
        pa.field("c_terminus", pa.bool_(), nullable=False),
        pa.field("is_primary", pa.bool_(), nullable=False),
    ]
)

EXPRESSION_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("expression_profile_id", pa.string(), nullable=False),
        pa.field("modality", pa.string(), nullable=False),
        pa.field("source_id", pa.string(), nullable=False),
        pa.field("gene_id", pa.string(), nullable=False),
        pa.field("gene_name", pa.string(), nullable=False),
        pa.field("transcript_id", pa.string(), nullable=False),
        pa.field("protein_accession", pa.string(), nullable=False),
        pa.field("tpm", pa.float32(), nullable=True),
        pa.field("log2_tpm", pa.float32(), nullable=True),
        pa.field("protein_log2_intensity", pa.float32(), nullable=True),
        pa.field("protein_ppm", pa.float32(), nullable=True),
    ]
)

SAMPLES_SCHEMA: pa.Schema = pa.schema(
    [
        # Identity, study, embargo & splits
        pa.field("sample_id", pa.int32(), nullable=False),
        pa.field("sample_key", pa.string(), nullable=False),
        pa.field("study_id", pa.string(), nullable=False),
        pa.field("dataset_id", pa.string(), nullable=False),
        pa.field("pmid", pa.int64(), nullable=True),
        pa.field("reference_year", pa.int32(), nullable=True),
        pa.field("benchmark_partition", pa.string(), nullable=False),
        pa.field("split", pa.string(), nullable=False),
        pa.field("unseen_study_val", pa.bool_(), nullable=False),
        # Biology & expression profile FK
        pa.field("species_apc", pa.string(), nullable=False),
        pa.field("species_mhc", pa.string(), nullable=False),
        pa.field("species_antigen", pa.string(), nullable=False),
        pa.field("cell_line_name", pa.string(), nullable=False),
        pa.field("source_tissue", pa.string(), nullable=False),
        pa.field("disease", pa.string(), nullable=False),
        pa.field("expression_profile_id", pa.string(), nullable=False),
        # Host/APC MHC genotype & typing provenance (#1773)
        pa.field("mhc_ids", pa.list_(pa.int32()), nullable=False),
        pa.field("mhc_class", pa.string(), nullable=False),
        pa.field("mhc_resolution_status", pa.string(), nullable=False),
        pa.field("is_monoallelic", pa.bool_(), nullable=False),
        pa.field("has_predicted_restriction", pa.bool_(), nullable=False),
        pa.field("mhc_allele_set_completeness", pa.string(), nullable=False),
        pa.field("mhc_typing_resolution", pa.string(), nullable=False),
        pa.field("allele_pairing_status", pa.string(), nullable=False),
        pa.field("mhc_capture_locus", pa.string(), nullable=False),
        pa.field("capture_clone", pa.string(), nullable=False),
        pa.field("fdr_tier", pa.string(), nullable=False),
        pa.field("fdr_level", pa.string(), nullable=False),
        pa.field("specimen_context", pa.list_(pa.string()), nullable=False),
        # APC machinery & perturbation
        pa.field("processing_pathway", pa.string(), nullable=False),
        pa.field("active_machinery", pa.string(), nullable=False),
        pa.field("absent_machinery", pa.string(), nullable=False),
        pa.field("cytokines", pa.string(), nullable=False),
        pa.field("perturbation_target", pa.string(), nullable=False),
        pa.field("perturbation_mode", pa.string(), nullable=False),
        # 10-axis MS protocol + digestion/fractionation
        pa.field("ms_scope", pa.string(), nullable=False),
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
        pa.field("fractionation", pa.string(), nullable=False),
        pa.field("n_fractions", pa.int16(), nullable=True),
        # Physical assay context
        pa.field("assay_preparation", pa.string(), nullable=False),
        pa.field("assay_mechanism", pa.string(), nullable=False),
        pa.field("assay_detector", pa.string(), nullable=False),
        pa.field("delivery_mode", pa.string(), nullable=False),
        pa.field("temperature_c", pa.float32(), nullable=True),
        pa.field("ph", pa.float32(), nullable=True),
        pa.field("incubation_time_min", pa.float32(), nullable=True),
    ]
)

# ── Shared 8-column Core Prefix on All 5 Primary Observation Fact Tables ─────

_COMMON_OBS_FIELDS: tuple[pa.Field, ...] = (
    pa.field("obs_id", pa.int64(), nullable=False),
    pa.field("sample_id", pa.int32(), nullable=False),
    pa.field("peptide", pa.string(), nullable=False),
    pa.field("peptide_proforma", pa.string(), nullable=False),
    pa.field("wt_peptide", pa.string(), nullable=False),
    # Nullable override: null => inherit samples.mhc_ids[sample_id].
    pa.field("mhc_ids", pa.list_(pa.int32()), nullable=True),
    pa.field("source_record_id", pa.string(), nullable=False),
    pa.field("external_overlap_flags", pa.list_(pa.string()), nullable=False),
)

#: Identical schema shared by ``mhc_ms_peptides.parquet`` and ``bulk_ms_peptides.parquet``.
MS_PEPTIDES_SCHEMA: pa.Schema = pa.schema(
    [
        *_COMMON_OBS_FIELDS,
        pa.field("is_primary_precursor", pa.bool_(), nullable=False),
        pa.field("detected", pa.bool_(), nullable=False),
        pa.field("is_predicted_restriction", pa.bool_(), nullable=False),
        pa.field("is_potential_contaminant", pa.bool_(), nullable=False),
        pa.field("ms_id_evidence", pa.string(), nullable=False),
        pa.field("ms_confidence_tier", pa.string(), nullable=False),
        pa.field("n_psms", pa.int32(), nullable=True),
        pa.field("qvalue", pa.float32(), nullable=True),
        pa.field("pep", pa.float32(), nullable=True),
        pa.field("n_replicates_detected", pa.int16(), nullable=True),
        pa.field("n_replicates_total", pa.int16(), nullable=True),
        pa.field("intensity", pa.float64(), nullable=True),
        pa.field("intensity_unit", pa.string(), nullable=False),
        pa.field("is_below_lod", pa.bool_(), nullable=False),
        pa.field("lod_value", pa.float64(), nullable=True),
        pa.field("lod_basis", pa.string(), nullable=False),
        pa.field("precursor_charge", pa.int8(), nullable=True),
        pa.field("retention_time_min", pa.float32(), nullable=True),
        pa.field("irt", pa.float32(), nullable=True),
        pa.field("ion_mobility_inv_k0", pa.float32(), nullable=True),
        pa.field("ccs_a2", pa.float32(), nullable=True),
    ]
)

PMHC_ASSAYS_SCHEMA: pa.Schema = pa.schema(
    [
        *_COMMON_OBS_FIELDS,
        pa.field("endpoint", pa.string(), nullable=False),
        pa.field("value", pa.float64(), nullable=True),
        pa.field("qualifier", pa.string(), nullable=False),
        pa.field("unit", pa.string(), nullable=False),
        pa.field("is_below_lod", pa.bool_(), nullable=False),
        pa.field("lod_value", pa.float64(), nullable=True),
        pa.field("unit_review_status", pa.string(), nullable=False),
    ]
)

PROCESSING_ASSAYS_SCHEMA: pa.Schema = pa.schema(
    [
        *_COMMON_OBS_FIELDS,
        pa.field("processing_stage", pa.string(), nullable=False),
        pa.field("substrate_protein_id", pa.int32(), nullable=True),
        pa.field("precursor_peptide", pa.string(), nullable=False),
        pa.field("cleavage_site", pa.int16(), nullable=True),
        pa.field("endpoint", pa.string(), nullable=False),
        pa.field("value", pa.float64(), nullable=True),
        pa.field("qualifier", pa.string(), nullable=False),
        pa.field("unit", pa.string(), nullable=False),
        pa.field("is_below_lod", pa.bool_(), nullable=False),
        pa.field("lod_value", pa.float64(), nullable=True),
    ]
)

RECEPTOR_ASSAYS_SCHEMA: pa.Schema = pa.schema(
    [
        *_COMMON_OBS_FIELDS,
        pa.field("receptor_family", pa.string(), nullable=False),
        pa.field("coreceptor", pa.string(), nullable=False),
        pa.field("receptor_gene", pa.string(), nullable=False),
        pa.field("assay_family", pa.string(), nullable=False),
        pa.field("in_vivo_exposure", pa.string(), nullable=False),
        pa.field("apc_context", pa.string(), nullable=False),
        pa.field("antigen_origin", pa.string(), nullable=False),
        pa.field("effector_tcr_name", pa.string(), nullable=False),
        pa.field("tcr_alpha", pa.string(), nullable=False),
        pa.field("tcr_beta", pa.string(), nullable=False),
        pa.field("host_mhc_genotype", pa.string(), nullable=False),
        pa.field("endpoint", pa.string(), nullable=False),
        pa.field("value", pa.float64(), nullable=True),
        pa.field("qualifier", pa.string(), nullable=False),
        pa.field("unit", pa.string(), nullable=False),
        pa.field("n_subjects_tested", pa.int32(), nullable=True),
        pa.field("n_subjects_responded", pa.int32(), nullable=True),
    ]
)

CONTRASTS_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("contrast_id", pa.int64(), nullable=False),
        pa.field("contrast_type", pa.string(), nullable=False),
        pa.field("sample_id_a", pa.int32(), nullable=False),
        pa.field("sample_id_b", pa.int32(), nullable=False),
        pa.field("obs_id_a", pa.int64(), nullable=True),
        pa.field("obs_id_b", pa.int64(), nullable=True),
        pa.field("peptide", pa.string(), nullable=False),
        pa.field("peptide_proforma", pa.string(), nullable=False),
        pa.field("mhc_ids", pa.list_(pa.int32()), nullable=False),
        pa.field("perturbation_target", pa.string(), nullable=False),
        pa.field("condition_a", pa.string(), nullable=False),
        pa.field("condition_b", pa.string(), nullable=False),
        pa.field("value_a", pa.float64(), nullable=True),
        pa.field("value_b", pa.float64(), nullable=True),
        pa.field("delta_value", pa.float32(), nullable=True),
        pa.field("delta_unit", pa.string(), nullable=False),
        pa.field("fc_censor_status", pa.string(), nullable=False),
        pa.field("target_log2_fc", pa.float32(), nullable=True),
        pa.field("p_value", pa.float32(), nullable=True),
        pa.field("q_value", pa.float32(), nullable=True),
    ]
)

PROVENANCE_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("source_record_id", pa.string(), nullable=False),
        pa.field("obs_id", pa.int64(), nullable=True),
        pa.field("source_dataset", pa.string(), nullable=False),
        pa.field("source_row", pa.int64(), nullable=True),
        pa.field("assay_iri", pa.string(), nullable=False),
        pa.field("relationship", pa.string(), nullable=False),
    ]
)

TABLE_SCHEMAS: dict[str, pa.Schema] = {
    "mhc.parquet": MHC_SCHEMA,
    "proteins.parquet": PROTEINS_SCHEMA,
    "peptide_mappings.parquet": PEPTIDE_MAPPINGS_SCHEMA,
    "expression.parquet": EXPRESSION_SCHEMA,
    "samples.parquet": SAMPLES_SCHEMA,
    "mhc_ms_peptides.parquet": MS_PEPTIDES_SCHEMA,
    "bulk_ms_peptides.parquet": MS_PEPTIDES_SCHEMA,
    "pmhc_assays.parquet": PMHC_ASSAYS_SCHEMA,
    "processing_assays.parquet": PROCESSING_ASSAYS_SCHEMA,
    "receptor_assays.parquet": RECEPTOR_ASSAYS_SCHEMA,
    "contrasts.parquet": CONTRASTS_SCHEMA,
    "provenance.parquet": PROVENANCE_SCHEMA,
}


def empty_table(table_name: str) -> pa.Table:
    """Return an empty PyArrow table matching the canonical schema for ``table_name``."""
    schema = TABLE_SCHEMAS[table_name]
    return pa.Table.from_arrays(
        [pa.array([], type=field.type) for field in schema],
        schema=schema,
    )


def align_table_to_schema(table: pa.Table, table_name: str) -> pa.Table:
    """Cast/reorder columns of ``table`` to match ``TABLE_SCHEMAS[table_name]`` strictly."""
    schema = TABLE_SCHEMAS[table_name]
    missing = [f.name for f in schema if f.name not in table.column_names]
    if missing:
        raise ValueError(f"{table_name}: missing required column(s): {missing}")
    extra = [c for c in table.column_names if c not in schema.names]
    if extra:
        raise ValueError(f"{table_name}: unexpected extra column(s): {extra}")
    arrays: list[pa.ChunkedArray] = []
    for field in schema:
        col = table.column(field.name)
        if col.type != field.type:
            col = pc.cast(col, field.type)
        if not field.nullable and col.null_count > 0:
            raise ValueError(
                f"{table_name}.{field.name}: non-nullable field has {col.null_count} null(s)"
            )
        arrays.append(col)
    return pa.Table.from_arrays(arrays, schema=schema)


def validate_table_schema(table: pa.Table, table_name: str) -> None:
    """Assert that ``table`` matches the exact column names, types, and nullability."""
    expected = TABLE_SCHEMAS[table_name]
    if table.column_names != expected.names:
        raise ValueError(
            f"{table_name}: column mismatch; expected {expected.names}, got {table.column_names}"
        )
    for field in expected:
        actual = table.schema.field(field.name)
        if actual.type != field.type:
            raise ValueError(
                f"{table_name}.{field.name}: expected type {field.type}, got {actual.type}"
            )
        if not field.nullable and table.column(field.name).null_count > 0:
            raise ValueError(f"{table_name}.{field.name}: non-nullable column contains nulls")


def file_sha256(path: Path) -> str:
    """Streaming SHA-256 hex digest."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _check_fk_int_column(
    col: pa.ChunkedArray,
    valid_ids: np.ndarray,
    *,
    label: str,
    allow_null: bool = False,
) -> None:
    if len(col) == 0:
        return
    if not allow_null and col.null_count > 0:
        raise ValueError(f"{label}: contains {col.null_count} null foreign key(s)")
    non_null = pc.drop_null(col)
    if len(non_null) == 0:
        return
    arr = non_null.to_numpy(zero_copy_only=False)
    if len(valid_ids) == 0:
        raise ValueError(f"{label}: references {len(arr)} ID(s) against empty parent table")
    idx = np.searchsorted(valid_ids, arr)
    in_bounds = idx < len(valid_ids)
    matched = np.zeros(len(arr), dtype=bool)
    matched[in_bounds] = valid_ids[idx[in_bounds]] == arr[in_bounds]
    n_bad = int((~matched).sum())
    if n_bad:
        bad_sample = arr[~matched][:5].tolist()
        raise ValueError(f"{label}: {n_bad} dangling foreign key(s), sample={bad_sample}")


def _check_fk_list_int_column(
    col: pa.ChunkedArray,
    valid_ids: np.ndarray,
    *,
    label: str,
) -> None:
    if len(col) == 0:
        return
    flat = pc.list_flatten(col)
    if len(flat) == 0:
        return
    _check_fk_int_column(flat, valid_ids, label=label, allow_null=False)


def _check_expression_profiles(root: Path, samples: pa.Table) -> None:
    """An empty profile ID means unlinked. Every other ID needs a parent."""
    missing = set(samples["expression_profile_id"].to_pylist()) - {""}
    if not missing:
        return
    for batch in pq.ParquetFile(root / "expression.parquet").iter_batches(
        columns=["expression_profile_id"]
    ):
        missing.difference_update(pc.unique(batch.column(0)).to_pylist())
        if not missing:
            return
    raise ValueError(f"samples.expression_profile_id: dangling foreign keys {sorted(missing)[:5]}")


def _check_observation_links(
    root: Path,
    contrasts: pa.Table,
    ids: list[np.ndarray],
    owners: list[np.ndarray],
) -> None:
    """Check global ID uniqueness and the identity of each contrast endpoint."""
    all_ids = np.concatenate(ids) if ids else np.empty(0, dtype=np.int64)
    samples = np.concatenate(owners) if owners else np.empty(0, dtype=np.int32)
    order = np.argsort(all_ids)
    sorted_ids = all_ids[order]
    if np.any(sorted_ids[1:] == sorted_ids[:-1]):
        raise ValueError("Duplicate obs_id values across observation fact tables")

    for side in ("a", "b"):
        name = f"obs_id_{side}"
        linked = contrasts.filter(pc.is_valid(contrasts[name]))
        if not linked.num_rows:
            continue
        observations = linked[name]
        _check_fk_int_column(observations, sorted_ids, label=f"contrasts.{name}")
        indices = np.searchsorted(sorted_ids, observations.to_numpy(zero_copy_only=False))
        expected = linked[f"sample_id_{side}"].to_numpy(zero_copy_only=False)
        if np.any(samples[order[indices]] != expected):
            raise ValueError(f"contrasts.{name} belongs to a different sample")

    provenance = root / "provenance.parquet"
    if provenance.is_file():
        for batch in pq.ParquetFile(provenance).iter_batches(columns=["obs_id"]):
            _check_fk_int_column(
                pa.chunked_array([batch.column(0)]),
                sorted_ids,
                label="provenance.obs_id",
                allow_null=True,
            )


def verify_release_dir(
    release_dir: Path | str,
    *,
    check_hashes: bool = True,
    check_foreign_keys: bool = True,
) -> dict[str, Any]:
    """Verify a Hitlist v2 release directory's manifest, schemas, hashes, and FKs (#1740)."""
    root = Path(release_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest.json in {root}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != FORMAT_NAME:
        raise ValueError(f"Unexpected format {manifest.get('format')!r}; expected {FORMAT_NAME!r}")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Unexpected schema_version {manifest.get('schema_version')!r}; "
            f"expected {SCHEMA_VERSION}"
        )

    files_meta = manifest.get("files") or {}
    row_counts: dict[str, int] = {}

    if not isinstance(files_meta, dict):
        raise ValueError("Invalid release file inventory")
    for table_name in files_meta:
        if table_name not in TABLE_SCHEMAS:
            raise ValueError(f"Unknown table declared in manifest: {table_name}")
        if not (root / table_name).is_file():
            raise FileNotFoundError(f"Missing manifest-listed table: {table_name}")

    for table_name in REQUIRED_TABLES:
        path = root / table_name
        if not path.is_file():
            raise FileNotFoundError(f"Missing required v2 table: {path}")
        if table_name not in files_meta:
            raise ValueError(f"manifest.json missing entry for {table_name}")

    present_tables = [
        name for name in (*REQUIRED_TABLES, *OPTIONAL_TABLES) if (root / name).is_file()
    ]
    for table_name in present_tables:
        path = root / table_name
        meta = files_meta.get(table_name)
        if not isinstance(meta, dict):
            raise ValueError(f"manifest.json missing file metadata for {table_name}")
        size_bytes = path.stat().st_size
        if meta.get("size_bytes") != size_bytes:
            raise ValueError(
                f"{table_name}: size mismatch (manifest={meta.get('size_bytes')}, actual={size_bytes})"
            )
        if check_hashes:
            digest = file_sha256(path)
            if meta.get("sha256") != digest:
                raise ValueError(f"{table_name}: SHA-256 mismatch")
        pf = pq.ParquetFile(path)
        actual_schema = pf.schema_arrow
        expected_schema = TABLE_SCHEMAS[table_name]
        if actual_schema.names != expected_schema.names:
            raise ValueError(
                f"{table_name}: schema column mismatch "
                f"(expected={expected_schema.names}, actual={actual_schema.names})"
            )
        for field in expected_schema:
            if actual_schema.field(field.name).type != field.type:
                raise ValueError(
                    f"{table_name}.{field.name}: type mismatch "
                    f"(expected={field.type}, actual={actual_schema.field(field.name).type})"
                )
        row_counts[table_name] = pf.metadata.num_rows
        if meta.get("n_rows") is not None and meta["n_rows"] != pf.metadata.num_rows:
            raise ValueError(
                f"{table_name}: row count mismatch "
                f"(manifest={meta['n_rows']}, parquet={pf.metadata.num_rows})"
            )

    if check_foreign_keys:
        mhc_ids = np.sort(
            pq.read_table(root / "mhc.parquet", columns=["mhc_id"])
            .column("mhc_id")
            .to_numpy(zero_copy_only=False)
        )
        if len(mhc_ids) > 1 and bool(np.any(mhc_ids[1:] == mhc_ids[:-1])):
            raise ValueError("mhc.parquet: duplicate mhc_id primary keys")

        protein_ids = np.sort(
            pq.read_table(root / "proteins.parquet", columns=["protein_id"])
            .column("protein_id")
            .to_numpy(zero_copy_only=False)
        )
        if len(protein_ids) > 1 and bool(np.any(protein_ids[1:] == protein_ids[:-1])):
            raise ValueError("proteins.parquet: duplicate protein_id primary keys")

        samples_tbl = pq.read_table(
            root / "samples.parquet",
            columns=[
                "sample_id",
                "mhc_ids",
                "split",
                "expression_profile_id",
                "mhc_allele_set_completeness",
                "mhc_typing_resolution",
            ],
        )
        _check_expression_profiles(root, samples_tbl)
        sample_ids = np.sort(samples_tbl.column("sample_id").to_numpy(zero_copy_only=False))
        if len(sample_ids) > 1 and bool(np.any(sample_ids[1:] == sample_ids[:-1])):
            raise ValueError("samples.parquet: duplicate sample_id primary keys")
        _check_fk_list_int_column(samples_tbl.column("mhc_ids"), mhc_ids, label="samples.mhc_ids")
        bad_splits = set(samples_tbl.column("split").to_pylist()) - SPLIT_VALUES
        if bad_splits:
            raise ValueError(f"samples.split contains invalid value(s): {sorted(bad_splits)}")
        bad_comp = (
            set(pc.unique(samples_tbl.column("mhc_allele_set_completeness")).to_pylist())
            - ALLELE_SET_COMPLETENESS_VALUES
        )
        if bad_comp:
            raise ValueError(
                f"samples.mhc_allele_set_completeness contains invalid value(s): {sorted(bad_comp)}"
            )
        bad_res = (
            set(pc.unique(samples_tbl.column("mhc_typing_resolution")).to_pylist())
            - TYPING_RESOLUTION_VALUES
        )
        if bad_res:
            raise ValueError(
                f"samples.mhc_typing_resolution contains invalid value(s): {sorted(bad_res)}"
            )

        pm_tbl = pq.read_table(root / "peptide_mappings.parquet", columns=["protein_id"])
        _check_fk_int_column(
            pm_tbl.column("protein_id"), protein_ids, label="peptide_mappings.protein_id"
        )

        # Verify all 5 observation fact tables: sample_id FK, mhc_ids FK, global obs_id uniqueness.
        obs_id_chunks: list[np.ndarray] = []
        owner_chunks: list[np.ndarray] = []
        for fact_name in OBSERVATION_FACT_TABLES:
            cols = ["obs_id", "sample_id", "mhc_ids"]
            if fact_name == "processing_assays.parquet":
                cols.append("substrate_protein_id")
            if fact_name == "bulk_ms_peptides.parquet":
                cols.append("is_predicted_restriction")
            tbl = pq.read_table(root / fact_name, columns=cols)
            _check_fk_int_column(
                tbl.column("sample_id"), sample_ids, label=f"{fact_name}.sample_id"
            )
            _check_fk_list_int_column(tbl.column("mhc_ids"), mhc_ids, label=f"{fact_name}.mhc_ids")
            if fact_name == "bulk_ms_peptides.parquet" and tbl.num_rows > 0:
                non_empty = pc.greater(pc.list_value_length(tbl.column("mhc_ids")), 0)
                if bool(pc.any(non_empty).as_py()):
                    raise ValueError(
                        "bulk_ms_peptides.parquet: non-empty mhc_ids found on bulk/non-MHC MS rows"
                    )
                if bool(pc.any(tbl.column("is_predicted_restriction")).as_py()):
                    raise ValueError(
                        "bulk_ms_peptides.parquet: is_predicted_restriction must be False on bulk MS rows"
                    )
            if fact_name == "processing_assays.parquet":
                _check_fk_int_column(
                    tbl.column("substrate_protein_id"),
                    protein_ids,
                    label="processing_assays.substrate_protein_id",
                    allow_null=True,
                )
            if tbl.num_rows > 0:
                obs_id_chunks.append(tbl.column("obs_id").to_numpy(zero_copy_only=False))

                owner_chunks.append(tbl.column("sample_id").to_numpy(zero_copy_only=False))

        contrasts_tbl = pq.read_table(
            root / "contrasts.parquet",
            columns=[
                "contrast_id",
                "contrast_type",
                "fc_censor_status",
                "sample_id_a",
                "sample_id_b",
                "mhc_ids",
                "obs_id_a",
                "obs_id_b",
            ],
        )
        _check_observation_links(root, contrasts_tbl, obs_id_chunks, owner_chunks)
        cids = np.sort(contrasts_tbl.column("contrast_id").to_numpy(zero_copy_only=False))
        if len(cids) > 1 and bool(np.any(cids[1:] == cids[:-1])):
            raise ValueError("contrasts.parquet: duplicate contrast_id primary keys")
        bad_ctypes = set(contrasts_tbl.column("contrast_type").to_pylist()) - CONTRAST_TYPE_VALUES
        if bad_ctypes:
            raise ValueError(f"contrasts.contrast_type invalid value(s): {sorted(bad_ctypes)}")
        bad_censor = (
            set(pc.unique(contrasts_tbl.column("fc_censor_status")).to_pylist())
            - FC_CENSOR_STATUS_VALUES
        )
        if bad_censor:
            raise ValueError(f"contrasts.fc_censor_status invalid value(s): {sorted(bad_censor)}")
        _check_fk_int_column(
            contrasts_tbl.column("sample_id_a"), sample_ids, label="contrasts.sample_id_a"
        )
        _check_fk_int_column(
            contrasts_tbl.column("sample_id_b"), sample_ids, label="contrasts.sample_id_b"
        )
        _check_fk_list_int_column(
            contrasts_tbl.column("mhc_ids"), mhc_ids, label="contrasts.mhc_ids"
        )

    return {
        "format": FORMAT_NAME,
        "schema_version": SCHEMA_VERSION,
        "release_dir": str(root),
        "row_counts": row_counts,
        "verified_hashes": check_hashes,
        "verified_foreign_keys": check_foreign_keys,
    }
