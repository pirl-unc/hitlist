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

"""Thin, zero-DSL ML dataset loaders reading directly from verified Parquet bundles (#993).

Eliminates repeated 150-300 line consumer-side filter/cleanup pipelines across
``mhcflurry`` (#494), ``presto``, and ``tsarina``:

- :func:`load_binding_dataset` — narrow typed binding table with canonical
  ``nM`` endpoint standardization (reusing
  :func:`hitlist.model_training.qualify_binding_measurements`).
- :func:`load_ms_dataset` — clean MS ligands with optional
  host-proteome-matched primary flanks and retained provenance/sample keys.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .assays import can_filter_assay_iris, positive_ms_dataset_expression
from .binding_restrictions import grouped_restriction_iris, incoming_restriction_iris
from .bundle_tables import (
    _bool_series,
    _str_series,
    attach_sample_context,
    compute_sample_ids,
    parse_allele_set,
)
from .dataset import bundle_path, dataset_path, dataset_snapshot
from .downloads import data_dir
from .host_flanks import attach_host_flanks
from .ligand_types import single_chain_exclusion_mask
from .measurements import deduplicate_measurements
from .model_training import MOLAR_AFFINITY_ENDPOINTS, qualify_binding_measurements

_CANONICAL_PEPTIDE_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")

_BINDING_DATASET_COLUMNS: tuple[str, ...] = (
    "peptide",
    "allele",
    "mhc_species",
    "mhc_class",
    "measurement_kind",
    "value_nm",
    "inequality",
    "measurement_relation",
    "operator_review_status",
    "qualitative",
    "pmid",
    "provenance_id",
    "source",
    "assay_iri",
)

_MS_DATASET_BASE_COLUMNS: tuple[str, ...] = (
    "peptide",
    "mhc_allele_set",
    "mhc_species",
    "mhc_class",
    "is_monoallelic",
    "sample_id",
    "pmid",
    "provenance_id",
    "source",
    "assay_iri",
)

_MS_DATASET_FLANK_COLUMNS: tuple[str, ...] = (
    "primary_proteome_id",
    "primary_protein_id",
    "primary_gene_name",
    "n_flank",
    "c_flank",
    "flank_mapped",
    "has_flank",
    "cohort_flank_coverage",
)


def _resolve_modality_path(name: str, *, bundle: str | Path | None, root=None) -> Path:
    if bundle is not None:
        return bundle_path(name, bundle=bundle)
    return dataset_path(f"{name}.parquet", root=data_dir() if root is None else root)


@dataset_snapshot()
def load_binding_dataset(
    bundle: str | Path | None = None,
    *,
    mhc_class: str | None = "I",
    species: str | None = None,
    clean: bool = True,
    deduplicate: bool = False,
    include_qualitative: bool = True,
    root=None,
) -> pd.DataFrame:
    """Load a narrow, task-ready binding dataset directly from a verified Parquet bundle (#993).

    Returns columns:
    ``(peptide, allele, mhc_species, mhc_class, measurement_kind, value_nm,
    inequality, measurement_relation, operator_review_status, qualitative, pmid,
    provenance_id, source, assay_iri)``. Cleaning preserves distinct observations.
    Clean datasets hold out short class II binding evidence for review.
    Set ``deduplicate=True`` to collapse verified copies before projection.
    """
    from .curation import normalize_species

    path = _resolve_modality_path("binding", bundle=bundle, root=root)
    filters = []
    if species is not None:
        filters.append(("mhc_species", "==", normalize_species(species)))

    # A reviewed class II target can be stored under class I. Read those
    # candidates too, then filter the resolved class after qualification.
    predicates = [filters] if filters else None
    if mhc_class is not None:
        predicates = [[*filters, ("mhc_class", "==", mhc_class)]]
        incoming = incoming_restriction_iris(mhc_class)
        if incoming and can_filter_assay_iris(pq.read_schema(path)):
            predicates.append([*filters, ("assay_iri", "in", incoming)])
    df = pd.read_parquet(path, filters=predicates)
    if df.empty:
        return pd.DataFrame(columns=list(_BINDING_DATASET_COLUMNS))

    if clean:
        # Keep panel peers until qualification, even if a modified peptide
        # cannot itself enter the clean output. Deduplication preserves indexes.
        df.index = pd.RangeIndex(len(df))
        pep = _str_series(df, "peptide")
        mask = pep.str.match(_CANONICAL_PEPTIDE_RE, na=False)
        mask &= ~single_chain_exclusion_mask(df)
        for flag in ("has_ptm", "is_potential_contaminant"):
            if flag in df.columns:
                mask &= ~_bool_series(df, flag)
        peers = df.assay_iri.isin(grouped_restriction_iris()) if "assay_iri" in df else False
        df = df[mask | peers].copy()
        if df.empty:
            return pd.DataFrame(columns=list(_BINDING_DATASET_COLUMNS))

    if deduplicate:
        df = deduplicate_measurements(df)
    qualified = qualify_binding_measurements(df)
    if mhc_class is not None:
        qualified = qualified[qualified["mhc_class"].eq(mhc_class)]
    if clean:
        # A paper-specific review may resolve a deposited serotype.
        keep = mask.loc[qualified.index] & qualified["restriction_review_status"].ne(
            "comparison_mismatch"
        )
        keep &= qualified["unit_qc_flag"].ne("unit_prefix_unverified")
        if "allele_resolution" in qualified:
            keep &= _str_series(qualified, "allele_resolution").eq("four_digit")
        qualified = qualified[keep]
    family = qualified["binding_endpoint_family"].astype("string").fillna("")
    std_unit = qualified["standardized_unit"].astype("string").fillna("")
    std_val = pd.to_numeric(qualified["standardized_value"], errors="coerce")
    unit_ok = (
        qualified["unit_conversion_status"]
        .astype("string")
        .isin({"canonical_unit", "linear_converted"})
    )
    is_molar_nm = (
        family.isin(MOLAR_AFFINITY_ENDPOINTS) & std_unit.eq("nM") & unit_ok & std_val.notna()
    )
    qual_text = _str_series(qualified, "qualitative_measurement")

    if clean:
        keep = is_molar_nm | (qual_text.ne("") if include_qualitative else False)
        keep &= ~qualified["is_short_class_ii_binding"]
        qualified = qualified[keep].copy()
        if qualified.empty:
            return pd.DataFrame(columns=list(_BINDING_DATASET_COLUMNS))
        family = family[keep]
        std_val = std_val[keep]
        is_molar_nm = is_molar_nm[keep]
        qual_text = qual_text[keep]

    allele_col = _str_series(qualified, "mhc_restriction")
    if "mhc_allele_set" in qualified.columns:
        aset = _str_series(qualified, "mhc_allele_set")
        allele_col = allele_col.where(allele_col.ne(""), aset)

    out = pd.DataFrame(
        {
            "peptide": _str_series(qualified, "peptide"),
            "allele": allele_col,
            "mhc_species": _str_series(qualified, "mhc_species"),
            "mhc_class": _str_series(qualified, "mhc_class"),
            "measurement_kind": family,
            "value_nm": pd.Series(
                np.where(
                    is_molar_nm.to_numpy(dtype=bool), std_val.to_numpy(dtype=np.float64), np.nan
                ),
                index=qualified.index,
                dtype="float64",
            ),
            "inequality": qualified["normalized_inequality"].astype("string").fillna(""),
            "measurement_relation": qualified["measurement_relation"],
            "operator_review_status": qualified["operator_review_status"],
            "qualitative": qual_text,
            "pmid": (
                pd.to_numeric(qualified["pmid"], errors="coerce").astype("Int64")
                if "pmid" in qualified.columns
                else pd.Series(pd.NA, index=qualified.index, dtype="Int64")
            ),
            "provenance_id": _str_series(qualified, "provenance_id"),
            "source": _str_series(qualified, "source"),
            "assay_iri": _str_series(qualified, "assay_iri"),
        },
        columns=list(_BINDING_DATASET_COLUMNS),
    )

    return out.reset_index(drop=True)


def _compute_sample_ids(df: pd.DataFrame) -> pd.Series:
    if "sample_id" in df.columns and _str_series(df, "sample_id").ne("").all():
        return _str_series(df, "sample_id").astype("string")
    return compute_sample_ids(df, include_curated_conditions=True)


@dataset_snapshot()
def load_ms_dataset(
    bundle: str | Path | None = None,
    *,
    mhc_class: str | None = "I",
    species: str | None = None,
    monoallelic_only: bool = False,
    with_flanks: bool = False,
    with_sample_context: bool = False,
    clean: bool = True,
    deduplicate: bool = False,
    min_flank_coverage: float | None = None,
    host_proteome: str | None = None,
    root=None,
) -> pd.DataFrame:
    """Load task-ready MS ligands directly from a verified Parquet bundle (#993).

    Set ``deduplicate=True`` to collapse verified copies before projection.
    When ``with_flanks=True``, attaches deterministic host-proteome-matched
    ``(n_flank, c_flank)`` via :func:`hitlist.host_flanks.attach_host_flanks`
    and computes per-cohort ``cohort_flank_coverage``.
    When ``with_sample_context=True``, joins sample condition, perturbation,
    organ, species-context, and expression/bulk-proteomics columns from
    ``samples.parquet`` via :func:`hitlist.bundle_tables.attach_sample_context`.
    """
    from .curation import ms_excluded_pmids, normalize_species

    cols_out = list(_MS_DATASET_BASE_COLUMNS) + (
        list(_MS_DATASET_FLANK_COLUMNS) if with_flanks else []
    )
    path = _resolve_modality_path("observations", bundle=bundle, root=root)
    from .ms_targets import apply_ms_targets, incoming_targets

    parquet_schema = pq.read_schema(path)
    common = [("mhc_species", "==", normalize_species(species))] if species is not None else []
    filters = [common] if common else None
    if mhc_class is not None:
        filters = [[*common, ("mhc_class", "==", mhc_class)]]
        incoming = incoming_targets(mhc_class)
        if incoming and can_filter_assay_iris(parquet_schema):
            filters.append([*common, ("assay_iri", "in", incoming)])
    predicate = positive_ms_dataset_expression(parquet_schema, excluded_pmids=ms_excluded_pmids())
    if filters is not None:
        predicate = pq.filters_to_expression(filters) & predicate
    df = pd.read_parquet(path, filters=predicate)
    apply_ms_targets(df)
    if mhc_class is not None:
        df = df[df.mhc_class.eq(mhc_class)].copy()
    if df.empty:
        empty = pd.DataFrame(columns=cols_out)
        if with_sample_context:
            return attach_sample_context(
                empty,
                bundle=bundle,
                root=root,
                compute_if_missing=True,
            )
        return empty

    if clean:
        pep = _str_series(df, "peptide")
        mask = pep.str.match(_CANONICAL_PEPTIDE_RE, na=False)
        mask &= ~single_chain_exclusion_mask(df)
        for flag in ("has_ptm", "is_potential_contaminant"):
            if flag in df.columns:
                mask &= ~_bool_series(df, flag)
        aset = _str_series(df, "mhc_allele_set")
        mask &= aset.ne("")
        df = df[mask].copy()
        if df.empty:
            empty = pd.DataFrame(columns=cols_out)
            if with_sample_context:
                return attach_sample_context(
                    empty,
                    bundle=bundle,
                    root=root,
                    compute_if_missing=True,
                )
            return empty

    if monoallelic_only:
        aset = _str_series(df, "mhc_allele_set")
        unique_pools = aset.unique()
        from .curation import classify_allele_resolution

        mono_pool_map = {}
        for pool in unique_pools:
            toks = parse_allele_set(pool)
            mono_pool_map[pool] = (
                len(toks) == 1 and classify_allele_resolution(toks[0]) == "four_digit"
            )
        mono_mask = aset.map(mono_pool_map).fillna(False).astype(bool)
        df = df[mono_mask].copy()
        if df.empty:
            empty = pd.DataFrame(columns=cols_out)
            if with_sample_context:
                return attach_sample_context(
                    empty,
                    bundle=bundle,
                    root=root,
                    compute_if_missing=True,
                )
            return empty

    if deduplicate:
        df = deduplicate_measurements(df)
    df["sample_id"] = _compute_sample_ids(df)

    if with_flanks:
        df = attach_host_flanks(
            df,
            bundle=bundle,
            root=root,
            host_proteome=host_proteome,
            compute_if_missing=True,
        )

        def _group_flank_cov(group: pd.DataFrame) -> float:
            n_total = group["peptide"].nunique()
            if n_total <= 0:
                return 0.0
            return float(group.loc[group["has_flank"], "peptide"].nunique() / n_total)

        cov = (
            df.groupby("sample_id", sort=False)
            .apply(_group_flank_cov, include_groups=False)
            .rename("cohort_flank_coverage")
        )
        df["cohort_flank_coverage"] = df["sample_id"].map(cov).astype("float64")
        if min_flank_coverage is not None:
            df = df[df["cohort_flank_coverage"] >= float(min_flank_coverage)].copy()
            if df.empty:
                empty = pd.DataFrame(columns=cols_out)
                if with_sample_context:
                    return attach_sample_context(
                        empty,
                        bundle=bundle,
                        root=root,
                        compute_if_missing=True,
                    )
                return empty

    out = pd.DataFrame(
        {
            "peptide": _str_series(df, "peptide"),
            "mhc_allele_set": _str_series(df, "mhc_allele_set"),
            "mhc_species": _str_series(df, "mhc_species"),
            "mhc_class": _str_series(df, "mhc_class"),
            "is_monoallelic": _bool_series(df, "is_monoallelic"),
            "sample_id": df["sample_id"].astype("string"),
            "pmid": (
                pd.to_numeric(df["pmid"], errors="coerce").astype("Int64")
                if "pmid" in df.columns
                else pd.Series(pd.NA, index=df.index, dtype="Int64")
            ),
            "provenance_id": _str_series(df, "provenance_id"),
            "source": _str_series(df, "source"),
            "assay_iri": _str_series(df, "assay_iri"),
        }
    )
    if with_flanks:
        for col in _MS_DATASET_FLANK_COLUMNS:
            out[col] = df[col]
    out = out[cols_out].reset_index(drop=True)
    if with_sample_context:
        out = attach_sample_context(
            out,
            bundle=bundle,
            root=root,
            compute_if_missing=True,
        )
    return out
