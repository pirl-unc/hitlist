"""Audit released MHCflurry source rows against pinned evidence, without fitting models.

All row ordinals are one-based data records excluding headers. Keep the legacy
label and the observed measurement in separate columns. Multiple candidate
assays are evidence of ambiguity and must not multiply the release row count.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .curation_yaml import load_curation_yaml
from .iedb_lineage import add_provider_ids, compare_values, review_lineage
from .kim2014 import kim2014_source_contract
from .measurements import iedb_record_ids
from .systemhc_atlas import _read_systemhc_csv, load_systemhc_atlas_contract

_MANIFEST = Path(__file__).with_name("data") / "mhcflurry_training_sources.yaml"
_MODELS = "models_class1_presentation/models"
_IEDB_FIELDS = {
    0: "assay_iri",
    1: "reference_iri",
    3: "pmid",
    4: "submission_id",
    5: "authors",
    11: "peptide",
    43: "host",
    50: "process_type",
    51: "disease",
    69: "adjuvants",
    70: "route",
    71: "dose_schedule",
    72: "in_vitro_process_type",
    89: "assay_location_in_reference",
    90: "assay_method",
    91: "response_measured",
    92: "measurement_units",
    94: "qualitative_measurement",
    95: "measurement_inequality",
    96: "quantitative_measurement",
    101: "assay_comments",
    102: "source_tissue",
    104: "cell_name",
    106: "culture_condition",
    107: "original_allele",
    109: "restriction_evidence",
    110: "mhc_class",
}
# These are historical encoding keys, never experimental values or detection limits.
_LEGACY_CODES = {
    "Positive": 100,
    "Positive-High": 100,
    "Positive-Intermediate": 1000,
    "Positive-Low": 5000,
    "Negative": 5000,
}
_JOIN = [
    "original_allele",
    "peptide",
    "legacy_source",
    "legacy_kind",
    "legacy_type",
    "_code",
    "legacy_sign",
]


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _verify(path: Path, expected: str) -> None:
    if _digest(path) != expected:
        raise ValueError(f"Source checksum mismatch for {path.name}")


def _released_affinity(root: Path) -> pd.DataFrame:
    path = root / _MODELS / "affinity_predictor_train_data.csv.bz2"
    rows = pd.read_csv(path, dtype="string", keep_default_na=False)
    rows.insert(0, "release_row", rows.index + 1)
    rows = rows.rename(
        columns={"measurement_" + k: "legacy_" + k for k in ("source", "kind", "type", "value")}
    )
    rows = rows.rename(columns={"measurement_inequality": "legacy_sign"})
    rows["origin"] = "iedb"
    rows.loc[rows.legacy_source.str.startswith("MS:pmid:"), "origin"] = "additional_ms"
    for label in ("kim2014", "systemhc-atlas"):
        rows.loc[rows.legacy_source.eq(label), "origin"] = label
    rows["label_basis"] = "qualitative_encoding"
    rows.loc[rows.legacy_kind.eq("mass_spec"), "label_basis"] = "ms_encoding"
    rows.loc[rows.legacy_type.eq("quantitative") | rows.origin.eq("kim2014"), "label_basis"] = (
        "numeric_source"
    )
    return rows


def _historical_keys(raw: pd.DataFrame) -> pd.DataFrame:
    """Reproduce the old curation solely to locate the source of each label."""
    last = raw.authors.str.rsplit(";", n=1).str[-1].str.rsplit(",", n=1).str[-1]
    raw["legacy_source"] = (
        last.str.rsplit(" ", n=1).str[-1].str.strip().str.replace("*", "", regex=False)
        + " - "
        + raw.assay_method
    )
    numeric = raw.measurement_units.eq("nM")
    ms = ~numeric & raw.assay_method.str.contains("mass spec", regex=False)
    raw["legacy_type"] = numeric.map({True: "quantitative", False: "qualitative"})
    raw["legacy_kind"] = ms.map({True: "mass_spec", False: "affinity"})
    raw["legacy_sign"] = raw.measurement_inequality.replace({"": "=", "<=": "<", ">=": ">"})
    raw.loc[~numeric, "legacy_sign"] = (
        raw.loc[~numeric, "qualitative_measurement"].eq("Negative").map({True: ">", False: "<"})
    )
    codes = raw.qualitative_measurement.map(_LEGACY_CODES)
    # The 2.3.0 pan fit used the same artificial magnitude for both MS classes.
    codes = codes.mask(ms & codes.notna(), 100)
    raw["_code"] = pd.to_numeric(raw.quantitative_measurement, errors="coerce").where(
        numeric, codes
    )
    return raw


def _historical_iedb(path: Path, labels: pd.DataFrame) -> pd.DataFrame:
    wanted = labels.loc[
        labels.origin.eq("iedb"), ["release_row", *_JOIN[:-2], "legacy_value", "legacy_sign"]
    ].copy()
    wanted["_code"] = pd.to_numeric(wanted.legacy_value)
    alleles = wanted.original_allele.unique()
    found = []
    chunks = pd.read_csv(
        path,
        skiprows=2,
        header=None,
        usecols=list(_IEDB_FIELDS),
        dtype="string",
        keep_default_na=False,
        chunksize=100_000,
    )
    for chunk in chunks:
        chunk = chunk.rename(columns=_IEDB_FIELDS)
        subset = chunk[
            chunk.mhc_class.eq("I")
            & chunk.original_allele.isin(alleles)
            & chunk.measurement_units.isin(["nM", ""])
        ].copy()
        if subset.empty:
            continue
        subset["source_row"] = subset.index + 1
        subset["peptide"] = subset.peptide.str.strip()
        matches = _historical_keys(subset).merge(wanted, on=_JOIN, validate="many_to_one")
        found.append(matches[["release_row", "source_row", *_IEDB_FIELDS.values()]])
    if not found:
        raise ValueError("No historical IEDB records available")
    return pd.concat(found, ignore_index=True)


def _kim_links(labels: pd.DataFrame, path: Path) -> pd.DataFrame:
    source = kim2014_source_contract()["source"]
    _verify(path, source["sha256"])
    raw = pd.read_csv(path, sep="\t", dtype="string", keep_default_na=False)
    raw["source_row"] = raw.index + 1
    raw["pmid"] = source["pmid"]
    raw["measurement_units"] = "nM"
    raw["benchmark_partition"] = "kim2014_public_training"
    raw["_value"] = pd.to_numeric(raw.meas)
    kim = labels.loc[
        labels.origin.eq("kim2014"),
        ["release_row", "original_allele", "peptide", "legacy_value", "legacy_sign"],
    ].copy()
    kim["_value"] = pd.to_numeric(kim.legacy_value)
    return kim.merge(
        raw,
        left_on=["original_allele", "peptide", "_value", "legacy_sign"],
        right_on=["mhc", "sequence", "_value", "inequality"],
        validate="one_to_one",
    ).drop(columns="_value")


def _atlas_links(labels: pd.DataFrame, path: Path) -> pd.DataFrame:
    contract = load_systemhc_atlas_contract()
    _verify(path, contract["source"]["sha256"])
    raw = _read_systemhc_csv(path)
    raw["source_row"] = raw.index + 1
    # Match the *reported assignment* here. It remains an inference even
    # when a single allele is present. Preserve ambiguous and synthetic origins.
    hits = labels.loc[
        labels.origin.eq("systemhc-atlas"), ["release_row", "original_allele", "peptide"]
    ]
    matches = hits.merge(
        raw[raw.prob.ge(0.99)],
        left_on=["original_allele", "peptide"],
        right_on=["top_allele", "search_hit"],
        validate="one_to_many",
    )
    matches["restriction_evidence"] = "predicted"
    for key in (
        "original_pmid",
        "fallback_pmid",
        "pmid_role",
        "original_accession",
        "is_synthetic_library",
    ):
        matches[key] = matches.SysteMHC_ID.map(
            {k: entry[key] for k, entry in contract["datasets"].items()}
        )
    return matches


def _pool_links(labels: pd.DataFrame, pool: pd.DataFrame) -> pd.DataFrame:
    additional = labels.loc[
        labels.origin.eq("additional_ms"), ["release_row", "legacy_source", "allele", "peptide"]
    ].copy()
    additional["original_pmid"] = additional.legacy_source.str.removeprefix("MS:pmid:")
    return additional.merge(
        pool[pool.format.eq("MONOALLELIC")],
        left_on=["original_pmid", "allele", "peptide"],
        right_on=["original_pmid", "hla", "peptide"],
        validate="one_to_many",
    )[["release_row", "pool_row"]]


def _processing_rows(path: Path) -> pd.DataFrame:
    # Never project a generated negative, score or matching weight as experimental evidence.
    cols = [
        "sample_id",
        "hla",
        "peptide",
        "hit",
        "hit_id",
        "n_flank",
        "c_flank",
        "protein_accession",
    ]
    rows = pd.read_csv(path, dtype="string", usecols=cols, keep_default_na=False)
    if not rows.hit.isin(["0", "1"]).all():
        raise ValueError("Unexpected processing label")
    rows["release_row"] = rows.index + 1
    return rows


def _processing_links(rows: pd.DataFrame, pool: pd.DataFrame) -> pd.DataFrame:
    keys = ["sample_id", "peptide", "hla"]
    observations = rows[rows.hit.eq("1")]
    matches = observations.merge(pool[pool.format.eq("MONOALLELIC")], on=keys)
    return matches[["release_row", "pool_row"]]


def _contributors(bundle: Path, source: str, links: pd.DataFrame) -> pd.DataFrame:
    """Resolve through recorded raw line numbers, including contributors redirected by a build."""
    frame = pd.read_parquet(
        bundle / "observation_contributors.parquet",
        columns=["source_row", "source_record_id", "provenance_id", "relationships"],
        filters=[("source_dataset", "==", source)],
    )
    return links[["release_row", "source_row"]].merge(frame, on="source_row", how="inner")


def _inventory(labels: pd.DataFrame, links: pd.DataFrame) -> pd.DataFrame:
    """Count candidate records without losing a missing row or repeating a model label."""
    result = labels.copy()
    counts = links.groupby("release_row").size()
    result["n_source_records"] = result.release_row.map(counts).fillna(0).astype("int64")
    result["source_resolution"] = "multiple_candidates"
    result.loc[result.n_source_records.eq(1), "source_resolution"] = "unique_candidate"
    result.loc[result.n_source_records.eq(0), "source_resolution"] = "unresolved"
    if "hit" in result:
        result.loc[result.hit.eq("0"), "source_resolution"] = "generated_control"
    return result


def _write(frame: pd.DataFrame, path: Path) -> None:
    # Pandas cannot reconstruct some Arrow dictionary dtypes from its own
    # metadata. The physical columns contain the complete schema.
    table = pa.Table.from_pandas(frame, preserve_index=False).replace_schema_metadata(None)
    pq.write_table(table, path, compression="zstd")


def _counts(frame: pd.DataFrame, key: str) -> dict[str, int]:
    return {str(k): int(v) for k, v in frame[key].value_counts().items()}


def _audit_other_sources(
    root: Path, bundle: Path, kim: Path, atlas: Path, labels: pd.DataFrame, dest: Path
) -> tuple[pd.DataFrame, dict]:
    pool = pd.read_csv(
        root / "data_curated/ms.by_pmid.csv.bz2", dtype="string", keep_default_na=False
    )
    pool["pool_row"] = pool.index + 1
    _write(pool, dest / "presentation_pool.parquet")
    summary = {
        "n_pool_rows": len(pool),
        "n_original_studies": int(pool.original_pmid.nunique()),
        "final_presentation_fit": "not_distributed",
    }
    indices = []
    for name, path, linker in (
        ("kim2014", kim, _kim_links),
        ("systemhc_atlas", atlas, _atlas_links),
    ):
        links = linker(labels, path)
        _write(links, dest / f"{name}.parquet")
        indices.append(links[["release_row"]])
        contributors = _contributors(bundle, name, links)
        _write(contributors, dest / f"{name}_contributors.parquet")
        source_counts = {
            "n_source_links": len(links),
            "n_release_rows_with_contributors": int(contributors.release_row.nunique()),
        }
        if name == "systemhc_atlas":
            synthetic = links.groupby("release_row").is_synthetic_library.all()
            source_counts["n_synthetic_only_labels"] = int(synthetic.sum())
        summary[name] = source_counts
    extra = _pool_links(labels, pool)
    indices.append(extra[["release_row"]])
    _write(extra, dest / "additional_ms.parquet")
    for variant in ("no_flank", "with_flanks"):
        rows = _processing_rows(
            root / _MODELS / f"processing_predictor_{variant}_train_data.csv.bz2"
        )
        links = _processing_links(rows, pool)
        inventory = _inventory(rows, links)
        summary[variant] = _counts(inventory, "source_resolution")
        _write(inventory, dest / f"processing_{variant}.parquet")
        _write(links, dest / f"processing_{variant}_links.parquet")
    return pd.concat(indices, ignore_index=True), summary


def _numeric_comparison(historical: pd.DataFrame, binding: pd.DataFrame) -> pd.DataFrame:
    """Compare fields by stable ID, leaving both versions and sign reviews intact."""
    numeric = historical.loc[historical.measurement_units.eq("nM")]
    keys = ["iedb_assay_id", "measurement_inequality", "measurement_units"]
    current = binding.rename(
        columns={
            "quantitative_measurement": "quantitative_measurement_current",
            "assay_iri": "current_assay_iri",
        }
    )
    comparison = numeric[
        ["release_row", "source_row", "assay_iri", *keys, "quantitative_measurement"]
    ].merge(
        current[
            [
                *keys,
                "source",
                "current_assay_iri",
                "quantitative_measurement_current",
                "quantitative_value",
                "normalized_inequality",
                "operator_review_status",
            ]
        ],
        on="iedb_assay_id",
        suffixes=("_2023", "_current"),
        validate="one_to_many",
    )
    comparison["raw_sign_changed"] = comparison.measurement_inequality_2023.ne(
        comparison.measurement_inequality_current
    ).fillna(True)
    comparison["unit_changed"] = comparison.measurement_units_2023.ne(
        comparison.measurement_units_current
    ).fillna(True)
    old = pd.to_numeric(comparison.quantitative_measurement)
    new = pd.to_numeric(comparison.quantitative_value)
    comparison["value_changed"] = old.ne(new).fillna(True)
    comparison["value_comparison"] = compare_values(comparison)
    return comparison


def _current_evidence(bundle: Path, historical: pd.DataFrame, dest: Path) -> dict:
    """Locate candidates by assay ID. A shared study and peptide is only a coverage screen."""
    from .model_training import _standardize_binding_values

    pool = pd.read_parquet(dest / "presentation_pool.parquet")
    studies = set(pool.original_pmid)
    add_provider_ids(historical)
    if historical.iedb_assay_id.isna().any() or historical.iedb_assay_id.duplicated().any():
        raise ValueError("Expected unique historical IEDB assay identifiers")
    # Reuse one lookup index across all Parquet batches and modalities.
    wanted = pd.Index(historical.iedb_assay_id.astype(object))
    expected = historical.set_index("iedb_assay_id")
    tables = ("binding", "other_assays", "mhc_ligand_ms_observations")
    common = [
        "assay_iri",
        "reference_iri",
        "pmid",
        "source",
        "peptide",
        "mhc_restriction",
        "assay_method",
        "response_measured",
        "qualitative_measurement",
        "provenance_id",
        "assay_location_in_reference",
        "assay_comments",
        "host",
        "process_type",
        "in_vitro_process_type",
        "lod_value",
        "lod_unit",
        "lloq_value",
        "lloq_unit",
        "lod_basis",
        "limit_scope",
        "culture_condition",
        "cell_name",
        "source_tissue",
        "measurement_units",
        "measurement_inequality",
        "quantitative_measurement",
        "quantitative_value",
        "sample_id",
        "condition_id",
        "condition_status",
        "restriction_evidence",
        "is_predicted_restriction",
        "is_monoallelic",
        "ms_outcome_status",
    ]
    study_columns = [
        "pmid",
        "peptide",
        "sample_id",
        "condition_id",
        "condition_status",
        "provenance_id",
        "mhc_restriction",
        "restriction_evidence",
        "is_monoallelic",
        "is_predicted_restriction",
    ]
    study_frames = []
    identity = [
        "iedb_assay_id",
        "iedb_reference_id",
        "assay_iri",
        "reference_iri",
        "source",
        "provenance_id",
        "reference_matches_2023",
        "peptide_matches_2023",
    ]
    projected_parts = []
    summary = {}
    for name in tables:
        file = pq.ParquetFile(bundle / f"{name}.parquet")
        frames = []
        for batch in file.iter_batches(
            batch_size=150_000, columns=[c for c in common if c in file.schema_arrow.names]
        ):
            rows = batch.to_pandas(types_mapper=pd.ArrowDtype)
            if name == "mhc_ligand_ms_observations":
                rows["pmid"] = rows.pmid.astype("string")
                study_frames.append(rows.loc[rows.pmid.isin(studies), study_columns].copy())
            ids = iedb_record_ids(rows.assay_iri, "assay")
            match = rows.source.isin(["iedb", "cedar"]) & (
                wanted.get_indexer(pd.Index(ids, dtype=object)) >= 0
            )
            if match.any():
                frames.append(rows.loc[match].copy())
        if not frames:
            continue
        found = pd.concat(frames, ignore_index=True)
        add_provider_ids(found)
        # ID coverage and agreement on the measured entity are separate facts.
        for field, label in (("iedb_reference_id", "reference"), ("peptide", "peptide")):
            found[f"{label}_matches_2023"] = (
                found[field]
                .astype("string")
                .eq(found.iedb_assay_id.map(expected[field]))
                .fillna(False)
            )
        if name == "binding":
            _standardize_binding_values(found)
            comparison = _numeric_comparison(historical, found)
            _write(comparison, dest / "numeric_comparison.parquet")
            summary["numeric"] = {
                "n_comparisons": len(comparison),
                "n_raw_sign_changes": int(comparison.raw_sign_changed.sum()),
                "n_unit_changes": int(comparison.unit_changed.sum()),
                "n_value_changes": int(comparison.value_changed.sum()),
                "value_comparison": _counts(comparison, "value_comparison"),
            }
        projected_parts.append(found[identity].assign(table=name))
        summary[name] = {"n_assays": int(found.iedb_assay_id.nunique()), "n_rows": len(found)}
        _write(found, dest / f"current_{name}.parquet")
        del found, frames
    projected = (
        pd.concat(projected_parts, ignore_index=True)
        if projected_parts
        else pd.DataFrame(columns=[*identity, "table"])
    )
    present = historical.iedb_assay_id.isin(projected.iedb_assay_id)
    direct = historical.iedb_assay_id.isin(
        projected.loc[projected.source.eq("iedb"), "iedb_assay_id"]
    )
    summary["n_mirror_only_assays"] = int((present & ~direct).sum())
    for field in ("reference", "peptide"):
        mismatch = projected[f"{field}_matches_2023"].eq(False)
        summary[f"n_assays_with_{field}_conflict"] = int(
            projected.loc[mismatch, "iedb_assay_id"].nunique()
        )
    _write(projected, dest / "iedb_observations.parquet")
    historical["current_assay_id_present"] = present
    _write(historical, dest / "iedb_2023.parquet")
    summary["n_historical_records_without_current_id"] = int((~present).sum())
    summary["n_labels_without_current_id"] = int(
        historical.release_row.nunique() - historical.loc[present, "release_row"].nunique()
    )
    observations = (
        pd.concat(study_frames, ignore_index=True)
        if study_frames
        else pd.DataFrame(columns=study_columns)
    )
    # Keep original and reanalysis PMIDs distinct. Do not attribute a sample
    # condition or antigen source to a different arm on peptide overlap alone.
    keys = pool[["original_pmid", "peptide"]].drop_duplicates()
    candidates = observations.merge(
        keys,
        left_on=["pmid", "peptide"],
        right_on=["original_pmid", "peptide"],
        validate="many_to_one",
    )
    _write(candidates, dest / "study_candidates.parquet")
    coverage = pool.merge(
        candidates[["original_pmid", "peptide"]].drop_duplicates(),
        on=["original_pmid", "peptide"],
        how="left",
        indicator=True,
    )
    _write(coverage.loc[coverage._merge.eq("left_only"), pool.columns], dest / "pool_gaps.parquet")
    summary["n_pool_rows_without_same_study_peptide"] = int(coverage._merge.eq("left_only").sum())
    summary["n_pool_rows"] = len(pool)
    samples = pd.read_parquet(bundle / "samples.parquet")
    _write(
        samples[samples.sample_id.isin(candidates.sample_id)], dest / "candidate_samples.parquet"
    )
    return summary


def _candidate_review(rows: pd.DataFrame) -> pd.DataFrame:
    """Report fields that vary within a released label, never evidence of identity."""
    repeated = rows.loc[rows.release_row.duplicated(keep=False)]
    groups = repeated.groupby("release_row", sort=True)
    counts = groups.size().rename("n_source_records")
    ignored = {
        "release_row",
        "source_row",
        "assay_iri",
        "iedb_assay_id",
        "iedb_reference_id",
        "current_assay_id_present",
    }
    fields = sorted(set(rows.columns) - ignored)
    differs = groups[fields].nunique(dropna=False).gt(1)
    changes = pd.Series("", index=counts.index, dtype="string")
    for col in fields:
        mask = differs[col]
        changes.loc[mask] += col + ";"
    return counts.to_frame().assign(differing_fields=changes.str.rstrip(";")).reset_index()


def write_measurement_index(audit: Path, output: Path) -> dict:
    """Index the observed source records referenced by a local 2.3.0 audit (#1629).

    A record can be a candidate for many release labels. This counts each
    source row once without assigning an ambiguous label to any one candidate.
    Generated controls have no source links. Preserve synthetic library flags.
    """
    from .measurements import annotate_measurement_duplicates

    summary = json.loads((audit / "summary.json").read_text())
    if summary["source_manifest_sha256"] != _digest(_MANIFEST):
        raise ValueError("Incompatible MHCflurry source manifest")
    manifest = load_curation_yaml(_MANIFEST)
    digests = {
        "iedb_2023": manifest["iedb"]["sha256"],
        "kim2014": kim2014_source_contract()["source"]["sha256"],
        "systemhc_atlas": load_systemhc_atlas_contract()["source"]["sha256"],
        "presentation_pool": manifest["sha256"]["data_curated/ms.by_pmid.csv.bz2"],
    }
    links = []
    reviews = []
    for source_table, digest in digests.items():
        rows = pd.read_parquet(audit / f"{source_table}.parquet")
        if source_table == "presentation_pool":
            rows = rows.rename(columns={"pool_row": "source_row"})
        if rows.source_row.isna().any() or not rows.source_row.is_unique:
            raise ValueError(f"Nonunique or missing row locator in {source_table}")
        if source_table == "presentation_pool":
            for name in (
                "additional_ms",
                "processing_no_flank_links",
                "processing_with_flanks_links",
            ):
                membership = pd.read_parquet(audit / f"{name}.parquet").rename(
                    columns={"pool_row": "source_row"}
                )
                if not membership.source_row.isin(rows.source_row).all():
                    raise ValueError(f"Missing pool row in {name}")
                if name == "additional_ms":
                    reviews.append(
                        _candidate_review(
                            membership.merge(rows, on="source_row", validate="many_to_one")
                        )
                    )
                release_table = (
                    "affinity" if name == "additional_ms" else name.removesuffix("_links")
                )
                links.append(
                    membership.assign(
                        release_table=release_table,
                        source_table=source_table,
                        source_sha256=digest,
                    )
                )
        else:
            reviews.append(_candidate_review(rows))
            source_links = rows[["release_row", "source_row"]].assign(
                release_table="affinity", source_table=source_table, source_sha256=digest
            )
            if source_table == "systemhc_atlas":
                source_links["is_synthetic_library"] = rows["is_synthetic_library"].astype(
                    "boolean"
                )
            links.append(source_links)
        del rows
    all_links = pd.concat(links, ignore_index=True)
    del links
    if all_links.duplicated(["release_table", "release_row", "source_table", "source_row"]).any():
        raise ValueError("Duplicate release-to-source link")
    # Validate the candidate count for *every* observation, including zeros.
    for name in ("affinity", "processing_no_flank", "processing_with_flanks"):
        inventory = pd.read_parquet(
            audit / f"{name}.parquet", columns=["release_row", "n_source_records"]
        )
        counts = all_links.loc[all_links.release_table.eq(name), "release_row"].value_counts()
        if not (
            inventory.release_row.map(counts).fillna(0).eq(inventory.n_source_records).all()
            and inventory.n_source_records.sum() == counts.sum()
            and inventory.release_row.is_unique
        ):
            raise ValueError(f"Inconsistent source counts for {name}")
    review = pd.concat(reviews, ignore_index=True)
    affinity = pd.read_parquet(
        audit / "affinity.parquet",
        columns=["release_row", "origin", "label_basis", "n_source_records"],
    )
    review = affinity.loc[affinity.n_source_records.gt(1)].merge(
        review, on=["release_row", "n_source_records"], how="left", validate="one_to_one"
    )
    if review.differing_fields.isna().any():
        raise ValueError("Missing candidate comparison")
    annotated = annotate_measurement_duplicates(all_links)
    if annotated.verified_measurement_id.isna().any():
        raise ValueError("Ambiguous source row identity")
    result = {
        "n_source_links": len(annotated),
        "n_source_records": int(annotated.verified_measurement_id.nunique()),
        "n_repeated_links": int(annotated.measurement_duplicate_status.eq("duplicate").sum()),
        "n_multiple_candidate_labels": len(review),
        "n_labels_with_identical_recorded_fields": int(review.differing_fields.eq("").sum()),
        "source_manifest_sha256": summary["source_manifest_sha256"],
    }
    output.mkdir(parents=True, exist_ok=False)
    _write(annotated, output / "measurement_links.parquet")
    _write(review, output / "candidate_review.parquet")
    (output / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def audit_sources(
    *,
    release: Path,
    bundle: Path,
    iedb: Path,
    kim: Path,
    atlas: Path,
    output: Path,
    current_iedb: Path | None = None,
) -> dict:
    """Write local audit tables. Refuse unpinned input or an existing output directory."""
    manifest = load_curation_yaml(_MANIFEST)
    for rel, digest in manifest["sha256"].items():
        _verify(release / rel, digest)
    _verify(iedb, manifest["iedb"]["sha256"])
    bundle = bundle.resolve(strict=True)
    if current_iedb is not None:
        meta = json.loads((bundle / "observations_meta.json").read_text())
        current_sha = meta["provenance"]["sources"]["iedb"]["sha256"]
        _verify(current_iedb, current_sha)
    output.mkdir(parents=True, exist_ok=False)
    labels = _released_affinity(release)
    indices, summary = _audit_other_sources(release, bundle, kim, atlas, labels, output)
    historical = _historical_iedb(iedb, labels)
    inventory = _inventory(
        labels, pd.concat([indices, historical[["release_row"]]], ignore_index=True)
    )
    _write(inventory, output / "affinity.parquet")
    summary["affinity"] = {
        f"{origin}/{kind}/{basis}": _counts(rows, "source_resolution")
        for (origin, kind, basis), rows in inventory.groupby(
            ["origin", "legacy_kind", "label_basis"]
        )
    }
    summary["n_affinity_labels"] = len(inventory)
    summary["n_iedb_candidate_records"] = len(historical)
    summary["current"] = _current_evidence(bundle, historical, output)
    if current_iedb is not None:
        tables, review = review_lineage(
            historical,
            pd.read_parquet(output / "iedb_observations.parquet"),
            current_iedb,
            _IEDB_FIELDS,
        )
        for name, table in tables.items():
            _write(table, output / f"iedb_{name}.parquet")
        summary["iedb_lineage"] = {**review, "current_csv_sha256": current_sha}
        del tables
    summary["version"] = manifest["version"]
    summary["source_manifest_sha256"] = _digest(_MANIFEST)
    summary["bundle"] = bundle.name
    summary["bundle_sha256"] = {
        name: _digest(bundle / f"{name}.parquet")
        for name in (
            "binding",
            "other_assays",
            "mhc_ligand_ms_observations",
            "samples",
            "observation_contributors",
        )
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    write_measurement_index(output, output / "measurements")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("release", "bundle", "iedb", "kim", "atlas", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument(
        "--current-iedb", type=Path, help="Check lineage against the bundle's original IEDB CSV"
    )
    print(json.dumps(audit_sources(**vars(parser.parse_args())), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
