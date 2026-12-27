"""Adversarial fixtures for grain-safe v2 evidence requests."""

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from hitlist.evidence_bindings import materialized_bindings
from hitlist.evidence_recipe import RecipeError, _read_recipe, verify_recipe_package
from hitlist.evidence_store import (
    EvidenceFieldError,
    EvidenceQueryError,
    EvidenceRelationshipError,
    EvidenceStore,
)


def _store(tmp_path, rows):
    bindings = materialized_bindings(
        package_features=("canonical_mapp",)
        if any(name.startswith("mapp_") for name in rows)
        else ()
    )
    schemas = {}
    for name, values in rows.items():
        path = tmp_path / bindings[name][0].materialized_artifact
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            values if isinstance(values, pa.Table) else pa.Table.from_pylist(values), path
        )
        schemas[name] = pq.ParquetFile(path).schema_arrow
    (tmp_path / "manifest.json").write_text(json.dumps({"schema_version": 6}))
    store = EvidenceStore.__new__(EvidenceStore)
    store.directory = tmp_path
    store.manifest = {"schema_version": 6}
    store.bindings = {name: bindings[name] for name in rows}
    store.schemas = schemas
    return store


def test_recipe_yaml_rejects_duplicate_keys(tmp_path):
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text("schema_version: 1\nschema_version: 2\n")
    with pytest.raises(yaml.constructor.ConstructorError, match="duplicate key"):
        _read_recipe(recipe)


@pytest.mark.parametrize("collection", [list, tuple, set, frozenset])
@pytest.mark.parametrize("field", ["native.probe", "context.native.probe"])
@pytest.mark.parametrize(
    "dtype,value",
    [(pa.string(), "x"), (pa.large_string(), "x"), (pa.int64(), 1), (pa.float64(), 1.5)],
)
def test_empty_membership_preserves_direct_and_related_schema(
    tmp_path, collection, field, dtype, value
):
    source = pa.table(
        {"measurement_id": ["m"], "context_id": ["ctx"], "probe": pa.array([value], type=dtype)}
    )
    context = pa.table({"context_id": ["ctx"], "probe": pa.array([value], type=dtype)})
    store = _store(tmp_path, {"hap1_quantities": source, "hap1_contexts": context})
    fields = ["measurement_id", "native.probe", "context.native.probe"]
    baseline = store.query("hap1_quantities", select=fields, joins=["context"], limit=None)
    where = {field: {"op": "in", "value": collection()}}
    result = store.query(
        "hap1_quantities", select=fields, joins=["context"], where=where, limit=None
    )
    assert result.n_rows == 0
    assert result.table.schema == baseline.table.schema
    assert store.count("hap1_quantities", joins=["context"], where=where) == 0
    assert (
        store.count(
            "hap1_quantities", joins=["context"], where={field: {"op": "in", "value": [value]}}
        )
        == 1
    )


def test_empty_membership_still_validates_other_predicates(tmp_path):
    store = _store(tmp_path, {"hap1_quantities": [{"measurement_id": "m", "value": 1.0}]})
    with pytest.raises(EvidenceQueryError, match="requires a sequence"):
        store.query(
            "hap1_quantities",
            select=["measurement_id"],
            where={
                "measurement_id": {"op": "in", "value": []},
                "native.value": {"op": "in", "value": "invalid"},
            },
        )


@pytest.mark.parametrize("keys", [[None], [None, "ctx"]])
def test_optional_context_join_preserves_null_rows_and_never_matches_null_identity(tmp_path, keys):
    store = _store(
        tmp_path / "source",
        {
            "hap1_precursors": [
                {"source_record_id": str(i), "context_id": key} for i, key in enumerate(keys)
            ],
            "hap1_contexts": [
                {"context_id": None, "condition_knockout_genes": "must_not_match"},
                {"context_id": "ctx", "condition_knockout_genes": "TAP1"},
            ],
        },
    )
    result = store.query(
        "hap1_precursors",
        select=["source_record_id", "context.condition_knockout_genes"],
        joins=["context"],
        limit=None,
    )
    assert result.table["context.condition_knockout_genes"].to_pylist() == [
        None if key is None else "TAP1" for key in keys
    ]
    assert result.table.schema.field("context.condition_knockout_genes").type == pa.string()


def test_required_context_join_rejects_null_source_key(tmp_path):
    store = _store(
        tmp_path / "source",
        {
            "hap1_quantities": [{"measurement_id": "m", "context_id": None}],
            "hap1_contexts": [{"context_id": "ctx", "condition_knockout_genes": "TAP1"}],
        },
    )
    with pytest.raises(EvidenceRelationshipError, match="missing"):
        store.query(
            "hap1_quantities", select=["context.condition_knockout_genes"], joins=["context"]
        )


def test_mapp_context_graph_exposes_source_arm_without_physical_pairing(tmp_path):
    store = _store(
        tmp_path / "source",
        {
            "mapp_acquisition": [
                {
                    "channel_id": "pxd009092:run:run_1",
                    "source_record_id": "summary:2",
                    "experiment_raw": "run_1",
                    "condition": "UT",
                    "material_link_precision": "acquisition_run_unresolved_specimen",
                }
            ],
            "mapp_material_context": [
                {
                    "context_id": "pxd009092:run:run_1",
                    "context_kind": "source_acquisition",
                    "condition_id": "pxd009092:arm:UT",
                    "condition_text": "UT",
                    "condition_status": "source_run_label",
                    "specimen_id": None,
                    "aliquot_id": None,
                    "material_link_precision": "source_acquisition",
                    "context_status": "source_acquisition_unresolved_specimen_aliquot",
                    "source_locator": "summary:2",
                },
                {
                    "context_id": "pxd009092:arm:UT",
                    "context_kind": "study_arm",
                    "condition_id": "pxd009092:arm:UT",
                    "condition_text": "UT",
                    "condition_status": "source_run_label",
                    "specimen_id": None,
                    "aliquot_id": None,
                    "material_link_precision": "study_arm",
                    "context_status": "source_labelled_study_arm_without_physical_material_identity",
                    "source_locator": "summary:2",
                },
            ],
            "mapp_material_link": [
                {
                    "claim_id": "run_1:in_arm",
                    "source_context_id": "pxd009092:run:run_1",
                    "target_context_id": "pxd009092:arm:UT",
                    "assertion_predicate": "source_acquisition_in_study_arm",
                    "assertion_status": "source_reported",
                    "material_link_precision": "study_arm",
                    "source_locator": "summary:2",
                }
            ],
        },
    )
    run = store.query(
        "mapp_acquisition",
        select=[
            "channel_id",
            "material_context.condition_id",
            "material_context.specimen_id",
            "material_context.aliquot_id",
        ],
        joins=["material_context"],
        limit=None,
    ).table.to_pylist()
    assert run == [
        {
            "channel_id": "pxd009092:run:run_1",
            "material_context.condition_id": "pxd009092:arm:UT",
            "material_context.specimen_id": None,
            "material_context.aliquot_id": None,
        }
    ]
    link = store.query(
        "mapp_material_link",
        select=["target_material_context.context_kind", "material_link_precision"],
        joins=["target_material_context"],
        limit=None,
    ).table.to_pylist()
    assert link == [
        {
            "target_material_context.context_kind": "study_arm",
            "material_link_precision": "study_arm",
        }
    ]


def test_mhc_partition_and_measurement_do_not_convert_negative_ms(tmp_path):
    store = _store(
        tmp_path,
        {
            "mhc_positive_ms": [
                {"observation_id": "positive", "evidence_type": "mhc_positive_ms"},
                {"observation_id": "negative", "evidence_type": "mhc_other"},
            ],
            "mhc_other": [
                {"observation_id": "positive", "evidence_type": "mhc_positive_ms"},
                {"observation_id": "negative", "evidence_type": "mhc_other"},
            ],
            "mhc_reported_measurement": [
                {"observation_id": "positive", "qualitative_result": "Positive"},
                {"observation_id": "negative", "qualitative_result": "Negative"},
            ],
        },
    )
    fields = ["observation_id", "reported_measurement.qualitative_result"]
    positive = store.query(
        "mhc_positive_ms", select=fields, joins=["reported_measurement"], limit=None
    )
    other = store.query("mhc_other", select=fields, joins=["reported_measurement"], limit=None)
    assert positive.table.to_pylist() == [
        {"observation_id": "positive", "reported_measurement.qualitative_result": "Positive"}
    ]
    assert other.table.to_pylist() == [
        {"observation_id": "negative", "reported_measurement.qualitative_result": "Negative"}
    ]


def test_join_requires_name_and_rejects_broken_one_to_one(tmp_path):
    store = _store(
        tmp_path,
        {
            "mhc_positive_ms": [{"observation_id": "a", "evidence_type": "mhc_positive_ms"}],
            "mhc_reported_measurement": [
                {"observation_id": "a", "qualitative_result": "Positive"},
                {"observation_id": "a", "qualitative_result": "Negative"},
            ],
        },
    )
    field = "reported_measurement.qualitative_result"
    with pytest.raises(EvidenceRelationshipError, match="Name relationship"):
        store.query("mhc_positive_ms", select=[field])
    with pytest.raises(EvidenceRelationshipError, match="multiple target rows"):
        store.query(
            "mhc_positive_ms",
            select=[field],
            joins=["reported_measurement"],
        )
    # #1760: filtering a 1:1 join must enforce cardinality before discarding conflicting rows.
    filtered = {"joins": ["reported_measurement"], "where": {field: "Positive"}}
    with pytest.raises(EvidenceRelationshipError, match="multiple target rows"):
        store.count("mhc_positive_ms", **filtered)
    for cols in (["observation_id"], ["observation_id", field]):
        with pytest.raises(EvidenceRelationshipError, match="multiple target rows"):
            store.query("mhc_positive_ms", select=cols, **filtered)
        with pytest.raises(EvidenceRelationshipError, match="multiple target rows"):
            list(store.iter_query("mhc_positive_ms", select=cols, **filtered))


def test_source_numeric_representations_are_distinct_measurements(tmp_path):
    store = _store(
        tmp_path,
        {
            "bulk_ms_protein": [
                {"observation_id": "protein:1", "grain": "protein", "protein_id": "P1"}
            ],
            "bulk_numeric_measurement": [
                {
                    "observation_id": "protein:1",
                    "measurement_id": "protein:1:log2",
                    "quantity_scale": "log2_intensity",
                    "quantitative_value": 3.0,
                },
                {
                    "observation_id": "protein:1",
                    "measurement_id": "protein:1:percentile",
                    "quantity_scale": "abundance_percentile",
                    "quantitative_value": 0.8,
                },
            ],
        },
    )
    values = store.query(
        "bulk_numeric_measurement",
        select=["measurement_id", "quantity_scale", "quantitative_value"],
        limit=None,
    ).table.to_pylist()
    assert [value["quantity_scale"] for value in values] == [
        "log2_intensity",
        "abundance_percentile",
    ]
    with pytest.raises(EvidenceRelationshipError, match="many cardinality"):
        store.query(
            "bulk_ms_protein",
            select=["numeric_measurements.quantitative_value"],
            joins=["numeric_measurements"],
        )


def test_project_instrument_is_not_result_instrument(tmp_path):
    store = _store(
        tmp_path,
        {
            "external_mhc_peptide_quantity": [
                {
                    "result_id": "r1",
                    "peptide_row_id": "p1",
                    "channel_id": "c1",
                    "table_number": 7,
                    "endpoint": "observed_source_intensity",
                }
            ],
            "external_context_assertion": [
                {
                    "assertion_id": "project:1",
                    "predicate": "instrument",
                    "value_raw": "Orbitrap Exploris 480",
                    "scope": "project_not_individual_run",
                }
            ],
        },
    )
    with pytest.raises(EvidenceFieldError, match="unavailable"):
        store.query("external_mhc_peptide_quantity", select=["instrument"])
    claim = store.query(
        "external_context_assertion",
        select=["assertion_predicate", "assertion_value", "source_scope"],
    ).table.to_pylist()[0]
    assert claim == {
        "assertion_predicate": "instrument",
        "assertion_value": "Orbitrap Exploris 480",
        "source_scope": "project_not_individual_run",
    }


def test_mouse_reference_context_keeps_measurements_and_roles_distinct(tmp_path):
    store = _store(
        tmp_path / "source",
        {
            "external_quantity_measurement": [
                {
                    "measurement_id": "m9",
                    "result_id": "r9",
                    "representation": "raw_tmt_intensity",
                    "reported_value": 4.0,
                    "unit": "source_intensity_units",
                    "quantity_scale": "relative_tmt_signal",
                    "value_status": "source_reported",
                },
                {
                    "measurement_id": "m10",
                    "result_id": "r10",
                    "representation": "raw_tmt_intensity",
                    "reported_value": 5.0,
                    "unit": "source_intensity_units",
                    "quantity_scale": "relative_tmt_signal",
                    "value_status": "source_reported",
                },
            ],
            "external_reference_result_context": [
                {
                    "result_id": "r9",
                    "peptide_row_id": "p9",
                    "component": "shared-parent-component",
                    "source_parent_status": "exact_sequence_match",
                    "measured_population": "macrophage",
                    "partner_population": "tumor_cell",
                    "material_link_precision": "assay_channel_unresolved_specimen",
                    "specimen_status": "unresolved",
                    "organism_taxon_id": "10090",
                },
                {
                    "result_id": "r10",
                    "peptide_row_id": "p10",
                    "component": "shared-parent-component",
                    "source_parent_status": "missing_id",
                    "measured_population": "macrophage",
                    "partner_population": "mhc_i_loss_tumor_cell",
                    "material_link_precision": "assay_channel_unresolved_specimen",
                    "specimen_status": "unresolved",
                    "organism_taxon_id": "10090",
                },
            ],
        },
    )
    rows = store.query(
        "external_quantity_measurement",
        select=[
            "measurement_id",
            "reference_context.measured_population",
            "reference_context.partner_population",
            "reference_context.source_parent_status",
            "reference_context.specimen_status",
        ],
        joins=["reference_context"],
    ).table.to_pylist()
    assert len(rows) == 2
    assert [row["reference_context.measured_population"] for row in rows] == [
        "macrophage",
        "macrophage",
    ]
    assert rows[1]["reference_context.partner_population"] == "mhc_i_loss_tumor_cell"
    assert rows[1]["reference_context.source_parent_status"] == "missing_id"
    assert all(row["reference_context.specimen_status"] == "unresolved" for row in rows)
    recipe = {
        "schema_version": 1,
        "name": "reported_mouse_signal",
        "mapping_policy": "no_expansion",
        "sources": [
            {
                "evidence_type": "external_quantity_measurement",
                "row_id": "measurement_id",
                "select": ["reference_context.source_record_id"],
                "joins": ["reference_context"],
                "where": {"representation": "raw_tmt_intensity"},
                "target": {
                    "field": "reported_value",
                    "mode": "numeric",
                    "unit_field": "measurement_unit",
                    "allowed_units": ["source_intensity_units"],
                    "scale_field": "quantity_scale",
                    "allowed_scales": ["relative_tmt_signal"],
                    "status_field": "value_status",
                    "allowed_statuses": ["source_reported"],
                },
                "context_precision": {
                    "field": "reference_context.material_link_precision",
                    "allowed": ["assay_channel_unresolved_specimen"],
                    "on_mismatch": "ambiguous",
                },
                "grouping": {
                    "fields": ["reference_context.component"],
                    "on_missing": "mark_uncertain",
                },
            }
        ],
    }
    output = tmp_path / "training"
    store.materialize(recipe, output)
    base = output / "sources" / "external_quantity_measurement"
    assert pq.read_table(base / "accepted.parquet").num_rows == 2
    assert {
        row["source_record_id"] for row in pq.read_table(base / "contributors.parquet").to_pylist()
    } == {
        "p9",
        "p10",
    }
    assert (
        len({row["split_group_id"] for row in pq.read_table(base / "lineage.parquet").to_pylist()})
        == 1
    )


def test_tcell_availability_is_not_a_peptide_label(tmp_path):
    store = _store(
        tmp_path,
        {
            "tcell_availability": [
                {
                    "source_assay_id": "123",
                    "assay_family": "soluble_factor_release",
                    "qualitative_measurement": "Positive",
                }
            ],
            "tcell_functional_peptide": [
                {
                    "source_assay_id": "123",
                    "task": "assay_specific_tcell_qualitative_response",
                    "peptide": "LLDVTAAV",
                    "source_qualitative_result": "Positive",
                }
            ],
        },
    )
    with pytest.raises(EvidenceFieldError, match="Unknown field"):
        store.query("tcell_availability", select=["peptide_sequence"])
    assert store.query(
        "tcell_functional_peptide", select=["peptide_sequence", "qualitative_result"]
    ).table.to_pylist() == [{"peptide_sequence": "LLDVTAAV", "qualitative_result": "Positive"}]


def test_recipe_retains_accepted_excluded_and_ambiguous_candidates(tmp_path):
    store = _store(
        tmp_path / "source",
        {
            "mhc_positive_ms": [
                {
                    "observation_id": "a",
                    "evidence_type": "mhc_positive_ms",
                    "peptide_sequence": "LLDVTAAV",
                    "source_dataset": "iedb",
                },
                {
                    "observation_id": "b",
                    "evidence_type": "mhc_positive_ms",
                    "peptide_sequence": "VVVVVVVV",
                    "source_dataset": "iedb",
                },
                {
                    "observation_id": "c",
                    "evidence_type": "mhc_positive_ms",
                    "peptide_sequence": None,
                    "source_dataset": "cedar",
                },
            ],
            "mhc_reported_measurement": [
                {"observation_id": "a", "qualitative_result": "Positive"},
                {"observation_id": "b", "qualitative_result": "Positive-Low"},
                {"observation_id": "c", "qualitative_result": "Positive"},
            ],
            "source_contributor": [
                {
                    "provenance_id": "a",
                    "source_record_id": "iedb:a",
                    "source_dataset": "iedb",
                    "original_pmid": "1",
                    "source_row": 1,
                    "relationships": '["retained"]',
                },
                {
                    "provenance_id": "a",
                    "source_record_id": "cedar:a",
                    "source_dataset": "cedar",
                    "original_pmid": "1",
                    "source_row": 2,
                    "relationships": '["database_copy"]',
                },
                {
                    "provenance_id": "b",
                    "source_record_id": "iedb:b",
                    "source_dataset": "iedb",
                    "original_pmid": "1",
                    "source_row": 3,
                    "relationships": '["retained"]',
                },
                {
                    "provenance_id": "c",
                    "source_record_id": "iedb:c",
                    "source_dataset": "iedb",
                    "original_pmid": "1",
                    "source_row": 4,
                    "relationships": '["retained"]',
                },
            ],
        },
    )
    recipe = {
        "schema_version": 1,
        "name": "strict_positive_ligand",
        "mapping_policy": "no_expansion",
        "sources": [
            {
                "evidence_type": "mhc_positive_ms",
                "row_id": "observation_id",
                "select": ["peptide_sequence", "source_dataset"],
                "joins": ["reported_measurement"],
                "required_fields": ["peptide_sequence"],
                "target": {
                    "field": "reported_measurement.qualitative_result",
                    "mode": "mapped",
                    "dtype": "boolean",
                    "map": {"Positive": True},
                },
                "grouping": {"fields": ["source_dataset"], "on_missing": "mark_uncertain"},
            }
        ],
    }
    output = tmp_path / "training"
    store.materialize(recipe, output)
    manifest = verify_recipe_package(output, source_package=store.directory)
    report = manifest["coverage"]["mhc_positive_ms"]
    assert (
        report["n_candidates"],
        report["n_accepted"],
        report["n_excluded"],
        report["n_ambiguous"],
    ) == (
        3,
        1,
        1,
        1,
    )
    assert report["reason_counts"] == {
        "missing_required:peptide_sequence": 1,
        "unmapped_target": 1,
    }
    base = output / "sources" / "mhc_positive_ms"
    accepted = pq.read_table(base / "accepted.parquet").to_pylist()
    assert [(row["candidate_id"], row["target_value"]) for row in accepted] == [
        ("mhc_positive_ms:a", True)
    ]
    contributors = pq.read_table(base / "contributors.parquet").to_pylist()
    assert len(contributors) == 4
    assert {
        row["source_dataset"] for row in contributors if row["candidate_id"] == "mhc_positive_ms:a"
    } == {"iedb", "cedar"}
    assert pq.read_table(base / "lineage.parquet").num_rows == 3


def test_recipe_includes_direct_source_lineage_without_explicit_selection(tmp_path):
    store = _store(
        tmp_path / "source",
        {
            "bulk_ms_peptide": [
                {
                    "grain": "peptide",
                    "source_record_id": "bulk:row:7",
                    "source_dataset": "bulk",
                    "peptide_sequence": "LLDVTAAV",
                }
            ]
        },
    )
    recipe = {
        "schema_version": 1,
        "name": "bulk_peptide_inventory",
        "mapping_policy": "no_expansion",
        "sources": [
            {
                "evidence_type": "bulk_ms_peptide",
                "row_id": "source_record_id",
                "select": ["peptide_sequence"],
                "target": {"field": "peptide_sequence", "mode": "category"},
                "grouping": {"fields": ["source_dataset"], "on_missing": "mark_uncertain"},
            }
        ],
    }
    output = tmp_path / "training"
    store.materialize(recipe, output)
    base = output / "sources" / "bulk_ms_peptide"
    assert pq.read_table(base / "accepted.parquet").to_pylist()[0]["source_dataset"] == "bulk"
    assert (
        pq.read_table(base / "contributors.parquet").to_pylist()[0]["source_record_id"]
        == "bulk:row:7"
    )


def test_recipe_refuses_duplicate_candidate_identity(tmp_path):
    store = _store(
        tmp_path / "source",
        {
            "bulk_numeric_measurement": [
                {
                    "measurement_id": "duplicate",
                    "quantitative_value": 1.0,
                    "quantity_scale": "tpm",
                    "value_status": "source_numeric_cell",
                },
                {
                    "measurement_id": "duplicate",
                    "quantitative_value": 2.0,
                    "quantity_scale": "tpm",
                    "value_status": "source_numeric_cell",
                },
            ]
        },
    )
    recipe = {
        "schema_version": 1,
        "name": "duplicate_guard",
        "mapping_policy": "no_expansion",
        "sources": [
            {
                "evidence_type": "bulk_numeric_measurement",
                "row_id": "measurement_id",
                "target": {
                    "field": "quantitative_value",
                    "mode": "numeric",
                    "scale_field": "quantity_scale",
                    "allowed_scales": ["tpm"],
                    "status_field": "value_status",
                    "allowed_statuses": ["source_numeric_cell"],
                },
                "grouping": {"fields": ["quantity_scale"], "on_missing": "mark_uncertain"},
            }
        ],
    }
    with pytest.raises(RecipeError, match="Duplicate candidate identity"):
        store.materialize(recipe, tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_numeric_recipe_marks_censoring_and_unknown_units_ambiguous(tmp_path):
    store = _store(
        tmp_path / "source",
        {
            "mhc_reported_measurement": [
                {
                    "measurement_id": "exact",
                    "observation_id": "assay:a",
                    "quantitative_value": 50.0,
                    "measurement_unit": "nM",
                    "measurement_inequality": "=",
                    "quantitative_status": "reported",
                },
                {
                    "measurement_id": "censored",
                    "observation_id": "assay:b",
                    "quantitative_value": 100.0,
                    "measurement_unit": "nM",
                    "measurement_inequality": "<",
                    "quantitative_status": "reported",
                },
                {
                    "measurement_id": "unitless",
                    "observation_id": "assay:c",
                    "quantitative_value": 200.0,
                    "measurement_unit": None,
                    "measurement_inequality": "=",
                    "quantitative_status": "reported",
                },
            ]
        },
    )
    recipe = {
        "schema_version": 1,
        "name": "exact_affinity",
        "mapping_policy": "no_expansion",
        "sources": [
            {
                "evidence_type": "mhc_reported_measurement",
                "row_id": "measurement_id",
                "target": {
                    "field": "quantitative_value",
                    "mode": "numeric",
                    "unit_field": "measurement_unit",
                    "allowed_units": ["nM"],
                    "inequality_field": "measurement_inequality",
                    "allowed_inequalities": ["="],
                    "status_field": "quantitative_status",
                    "allowed_statuses": ["reported"],
                },
                "grouping": {"fields": ["observation_id"], "on_missing": "exclude"},
            }
        ],
    }
    output = tmp_path / "output"
    store.materialize(recipe, output)
    report = verify_recipe_package(output)["coverage"]["mhc_reported_measurement"]
    assert (report["n_accepted"], report["n_ambiguous"], report["n_excluded"]) == (
        1,
        2,
        0,
    )
    assert report["reason_counts"] == {
        "inequality_not_allowed": 1,
        "unit_not_allowed": 1,
    }


def test_numeric_unit_conversion_preserves_censored_values_as_ambiguous(tmp_path):
    store = _store(
        tmp_path / "source",
        {
            "mhc_reported_measurement": [
                {
                    "measurement_id": "exact",
                    "observation_id": "a",
                    "quantitative_value": 0.5,
                    "measurement_unit": "uM",
                    "measurement_inequality": "=",
                    "quantitative_status": "reported",
                },
                {
                    "measurement_id": "censored",
                    "observation_id": "b",
                    "quantitative_value": 0.5,
                    "measurement_unit": "uM",
                    "measurement_inequality": ">",
                    "quantitative_status": "reported",
                },
            ]
        },
    )
    target = {
        "field": "quantitative_value",
        "mode": "numeric",
        "unit_field": "measurement_unit",
        "allowed_units": ["uM"],
        "unit_conversion": {"output_unit": "nM", "factor_by_unit": {"uM": 1000.0}},
        "inequality_field": "measurement_inequality",
        "allowed_inequalities": ["="],
        "status_field": "quantitative_status",
        "allowed_statuses": ["reported"],
    }
    recipe = {
        "schema_version": 1,
        "name": "exact_binding_nM",
        "mapping_policy": "no_expansion",
        "sources": [
            {
                "evidence_type": "mhc_reported_measurement",
                "row_id": "measurement_id",
                "target": target,
                "grouping": {"fields": ["observation_id"], "on_missing": "mark_uncertain"},
            }
        ],
    }
    output = tmp_path / "training"
    store.materialize(recipe, output)
    base = output / "sources" / "mhc_reported_measurement"
    accepted = pq.read_table(base / "accepted.parquet").to_pylist()
    ambiguous = pq.read_table(base / "ambiguous.parquet").to_pylist()
    assert [(row["target_value"], row["target_unit"]) for row in accepted] == [(500.0, "nM")]
    assert ambiguous[0]["reason_codes"] == ["inequality_not_allowed"]
    assert ambiguous[0]["measurement_inequality"] == ">"
    target["allowed_inequalities"] = [">"]
    with pytest.raises(RecipeError, match="Censored inequalities"):
        store.materialize(recipe, tmp_path / "invalid")


def test_optional_join_is_null_matches_projected_values_and_covers_all_rows(tmp_path):
    """#1759: optional-join is_null must match projected nulls without joining on null identity."""
    store = _store(
        tmp_path / "source",
        {
            "hap1_precursors": [
                {"source_record_id": str(i), "context_id": key}
                for i, key in enumerate([None, "absent", "ctx", "known"])
            ],
            "hap1_contexts": [
                {"context_id": None, "condition_knockout_genes": "must_not_match"},
                {"context_id": "ctx", "condition_knockout_genes": None},
                {"context_id": "known", "condition_knockout_genes": "value"},
            ],
        },
    )
    field = "context.condition_knockout_genes"
    select = ["source_record_id", field]

    unfiltered = store.query("hap1_precursors", select=select, joins=["context"], limit=None)
    assert unfiltered.table.to_pylist() == [
        {"source_record_id": "0", field: None},
        {"source_record_id": "1", field: None},
        {"source_record_id": "2", field: None},
        {"source_record_id": "3", field: "value"},
    ]

    null_where = {field: {"op": "is_null", "value": True}}
    non_null_where = {field: {"op": "is_null", "value": False}}

    null_rows = store.query(
        "hap1_precursors", select=select, joins=["context"], where=null_where, limit=None
    ).table.to_pylist()
    non_null_rows = store.query(
        "hap1_precursors", select=select, joins=["context"], where=non_null_where, limit=None
    ).table.to_pylist()

    assert [row["source_record_id"] for row in null_rows] == ["0", "1", "2"]
    assert all(row[field] is None for row in null_rows)
    assert non_null_rows == [{"source_record_id": "3", field: "value"}]

    # Disjoint and complete coverage across count and iter_query as well.
    assert store.count("hap1_precursors", joins=["context"], where=null_where) == 3
    assert store.count("hap1_precursors", joins=["context"], where=non_null_where) == 1
    iter_null = [
        row
        for batch in store.iter_query(
            "hap1_precursors", select=select, joins=["context"], where=null_where
        )
        for row in batch.table.to_pylist()
    ]
    iter_non_null = [
        row
        for batch in store.iter_query(
            "hap1_precursors", select=select, joins=["context"], where=non_null_where
        )
        for row in batch.table.to_pylist()
    ]
    assert iter_null == null_rows
    assert iter_non_null == non_null_rows

    # Recipes using the same optional-join is_null filters agree identically.
    for label, where, expected_ids in (
        ("null", null_where, ["hap1_precursors:0", "hap1_precursors:1", "hap1_precursors:2"]),
        ("non_null", non_null_where, ["hap1_precursors:3"]),
    ):
        recipe = {
            "schema_version": 1,
            "name": f"opt_join_{label}",
            "mapping_policy": "no_expansion",
            "sources": [
                {
                    "evidence_type": "hap1_precursors",
                    "row_id": "source_record_id",
                    "joins": ["context"],
                    "where": where,
                    "target": {"field": "source_record_id", "mode": "category"},
                    "grouping": {"fields": ["source_record_id"], "on_missing": "exclude"},
                }
            ],
        }
        out = tmp_path / f"recipe_{label}"
        store.materialize(recipe, out)
        accepted = pq.read_table(
            out / "sources" / "hap1_precursors" / "accepted.parquet"
        ).to_pylist()
        assert [row["candidate_id"] for row in accepted] == expected_ids


def test_constant_field_filters_validate_operands_consistently(tmp_path):
    """#1762: constant fields reject scalar 'in' and non-boolean 'is_null' on direct and related filters."""
    store = _store(
        tmp_path,
        {
            "external_reference_parent": [{"number": 1}],
            "external_quantity_measurement": [
                {"measurement_id": "m1", "result_id": "r1"},
            ],
            "external_reference_result_context": [
                {"result_id": "r1", "peptide_row_id": "p1"},
            ],
        },
    )
    name = "external_reference_parent"
    # Scalar 'in' must raise, not perform substring matching.
    with pytest.raises(EvidenceQueryError, match="requires a sequence"):
        store.count(name, where={"source_dataset": {"op": "in", "value": "prefixPXD057588suffix"}})
    with pytest.raises(EvidenceQueryError, match="requires a sequence"):
        store.query(
            name,
            select=["source_dataset"],
            where={"source_dataset": {"op": "in", "value": "prefixPXD057588suffix"}},
        )
    # Non-boolean 'is_null' must raise consistently.
    for bad in ("false", "true", 0, 1):
        with pytest.raises(EvidenceQueryError, match="requires a boolean"):
            store.count(name, where={"source_dataset": {"op": "is_null", "value": bad}})
    # None with eq/ne and unsupported constant operators must raise.
    with pytest.raises(EvidenceQueryError, match="is_null"):
        store.count(name, where={"source_dataset": None})
    with pytest.raises(EvidenceQueryError, match="Unsupported constant predicate"):
        store.count(name, where={"source_dataset": {"op": "lt", "value": "Z"}})

    # Exact matching for proper sequences, empty membership, and valid boolean is_null.
    assert store.count(name, where={"source_dataset": {"op": "in", "value": ["PXD057588"]}}) == 1
    assert store.count(name, where={"source_dataset": {"op": "in", "value": ["OTHER"]}}) == 0
    assert store.count(name, where={"source_dataset": {"op": "in", "value": []}}) == 0
    assert store.count(name, where={"source_dataset": {"op": "is_null", "value": False}}) == 1
    assert store.count(name, where={"source_dataset": {"op": "is_null", "value": True}}) == 0

    # Same validation and exact matching for related constant fields.
    rel = "reference_context.source_dataset"
    with pytest.raises(EvidenceQueryError, match="requires a sequence"):
        store.count(
            "external_quantity_measurement",
            joins=["reference_context"],
            where={rel: {"op": "in", "value": "prefixPXD057588suffix"}},
        )
    with pytest.raises(EvidenceQueryError, match="requires a boolean"):
        store.count(
            "external_quantity_measurement",
            joins=["reference_context"],
            where={rel: {"op": "is_null", "value": "false"}},
        )
    assert (
        store.count(
            "external_quantity_measurement",
            joins=["reference_context"],
            where={rel: {"op": "in", "value": ["PXD057588"]}},
        )
        == 1
    )
    assert (
        store.count(
            "external_quantity_measurement",
            joins=["reference_context"],
            where={rel: {"op": "in", "value": []}},
        )
        == 0
    )


@pytest.mark.parametrize("on_missing", ["exclude", "ambiguous"])
def test_recipe_treats_nan_as_missing_in_required_fields_and_grouping(tmp_path, on_missing):
    """#1761: floating NaN is missing in required_fields, grouping, and target while 0.0 is valid."""
    name = "mhc_reported_measurement"
    store = _store(
        tmp_path / "source",
        {
            name: [
                {
                    "measurement_id": "null_w",
                    "observation_id": "a",
                    "quantitative_value": 1.0,
                    "measurement_unit": "nM",
                    "measurement_inequality": "=",
                    "quantitative_status": "reported",
                    "weight": None,
                },
                {
                    "measurement_id": "nan_w",
                    "observation_id": "b",
                    "quantitative_value": 1.0,
                    "measurement_unit": "nM",
                    "measurement_inequality": "=",
                    "quantitative_status": "reported",
                    "weight": float("nan"),
                },
                {
                    "measurement_id": "zero_w",
                    "observation_id": "c",
                    "quantitative_value": 0.0,
                    "measurement_unit": "nM",
                    "measurement_inequality": "=",
                    "quantitative_status": "reported",
                    "weight": 0.0,
                },
                {
                    "measurement_id": "pos_w",
                    "observation_id": "d",
                    "quantitative_value": 2.5,
                    "measurement_unit": "nM",
                    "measurement_inequality": "=",
                    "quantitative_status": "reported",
                    "weight": 2.5,
                },
                {
                    "measurement_id": "nan_target",
                    "observation_id": "e",
                    "quantitative_value": float("nan"),
                    "measurement_unit": "nM",
                    "measurement_inequality": "=",
                    "quantitative_status": "reported",
                    "weight": 1.0,
                },
            ]
        },
    )
    source = {
        "evidence_type": name,
        "row_id": "measurement_id",
        "target": {
            "field": "quantitative_value",
            "mode": "numeric",
            "unit_field": "measurement_unit",
            "allowed_units": ["nM"],
            "inequality_field": "measurement_inequality",
            "allowed_inequalities": ["="],
            "status_field": "quantitative_status",
            "allowed_statuses": ["reported"],
        },
        "grouping": {"fields": ["native.weight"], "on_missing": on_missing},
    }
    if on_missing == "exclude":
        source["required_fields"] = ["native.weight"]
    recipe = {
        "schema_version": 1,
        "name": f"nan_policy_{on_missing}",
        "mapping_policy": "no_expansion",
        "sources": [source],
    }
    out = tmp_path / f"materialized_{on_missing}"
    store.materialize(recipe, out)
    report = verify_recipe_package(out)["coverage"][name]
    base = out / "sources" / name
    accepted = pq.read_table(base / "accepted.parquet").to_pylist()
    lineage = {
        row["candidate_id"]: row for row in pq.read_table(base / "lineage.parquet").to_pylist()
    }

    # Finite 0.0 and 2.5 are accepted with distinct resolved source_group IDs.
    assert [row["candidate_id"] for row in accepted] == [f"{name}:zero_w", f"{name}:pos_w"]
    assert lineage[f"{name}:zero_w"]["split_status"] == "source_group"
    assert lineage[f"{name}:pos_w"]["split_status"] == "source_group"
    assert lineage[f"{name}:zero_w"]["split_group_id"] != lineage[f"{name}:pos_w"]["split_group_id"]

    # Both None and NaN fail grouping (and required_fields under exclude) as unresolved.
    for mid in ("null_w", "nan_w"):
        cid = f"{name}:{mid}"
        assert lineage[cid]["split_status"] == "unresolved"
        assert lineage[cid]["split_group_id"] is None

    if on_missing == "exclude":
        assert (report["n_accepted"], report["n_excluded"], report["n_ambiguous"]) == (2, 2, 1)
        excluded = {
            row["candidate_id"]: row["reason_codes"]
            for row in pq.read_table(base / "excluded.parquet").to_pylist()
        }
        assert excluded == {
            f"{name}:null_w": ["missing_required:native.weight", "split_group_unresolved"],
            f"{name}:nan_w": ["missing_required:native.weight", "split_group_unresolved"],
        }
        ambiguous = pq.read_table(base / "ambiguous.parquet").to_pylist()
        assert [(r["candidate_id"], r["reason_codes"]) for r in ambiguous] == [
            (f"{name}:nan_target", ["missing_target"])
        ]
    else:
        assert (report["n_accepted"], report["n_excluded"], report["n_ambiguous"]) == (2, 0, 3)
        ambiguous = {
            row["candidate_id"]: row["reason_codes"]
            for row in pq.read_table(base / "ambiguous.parquet").to_pylist()
        }
        assert ambiguous == {
            f"{name}:null_w": ["split_group_unresolved"],
            f"{name}:nan_w": ["split_group_unresolved"],
            f"{name}:nan_target": ["missing_target"],
        }
