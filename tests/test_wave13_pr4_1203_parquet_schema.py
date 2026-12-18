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

"""Wave 13 PR 4 regression tests for #1203: unified Parquet field names, nullable types, and role boundaries."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from hitlist.line_expression import resolve_expression_parent_profile_key
from hitlist.model_training import prepare_affinity_training_data, prepare_stability_training_data
from hitlist.parquet_io import atomic_write_parquet
from hitlist.quantitative_ms import (
    _apply_partial_pathway_defaults,
    empty_quantitative_ms_frame,
    validate_quantitative_ms_frame,
)
from hitlist.schema_conventions import (
    ASSAY_DESCRIPTOR_KEY_COLUMNS,
    COLUMN_SYNONYM_MAP,
    NATIVE_TO_UNIFIED_QUANTITATIVE_RENAME_MAP,
    NULLABLE_BOOLEAN_TRAINING_COLUMNS,
    PARQUET_SCHEMA_DICTIONARY_VERSION,
    STRUCTURAL_CRYSTAL_CONDITION_COLUMNS,
    assert_no_structural_conditions_in_assay_projection,
    build_assay_descriptor_lookup,
    coalesce_verified_alias_pair,
    coerce_nullable_boolean_series,
    compute_derived_response_frequency_pct,
    join_assay_descriptor_lookup,
    load_parquet_schema_dictionary,
    normalize_assay_frame,
    project_native_quantitative_frame,
    read_parquet_with_aliases,
    validate_parquet_schema_dictionary,
)
from hitlist.training_corpus import (
    _enrich_quantitative_ms_expression_anchors,
    _harmonize_binding_like_frame,
    _harmonize_processing_assays_frame,
    _harmonize_quantitative_ms_frame,
)

# ---------------------------------------------------------------------------
# 1. Versioned Parquet schema dictionary & #1191/#1192/#1196 boundaries
# ---------------------------------------------------------------------------


def test_1203_versioned_parquet_schema_dictionary_and_boundaries():
    dictionary = load_parquet_schema_dictionary()
    assert dictionary["schema_dictionary_version"] == PARQUET_SCHEMA_DICTIONARY_VERSION

    # Explicit boundaries from #1191, #1192, #1196 must be present.
    assert set(dictionary["boundaries"]) >= {
        "assay_context_1191",
        "confidence_1192",
        "numeric_provenance_1196",
    }
    assert "raw_caches" in dictionary["views"]
    assert "exported_training_corpus" in dictionary["views"]

    fields = dictionary["fields"]
    for bool_col in NULLABLE_BOOLEAN_TRAINING_COLUMNS:
        assert fields[bool_col]["arrow_type"] == "bool"
        assert fields[bool_col]["nullable"] is True

    # Distinct-role guardrails: dataset-local sample_id != canonical FK ms_sample_id.
    assert "ms_sample_id" in fields["sample_id"]["distinct_from"]
    assert "sample_id" in fields["ms_sample_id"]["distinct_from"]
    assert "sample_id" not in COLUMN_SYNONYM_MAP
    assert "ms_sample_id" not in COLUMN_SYNONYM_MAP
    assert "source_organism" in fields["processing_species"]["distinct_from"]

    # Validator rejects conflicting alias vs distinct_from or duplicate alias ownership.
    bad_dict = copy.deepcopy(dictionary)
    bad_dict["fields"]["ms_sample_id"]["read_aliases"] = ["sample_id"]
    with pytest.raises(ValueError, match="both read_aliases and distinct_from"):
        validate_parquet_schema_dictionary(bad_dict)

    bad_dup = copy.deepcopy(dictionary)
    bad_dup["fields"]["measurement_raw"]["read_aliases"].append("quant_value")
    with pytest.raises(ValueError, match="claimed by both"):
        validate_parquet_schema_dictionary(bad_dup)


# ---------------------------------------------------------------------------
# 2. Nullable Arrow Boolean across mixed, all-null, and empty partitions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_name,pinned_vals,wt_vals",
    [
        ("mixed", [True, False, pd.NA], [False, True, None]),
        ("all_null", [pd.NA, None], ["", "nan"]),
        ("empty", [], []),
    ],
)
def test_1203_nullable_boolean_parquet_roundtrip_across_partitions(
    tmp_path: Path, case_name: str, pinned_vals: list[object], wt_vals: list[object]
):
    n = len(pinned_vals)
    base = pd.DataFrame(
        {
            "peptide": ["SIINFEKL"] * n,
            "allele": ["HLA-A*02:01"] * n,
            "mhc_restriction": ["HLA-A*02:01"] * n,
            "assay_preparation": ["purified"] * n,
            "pmid": pd.Series([12345678] * n, dtype="Int64"),
            "measurement_value": pd.Series([10.0] * n, dtype="float64"),
            "measurement_unit": ["nM"] * n,
            "measurement_kind": ["ic50"] * n,
            "measurement_inequality": ["="] * n,
            "raw_measurement_unit": ["nM"] * n,
            "pinned_source_verified": pd.Series(pinned_vals, dtype="object"),
            "wildtype_base_allele_pmhc_in_iedb": pd.Series(wt_vals, dtype="object"),
        }
    )

    for pathway, fname in (
        ("purified_mhc_binding", f"binding_affinity_{case_name}.parquet"),
        ("purified_mhc_stability", f"pmhc_stability_{case_name}.parquet"),
    ):
        harm = _harmonize_binding_like_frame(base, pathway)
        out_path = tmp_path / fname
        atomic_write_parquet(harm, out_path)

        schema = pq.read_schema(out_path)
        for col in NULLABLE_BOOLEAN_TRAINING_COLUMNS:
            field = schema.field(col)
            assert pa.types.is_boolean(field.type), f"{fname}.{col} got {field.type}"
            assert field.nullable is True

        reloaded = pd.read_parquet(out_path)
        assert len(reloaded) == n
        if case_name == "mixed":
            assert reloaded["pinned_source_verified"].iloc[0] == True  # noqa: E712
            assert reloaded["pinned_source_verified"].iloc[1] == False  # noqa: E712
            assert pd.isna(reloaded["pinned_source_verified"].iloc[2])
            assert reloaded["wildtype_base_allele_pmhc_in_iedb"].iloc[1] == True  # noqa: E712
            assert pd.isna(reloaded["wildtype_base_allele_pmhc_in_iedb"].iloc[2])
        elif case_name == "all_null":
            assert reloaded["pinned_source_verified"].isna().all()
            assert reloaded["wildtype_base_allele_pmhc_in_iedb"].isna().all()


def test_1203_model_training_emits_singular_raw_unit_and_nullable_booleans(tmp_path: Path):
    binding_df = pd.DataFrame(
        [
            {
                "evidence_kind": "binding",
                "peptide": "SIINFEKL",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_class": "I",
                "assay_method": "purified MHC/direct/fluorescence",
                "response_measured": "half maximal inhibitory concentration (IC50)",
                "qualitative_measurement": "Positive",
                "quantitative_value": 15.0,
                "quantitative_measurement": "15",
                "measurement_units": "nM",
                "measurement_inequality": "=",
                "pmid": 12345678,
                "assay_iri": "http://www.iedb.org/assay/1",
                "reference_iri": "http://www.iedb.org/reference/1",
                "source_dataset": "iedb",
            },
            {
                "evidence_kind": "binding",
                "peptide": "GILGFVFTL",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_class": "I",
                "assay_method": "purified MHC/direct/fluorescence",
                "response_measured": "half life",
                "qualitative_measurement": "Positive",
                "quantitative_value": 120.0,
                "quantitative_measurement": "120",
                "measurement_units": "min",
                "measurement_inequality": "=",
                "pmid": 12345678,
                "assay_iri": "http://www.iedb.org/assay/2",
                "reference_iri": "http://www.iedb.org/reference/1",
                "source_dataset": "netmhcstabpan",
                "pinned_source_verified": True,
                "wildtype_base_allele_pmhc_in_iedb": False,
            },
        ]
    )

    aff = prepare_affinity_training_data(binding_df, include_excluded=False).accepted
    stab = prepare_stability_training_data(binding_df, include_excluded=False).accepted

    assert "raw_measurement_unit" in aff.columns
    assert "raw_measurement_units" not in aff.columns
    assert "raw_measurement_unit" in stab.columns
    assert "raw_measurement_units" not in stab.columns

    for name, frame in (("aff", aff), ("stab", stab)):
        p = tmp_path / f"{name}.parquet"
        atomic_write_parquet(frame, p)
        schema = pq.read_schema(p)
        for col in NULLABLE_BOOLEAN_TRAINING_COLUMNS:
            assert pa.types.is_boolean(schema.field(col).type), f"{name}.{col}"

    # Legacy readers requesting raw_measurement_units via read_parquet_with_aliases still work.
    aff_p = tmp_path / "aff.parquet"
    legacy_read = read_parquet_with_aliases(aff_p, columns=["peptide", "raw_measurement_units"])
    assert legacy_read["raw_measurement_units"].tolist() == ["nM"]

    # Invalid boolean token rejected explicitly.
    with pytest.raises(ValueError, match="nullable boolean"):
        coerce_nullable_boolean_series(pd.Series(["maybe"]))


# ---------------------------------------------------------------------------
# 3. Single explicit native -> shared quantitative rename map (#1203 comment 4)
# ---------------------------------------------------------------------------


def test_1203_single_explicit_quantitative_rename_map_and_semantic_fixtures(tmp_path: Path):
    assert dict(NATIVE_TO_UNIFIED_QUANTITATIVE_RENAME_MAP["processing_assays"]) == {
        "quant_value": "measurement_value",
        "quant_raw": "measurement_raw",
        "endpoint": "measurement_kind",
        "quant_unit": "measurement_unit",
        "qualifier": "measurement_inequality",
    }
    assert dict(NATIVE_TO_UNIFIED_QUANTITATIVE_RENAME_MAP["quantitative_ms"]) == {
        "quantitative_value": "measurement_value",
        "quantitative_raw": "measurement_raw",
        "quantity_kind": "measurement_kind",
    }

    # Processing assays fixture including:
    # - distinct processing_species (organism_name) vs source_organism (viral peptide)
    # - null position preservation in quant_value / measurement_value
    # - semantic fixture #1560 (misleading source endpoint name preserved verbatim in raw/locator)
    # - semantic fixture #1561 (filtered ordinal rank kept distinct from continuous measurement)
    pa_native = pd.DataFrame(
        [
            {
                "assay_record_id": "pa:rec1",
                "dataset_id": "peters_2003_tap_affinity",
                "pmid": 12902473,
                "source_locator": "sheet=S1;row=10",
                "peptide": "SIINFEKL",
                "organism_name": "Homo sapiens",
                "source_organism": "Human immunodeficiency virus 1",
                "mhc_allele_set": "",
                "quant_value": 42.5,
                "quant_raw": "42.50",
                "endpoint": "tap_ic50",
                "quant_unit": "nM",
                "qualifier": "=",
                "value_status": "observed",
                "lod_value": np.nan,
                "lloq_value": np.nan,
            },
            {
                "assay_record_id": "pa:rec2_1560_1561",
                "dataset_id": "ordinal_fixture",
                "pmid": 99990001,
                "source_locator": "sheet=S2;row=22;ordinal_rank=top_5",
                "peptide": "GILGFVFTL",
                "organism_name": "Homo sapiens",
                "source_organism": "Influenza A virus",
                "mhc_allele_set": "HLA-A*02:01",
                "quant_value": np.nan,
                "quant_raw": "rank_3_of_5",
                "endpoint": "other",
                "quant_unit": "rank",
                "qualifier": "",
                "value_status": "missing",
                "lod_value": np.nan,
                "lloq_value": np.nan,
            },
        ]
    )

    pa_proj = _harmonize_processing_assays_frame(pa_native)
    pa_pq = tmp_path / "processing_assays.parquet"
    atomic_write_parquet(pa_proj, pa_pq)
    pa_rt = pd.read_parquet(pa_pq)

    assert pa_rt["assay_record_id"].tolist() == pa_native["assay_record_id"].tolist()
    assert pa_rt["source_locator"].tolist() == pa_native["source_locator"].tolist()
    assert pa_rt["measurement_value"].isna().tolist() == [False, True]
    assert pa_rt["measurement_value"].iloc[0] == 42.5
    assert pa_rt["measurement_raw"].tolist() == ["42.50", "rank_3_of_5"]
    assert pa_rt["measurement_kind"].tolist() == ["tap_ic50", "other"]
    assert pa_rt["measurement_unit"].tolist() == ["nM", "rank"]
    assert pa_rt["measurement_inequality"].tolist() == ["=", ""]
    assert "organism_name" not in pa_rt.columns
    assert pa_rt["processing_species"].tolist() == ["Homo sapiens", "Homo sapiens"]
    assert pa_rt["source_organism"].tolist() == [
        "Human immunodeficiency virus 1",
        "Influenza A virus",
    ]
    # Read alias for organism_name on processing_assays still resolves to processing_species.
    pa_alias = read_parquet_with_aliases(
        pa_pq,
        columns=["assay_record_id", "organism_name", "source_organism", "quant_value"],
        table_name="processing_assays",
    )
    assert pa_alias["organism_name"].tolist() == ["Homo sapiens", "Homo sapiens"]
    assert pa_alias["source_organism"].tolist() == [
        "Human immunodeficiency virus 1",
        "Influenza A virus",
    ]
    assert pa_alias["quant_value"].isna().tolist() == [False, True]

    # Quantitative MS projection preserves dataset-local sample_id distinct from ms_sample_id.
    qms_native = pd.DataFrame(
        [
            {
                "measurement_id": "qms:rec1",
                "dataset_id": "shapiro_2025_hap1",
                "pmid": 40113210,
                "source_locator": "sheet=mmc5;row=7",
                "sample_id": "shapiro:HAP1_WT_rep1",
                "ms_sample_id": "pmid40113210:I:HAP1_WT",
                "peptide": "SIINFEKL",
                "mhc_allele_set": "HLA-A*02:01",
                "quantitative_value": 12345.0,
                "quantitative_raw": "1.2345e4",
                "quantity_kind": "intensity",
                "measurement_unit": "arbitrary_intensity",
                "value_status": "observed",
                "quantification_level": "peptide",
                "lod_value": np.nan,
                "lloq_value": np.nan,
            }
        ]
    )
    qms_proj = _harmonize_quantitative_ms_frame(qms_native)
    assert qms_proj["measurement_value"].iloc[0] == 12345.0
    assert qms_proj["measurement_raw"].iloc[0] == "1.2345e4"
    assert qms_proj["measurement_kind"].iloc[0] == "intensity"
    assert qms_proj["sample_id"].iloc[0] == "shapiro:HAP1_WT_rep1"
    assert qms_proj["ms_sample_id"].iloc[0] == "pmid40113210:I:HAP1_WT"
    assert qms_proj["sample_id"].iloc[0] != qms_proj["ms_sample_id"].iloc[0]

    # Conflict between native and unified column raises ValueError.
    conflicting = pa_native.copy()
    conflicting["measurement_raw"] = ["WRONG", "rank_3_of_5"]
    with pytest.raises(ValueError, match="Conflicting"):
        project_native_quantitative_frame(conflicting, "processing_assays", strict=True)


# ---------------------------------------------------------------------------
# 4. arm_id/condition_id & control_arm_id/control_condition_id agreement (#1203 comment 5)
# ---------------------------------------------------------------------------


def _minimal_valid_qms_row(**overrides: object) -> pd.DataFrame:
    df = empty_quantitative_ms_frame()
    row = dict.fromkeys(df.columns, "")
    row.update(
        {
            "measurement_id": "qms:test:1",
            "dataset_id": "shapiro_2025_hap1",
            "pmid": 40113210,
            "peptide": "SIINFEKL",
            "mhc_class": "I",
            "mhc_allele_set": "HLA-A*02:01",
            "quantity_kind": "intensity",
            "quantitative_value": 100.0,
            "quantitative_raw": "100",
            "value_status": "observed",
            "measurement_unit": "arbitrary_intensity",
            "quantity_scale": "raw",
            "eligibility_status": "admitted",
            "processing_pathway": "endogenous_whole_cell",
            "included_processing_stages": "",
            "excluded_processing_stages": "",
            "active_machinery": "",
            "absent_machinery": "",
            "mhc_construct": "native_endogenous",
            "extraction_method": "whole_cell_ip",
            "perturbation_mode": "knockout",
            "acquisition_mode": "DDA",
            "ms1_resolution_tier": "high_res",
            "ms_id_evidence": "msms",
            "lod_basis": "not_applicable",
            "lod_value": np.nan,
            "lloq_value": np.nan,
            "inhibitor_concentration_um": np.nan,
            "log2_fold_change": np.nan,
            "adj_pvalue": np.nan,
            "quantification_level": "peptide",
            "is_imputed": False,
            "is_match_between_runs": False,
            "n_supporting_psms": 3,
            "identification_qvalue": 0.001,
            "retention_time_min": 25.0,
            "ion_mobility_inv_k0": np.nan,
            "alkylation_state": "unknown",
            "fdr_tier": "unknown",
            "ion_mobility_mode": "unknown",
            "quant_metric": "ms1_intensity",
            "quant_evidence_type": "msms_direct",
            "arm_id": "erap1_ko",
            "condition_id": "erap1_ko",
            "control_arm_id": "wt_ctrl",
            "control_condition_id": "wt_ctrl",
        }
    )
    row.update(overrides)
    out = pd.DataFrame([row])
    for col in ("is_imputed", "is_match_between_runs"):
        out[col] = out[col].astype("boolean")
    for col in ("pmid", "n_supporting_psms"):
        out[col] = out[col].astype("Int64")
    return out


def test_1203_arm_and_control_id_agreement_and_mismatch_rejection():
    # Matching pair validates cleanly.
    ok_df = _minimal_valid_qms_row()
    validate_quantitative_ms_frame(ok_df)

    # Bidirectional coalescing fills blank condition_id from arm_id and vice versa.
    one_sided = _minimal_valid_qms_row(
        arm_id="erap1_ko", condition_id="", control_arm_id="", control_condition_id="wt_ctrl"
    )
    _apply_partial_pathway_defaults(one_sided)
    assert one_sided["arm_id"].iloc[0] == "erap1_ko"
    assert one_sided["condition_id"].iloc[0] == "erap1_ko"
    assert one_sided["control_arm_id"].iloc[0] == "wt_ctrl"
    assert one_sided["control_condition_id"].iloc[0] == "wt_ctrl"

    # Mismatched non-empty arm_id vs condition_id MUST fail.
    bad_arm = _minimal_valid_qms_row(arm_id="erap1_ko", condition_id="erap2_ko")
    with pytest.raises(
        ValueError, match="Conflicting non-empty values between 'arm_id' and alias 'condition_id'"
    ):
        validate_quantitative_ms_frame(bad_arm)
    with pytest.raises(
        ValueError, match="Conflicting non-empty values between 'arm_id' and alias 'condition_id'"
    ):
        _apply_partial_pathway_defaults(bad_arm.copy())

    # Mismatched non-empty control_arm_id vs control_condition_id MUST fail.
    bad_ctrl = _minimal_valid_qms_row(control_arm_id="wt_ctrl", control_condition_id="dmso_ctrl")
    with pytest.raises(
        ValueError,
        match="Conflicting non-empty values between 'control_arm_id' and alias 'control_condition_id'",
    ):
        validate_quantitative_ms_frame(bad_ctrl)

    # Self-control via condition_id / control_arm_id MUST fail.
    self_ctrl = _minimal_valid_qms_row(
        arm_id="", condition_id="erap1_ko", control_arm_id="erap1_ko", control_condition_id=""
    )
    with pytest.raises(ValueError, match="control_arm_id equal to arm_id"):
        validate_quantitative_ms_frame(self_ctrl)


# ---------------------------------------------------------------------------
# 5. expression_parent_key alias resolution & expression_tier equality (#1203 comment 6)
# ---------------------------------------------------------------------------


def test_1203_expression_parent_key_alias_resolution_and_tier_agreement():
    profiles = {
        ("RAJI", "depmap_rna"),
        ("SAOS2", "depmap_rna"),
        ("HCT116", "depmap_rna"),
        ("SCABER", "depmap_rna"),
        ("HeLa", "depmap_rna"),
    }
    assert resolve_expression_parent_profile_key(
        "Raji", "depmap_rna", available_profiles=profiles
    ) == (
        "RAJI",
        "depmap_rna",
    )
    assert resolve_expression_parent_profile_key(
        "SaOS-2", "depmap_rna", available_profiles=profiles
    ) == ("SAOS2", "depmap_rna")
    assert resolve_expression_parent_profile_key(
        "HCT 116", "depmap_rna", available_profiles=profiles
    ) == ("HCT116", "depmap_rna")
    assert resolve_expression_parent_profile_key(
        "SCaBER", "depmap_rna", available_profiles=profiles
    ) == ("SCABER", "depmap_rna")
    assert (
        resolve_expression_parent_profile_key("", "depmap_rna", available_profiles=profiles) is None
    )
    assert (
        resolve_expression_parent_profile_key(
            "NONEXISTENT_LINE", "depmap_rna", available_profiles=profiles
        )
        is None
    )

    # Ambiguous alias MUST be rejected.
    ambig_anchors = [
        {
            "name": "LineA",
            "aliases": ["shared_alias"],
            "expression_key": "LINEA",
            "expression_backend": "depmap_rna",
        },
        {
            "name": "LineB",
            "aliases": ["shared_alias"],
            "expression_key": "LINEB",
            "expression_backend": "depmap_rna",
        },
    ]
    with pytest.raises(ValueError, match="Ambiguous expression_parent_key"):
        resolve_expression_parent_profile_key(
            "shared_alias",
            "depmap_rna",
            available_profiles={("LINEA", "depmap_rna"), ("LINEB", "depmap_rna")},
            anchors=ambig_anchors,
        )

    # Legacy expression_tier accepted when matching expression_match_tier, rejected on mismatch.
    good_samples = pd.DataFrame(
        {
            "sample_id": ["s1"],
            "line_key": ["RAJI"],
            "expression_match_tier": [2],
            "expression_tier": [2],
            "expression_backend": ["depmap_rna"],
            "expression_parent_key": ["Raji"],
        }
    )
    qms_in = pd.DataFrame({"ms_sample_id": ["s1"], "cell_line_name": ["Raji-KO"]})
    enriched = _enrich_quantitative_ms_expression_anchors(
        qms_in, samples_df=good_samples, available_profiles=profiles
    )
    assert int(enriched["expression_match_tier"].iloc[0]) == 2
    assert enriched["line_key"].iloc[0] == "RAJI"
    assert enriched["expression_parent_key"].iloc[0] == "Raji"

    bad_samples = good_samples.copy()
    bad_samples["expression_tier"] = [3]
    with pytest.raises(ValueError, match="expression_match_tier"):
        _enrich_quantitative_ms_expression_anchors(
            qms_in, samples_df=bad_samples, available_profiles=profiles
        )
    with pytest.raises(ValueError, match="expression_match_tier"):
        normalize_assay_frame(bad_samples, validate_alias_agreement=True)


# ---------------------------------------------------------------------------
# 6. Counterexamples: structural 6DKP/6D78, 3-field lookup (#1436), response_freq (#1452)
# ---------------------------------------------------------------------------


def test_1203_structural_pdb_6dkp_6d78_counterexample_not_copied_to_assays(tmp_path: Path):
    pdb_df = pd.DataFrame(
        [
            {
                "pdb_id": "6DKP",
                "growth_temperature_k": 298.0,
                "diffraction_temperature_k": 100.0,
                "crystal_growth_ph": 8.0,
            },
            {
                "pdb_id": "6D78",
                "growth_temperature_k": 298.0,
                "diffraction_temperature_k": 100.0,
                "crystal_growth_ph": 7.5,
            },
        ]
    )
    pdb_pq = tmp_path / "pdb_conditions.parquet"
    atomic_write_parquet(pdb_df, pdb_pq)
    rt = pd.read_parquet(pdb_pq)

    # Values round-trip as float64 without integer coercion.
    for col in STRUCTURAL_CRYSTAL_CONDITION_COLUMNS:
        assert pd.api.types.is_float_dtype(rt[col].dtype)
    assert rt["growth_temperature_k"].tolist() == [298.0, 298.0]
    assert rt["diffraction_temperature_k"].tolist() == [100.0, 100.0]
    assert rt["crystal_growth_ph"].tolist() == [8.0, 7.5]

    # Copying any structural crystallization column into binding/stability MUST fail.
    leaked_assay = pd.DataFrame(
        {
            "peptide": ["SIINFEKL"],
            "allele": ["HLA-A*02:01"],
            "assay_preparation": ["purified"],
            "measurement_value": [10.0],
            "growth_temperature_k": [298.0],
        }
    )
    with pytest.raises(ValueError, match="structural crystallization"):
        assert_no_structural_conditions_in_assay_projection(leaked_assay)
    with pytest.raises(ValueError, match="structural crystallization"):
        _harmonize_binding_like_frame(leaked_assay, "purified_mhc_binding")


def test_1203_three_field_assay_descriptor_lookup_excludes_units_and_keeps_legacy_rows():
    # Counterexample #1436: same ontology code with different method/response text,
    # plus same descriptor with different measurement_unit (units stay outside key!).
    modal_a = pd.DataFrame(
        [
            {
                "assay_method": "purified MHC/competitive/fluorescence",
                "response_measured": "half maximal inhibitory concentration (IC50)",
                "assay_ontology_code": "OBI:0001999",
                "measurement_unit": "nM",
            },
            {
                "assay_method": "purified MHC/competitive/fluorescence",
                "response_measured": "half maximal inhibitory concentration (IC50)",
                "assay_ontology_code": "OBI:0001999",
                "measurement_unit": "uM",
            },
            {
                "assay_method": "cellular MHC/competitive/fluorescence",
                "response_measured": "half maximal inhibitory concentration (IC50)",
                "assay_ontology_code": "OBI:0001999",
                "measurement_unit": "nM",
            },
        ]
    )
    lookup = build_assay_descriptor_lookup([modal_a], version="v1")
    assert len(lookup) == 2
    assert list(lookup.columns) == ["assay_descriptor_id", *ASSAY_DESCRIPTOR_KEY_COLUMNS]
    assert "measurement_unit" not in lookup.columns

    # Include an unmatched legacy row with missing ontology code.
    test_frame = pd.concat(
        [
            modal_a,
            pd.DataFrame(
                [
                    {
                        "assay_method": "legacy manual binding assay",
                        "response_measured": "qualitative binding",
                        "assay_ontology_code": "",
                        "measurement_unit": "",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    joined = join_assay_descriptor_lookup(test_frame, lookup)
    assert len(joined) == len(test_frame)
    assert joined["assay_method"].tolist() == test_frame["assay_method"].tolist()
    assert joined["response_measured"].tolist() == test_frame["response_measured"].tolist()
    assert joined["assay_ontology_code"].tolist() == test_frame["assay_ontology_code"].tolist()
    assert joined["measurement_unit"].tolist() == test_frame["measurement_unit"].tolist()
    # Same 3-field triple with nM vs uM gets the exact same descriptor ID.
    assert joined["assay_descriptor_id"].iloc[0] == joined["assay_descriptor_id"].iloc[1]
    assert joined["assay_descriptor_id"].iloc[0] != joined["assay_descriptor_id"].iloc[2]
    # Unmatched legacy row keeps <NA> descriptor ID without being dropped.
    assert pd.isna(joined["assay_descriptor_id"].iloc[3])


def test_1203_reported_response_frequency_vs_subject_counts_and_zero_vs_blank(tmp_path: Path):
    df = pd.DataFrame(
        {
            "peptide": ["PEP1", "PEP2", "PEP3", "PEP4"],
            "response_frequency_pct": [0.0, np.nan, 50.0, 25.0],
            "n_subjects_tested": [10, 10, 10, 0],
            "n_subjects_responded": [0, 3, 5, 0],
            "n_subjects_positive": [0, 3, 4, 0],
        }
    )
    p = tmp_path / "ligand_freq.parquet"
    atomic_write_parquet(df, p)

    # Read alias maps response_frequency_pct -> reported_response_frequency_pct cleanly.
    reloaded = read_parquet_with_aliases(
        p,
        columns=[
            "peptide",
            "reported_response_frequency_pct",
            "n_subjects_tested",
            "n_subjects_responded",
            "n_subjects_positive",
        ],
    )
    # Reported 0.0 and blank NaN round-trip strictly separately!
    assert reloaded["reported_response_frequency_pct"].iloc[0] == 0.0
    assert pd.isna(reloaded["reported_response_frequency_pct"].iloc[1])
    assert reloaded["reported_response_frequency_pct"].iloc[2] == 50.0
    # Source-scoped subject count columns stay separate and untouched.
    assert reloaded["n_subjects_responded"].tolist() == [0, 3, 5, 0]
    assert reloaded["n_subjects_positive"].tolist() == [0, 3, 4, 0]

    # Derived percentage is on-demand only and requires positive denominator.
    derived = compute_derived_response_frequency_pct(
        reloaded["n_subjects_positive"], reloaded["n_subjects_tested"]
    )
    assert derived.iloc[0] == 0.0
    assert derived.iloc[1] == 30.0
    assert derived.iloc[2] == 40.0
    assert pd.isna(derived.iloc[3])

    # Coalesce helper validates reported_response_frequency_pct vs response_frequency_pct.
    norm = normalize_assay_frame(df, validate_alias_agreement=True)
    assert "reported_response_frequency_pct" in norm.columns
    assert "response_frequency_pct" not in norm.columns
    assert norm["reported_response_frequency_pct"].iloc[0] == 0.0
    assert pd.isna(norm["reported_response_frequency_pct"].iloc[1])

    conflict = pd.DataFrame(
        {
            "reported_response_frequency_pct": [10.0],
            "response_frequency_pct": [20.0],
        }
    )
    with pytest.raises(ValueError, match="Conflicting non-null values"):
        coalesce_verified_alias_pair(
            conflict,
            "reported_response_frequency_pct",
            "response_frequency_pct",
            strict=True,
            numeric=True,
        )


# ---------------------------------------------------------------------------
# 7. verify_training_corpus() end-to-end #1203 schema & parent-alias enforcement
# ---------------------------------------------------------------------------


def test_1203_verify_training_corpus_enforces_bool_types_aliases_and_parent_keys(tmp_path: Path):
    import hashlib
    import json

    from hitlist.training_corpus import export_training_corpus, verify_training_corpus
    from tests.test_training_corpus import _write_synthetic_bundle

    bundle_dir, pa_path, qms_path = _write_synthetic_bundle(tmp_path)
    pd.DataFrame(
        [
            {"line_key": "A375", "backend": "depmap_rna", "gene_name": "TP53", "tpm": 12.0},
            {"line_key": "HAP1", "backend": "depmap_rna", "gene_name": "TP53", "tpm": 15.0},
            {"line_key": "RAJI", "backend": "depmap_rna", "gene_name": "TP53", "tpm": 18.0},
        ]
    ).to_parquet(bundle_dir / "line_expression.parquet", index=False)
    out_dir = tmp_path / "corpus"
    export_training_corpus(
        output_dir=out_dir,
        bundle_dir=bundle_dir,
        processing_assays_file=pa_path,
        quantitative_ms_file=qms_path,
        include_expression=True,
    )
    receipt = verify_training_corpus(out_dir)
    assert receipt["verified"] is True

    # Confirm binding_affinity and pmhc_stability both carry Arrow nullable bools
    # and singular raw_measurement_unit (no raw_measurement_units duplicate).
    for fact in ("binding_affinity.parquet", "pmhc_stability.parquet"):
        schema = pq.read_schema(out_dir / fact)
        for col in NULLABLE_BOOLEAN_TRAINING_COLUMNS:
            assert pa.types.is_boolean(schema.field(col).type), f"{fact}.{col}"
        assert "raw_measurement_unit" in schema.names
        assert "raw_measurement_units" not in schema.names

    # Confirm processing_assays exports processing_species without duplicating organism_name.
    pa_schema = pq.read_schema(out_dir / "processing_assays.parquet")
    assert "processing_species" in pa_schema.names
    assert "organism_name" not in pa_schema.names

    def _rewrite_and_update_manifest(fname: str, df: pd.DataFrame) -> None:
        fpath = out_dir / fname
        df.to_parquet(fpath, index=False)
        mf_path = out_dir / "manifest.json"
        mf = json.loads(mf_path.read_text())
        raw_bytes = fpath.read_bytes()
        mf["files"][fname]["sha256"] = hashlib.sha256(raw_bytes).hexdigest()
        mf["files"][fname]["size_bytes"] = len(raw_bytes)
        mf["files"][fname]["n_rows"] = len(df)
        mf["files"][fname]["columns"] = list(df.columns)
        mf_path.write_text(json.dumps(mf, indent=2) + "\n")

    # 1. Corrupting pinned_source_verified to Arrow string MUST fail verify_training_corpus().
    aff_orig = pd.read_parquet(out_dir / "binding_affinity.parquet")
    aff_bad_bool = aff_orig.copy()
    aff_bad_bool["pinned_source_verified"] = pd.Series("", index=aff_bad_bool.index, dtype="string")
    _rewrite_and_update_manifest("binding_affinity.parquet", aff_bad_bool)
    with pytest.raises(ValueError, match="nullable Arrow boolean type"):
        verify_training_corpus(out_dir)
    _rewrite_and_update_manifest("binding_affinity.parquet", aff_orig)

    # 2. Leaking structural growth_temperature_k into binding_affinity MUST fail.
    aff_leaked = aff_orig.copy()
    aff_leaked["growth_temperature_k"] = 298.0
    _rewrite_and_update_manifest("binding_affinity.parquet", aff_leaked)
    with pytest.raises(ValueError, match="structural crystallization"):
        verify_training_corpus(out_dir)
    _rewrite_and_update_manifest("binding_affinity.parquet", aff_orig)

    # 3. Parent alias Raji -> RAJI in samples.parquet passes when RAJI is indexed,
    #    while an unindexed orphan expression_parent_key fails verify_training_corpus().
    samp_orig = pd.read_parquet(out_dir / "samples.parquet")
    samp_raji = samp_orig.copy()
    if "expression_backend" not in samp_raji.columns:
        samp_raji["expression_backend"] = pd.Series("none", index=samp_raji.index, dtype="string")
        samp_raji.loc[
            samp_raji["line_key"].astype("string").fillna("").ne(""), "expression_backend"
        ] = "depmap_rna"
    samp_raji.loc[samp_raji.index[0], "line_key"] = "RAJI"
    samp_raji.loc[samp_raji.index[0], "expression_backend"] = "depmap_rna"
    samp_raji.loc[samp_raji.index[0], "expression_parent_key"] = "Raji"
    _rewrite_and_update_manifest("samples.parquet", samp_raji)
    assert verify_training_corpus(out_dir)["verified"] is True

    samp_orphan = samp_raji.copy()
    samp_orphan.loc[samp_orphan.index[0], "expression_parent_key"] = "ORPHAN_UNKNOWN_LINE"
    _rewrite_and_update_manifest("samples.parquet", samp_orphan)
    with pytest.raises(ValueError, match="unindexed expression_parent_key"):
        verify_training_corpus(out_dir)
