"""Synthetic round trips for the export and verification boundary."""

import json

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from hitlist.training_export import (
    _dict_to_observations_table,
    _file_digest,
    export_training_export,
    verify_training_export,
)


def export(tmp_path, name, rows, *, group_size=None):
    src = tmp_path / "source"
    src.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(src / f"{name}.parquet", index=False, row_group_size=group_size)
    out = tmp_path / "out"
    export_training_export(out, corpus_dir=src, raw_dataset_dir=src, mhc_catalog={})
    verify_training_export(out)
    return out


def replace_claim(out, name, values):
    """Refresh the checksum to isolate link verification from file integrity."""
    path = out / "contrasts.parquet"
    table = pq.read_table(path)
    index = table.schema.get_field_index(name)
    pq.write_table(table.set_column(index, table.schema.field(index), values), path)
    manifest = out / "manifest.json"
    info = json.loads(manifest.read_text())
    info["tables"]["contrasts"].update(_file_digest(path))
    manifest.write_text(json.dumps(info))


def observation(name, value, **fields):
    return {
        "measurement_id": name,
        "dataset_id": "d",
        "study_id": "study",
        "contrast_group_id": "g",
        "condition_id": "control",
        "control_condition_id": "",
        "biological_replicate": "1",
        "peptide": "AAAAAAA",
        "measured_pool": "pool",
        "acquisition_mode": "dda",
        "measurement_kind": "intensity",
        "quantity_scale": "log2",
        "measurement_unit": "log2",
        "measurement_value": value,
        "split_partition": "train",
    } | fields


@pytest.mark.parametrize(
    "other",
    [
        {"split_partition": "test"},
        {"contrast_group_id": "elsewhere"},
        {"study_id": "other"},
        {"measurement_unit": "other"},
        {"quantity_scale": "linear"},
        {"biological_replicate": "2"},
    ],
)
def test_compatible_control_only(tmp_path, other):
    unrelated = observation("other", 100.0, **other)
    control = observation("right", 4.0)
    tx = observation("treated", 8.0, condition_id="treated", control_condition_id="control")
    for rows in ([unrelated, control, tx], [tx, control, unrelated], [unrelated, tx]):
        out = export(tmp_path, "quantitative_ms", rows, group_size=1)
        pairs = pq.read_table(out / "contrasts.parquet").to_pylist()
        if len(rows) == 2:
            assert pairs == []
        else:
            (pair,) = pairs
            assert pair["obs_id_b"].endswith(":right")
            assert pair["delta_value"] == 4 and pair["split"] == "train"


def test_ambiguous_controls_and_missing_replicate(tmp_path):
    tx = observation("tx", 8.0, condition_id="tx", control_condition_id="control")
    one = observation("one", 4.0, biological_replicate="")
    two = observation("two", 12.0, biological_replicate="")
    out = export(tmp_path, "quantitative_ms", [tx, one])
    assert pq.read_table(out / "contrasts.parquet").num_rows == 1
    with pytest.warns(RuntimeWarning, match="ambiguous controls"):
        out = export(tmp_path, "quantitative_ms", [tx, one, two])
    assert pq.read_table(out / "contrasts.parquet").num_rows == 0
    assert pq.read_table(out / "observations/quantitative_ms_abundance.parquet").num_rows == 3


def test_cross_partition_acquisition_comparison_rejected(tmp_path):
    a = observation("a", 1.0, sample_label="x")
    b = observation("b", 2.0, sample_label="x", acquisition_mode="dia", split_partition="test")
    out = export(tmp_path, "quantitative_ms", [a, b])
    assert pq.read_table(out / "contrasts.parquet").num_rows == 0


def test_processing_contrasts_span_row_groups_and_verify_split(tmp_path):
    a = observation("a", 1.0, arm_id="a", control_arm_id="")
    b = observation("b", 2.0, arm_id="b", control_arm_id="a")
    for rows in ([a, b], [b, a]):
        for size in (1, 2):
            out = export(tmp_path, "processing_assays", rows, group_size=size)
            path = out / "contrasts.parquet"
            table = pq.read_table(path)
            (pair,) = table.to_pylist()
            assert (pair["value_a"], pair["value_b"]) == (2.0, 1.0)
    replace_claim(out, "split", pa.array(["test"]))
    with pytest.raises(ValueError, match="split mismatch"):
        verify_training_export(out)


def test_bulk_partitions(tmp_path):
    rows = [{"source": "d", "split_partition": s} for s in ["train", "val", "test"]]
    out = export(tmp_path, "bulk_proteomics", rows)
    table = pq.read_table(out / "observations/bulk_proteomics.parquet")
    assert table["split"].to_pylist() == ["train", "validation", "test"]
    assert table["unseen_study_val"].to_pylist() == [False, True, False]
    with pytest.raises(ValueError, match="split_partition"):
        export(tmp_path, "bulk_proteomics", [{"source": "d", "split_partition": "typo"}])


def test_nullable_and_required_flags(tmp_path):
    records = [{"is_substrate_n_term": v} for v in ("False", "0", "TRUE", None)]
    out = export(tmp_path, "processing_assays", records)
    table = pq.read_table(out / "observations/antigen_processing.parquet")
    assert table["n_terminus"].to_pylist() == [False, False, True, None]
    for values in (["False", "1"], pa.array(["0", "true"]), [False, True]):
        result = _dict_to_observations_table({"is_below_lod": values}, 2)
        assert result["is_below_lod"].to_pylist() == [False, True]
    for values in ([None], ["tru"], [2]):
        with pytest.raises(ValueError):
            _dict_to_observations_table({"is_below_lod": values}, 1)


@pytest.mark.parametrize(
    ("other", "error"),
    [
        ({"study_id": "another"}, "study_id"),
        ({"dataset_id": "another"}, "dataset_id"),
        ({"peptide": "BBBBBBB"}, "peptide"),
        ({"measurement_value": 99.0}, "value"),
    ],
)
@pytest.mark.parametrize("side", ["a", "b"])
def test_reassigned_endpoint_within_one_split(tmp_path, other, error, side):
    rows = [
        observation("control", 4.0),
        observation("tx", 8.0, condition_id="tx", control_condition_id="control"),
        observation("other", 8.0 if side == "a" else 4.0, condition_id="other", **other),
    ]
    out = export(tmp_path, "quantitative_ms", rows)
    obs = pq.read_table(out / "observations/quantitative_ms_abundance.parquet")
    replace_claim(out, f"obs_id_{side}", obs["observation_id"].slice(2))
    with pytest.raises(ValueError, match=f"{error} mismatch"):
        verify_training_export(out)


def test_shared_control_with_null_value_and_self_link(tmp_path):
    rows = [
        observation("control", None),
        observation("first", 1.0, condition_id="first", control_condition_id="control"),
        observation("second", 2.0, condition_id="second", control_condition_id="control"),
    ]
    out = export(tmp_path, "quantitative_ms", rows, group_size=1)
    contrasts = pq.read_table(out / "contrasts.parquet")
    assert contrasts["value_b"].to_pylist() == [None, None]
    assert len(set(contrasts["obs_id_b"].to_pylist())) == 1
    replace_claim(out, "obs_id_a", contrasts["obs_id_b"])
    with pytest.raises(ValueError, match="itself"):
        verify_training_export(out)


def test_missing_bulk_abundance_not_observed_percentile_1756(tmp_path):
    """#1756: missing bulk protein abundance emits missing/empty unit/qualifier; 0.0 and real values preserved."""
    rows = [
        {
            "source": "A",
            "granularity": "protein",
            "peptide": "AAAAAAA",
            "log2_intensity": None,
            "abundance_log2_normalized": None,
            "abundance_percentile": None,
            "value_status": "",
        },
        {
            "source": "B",
            "granularity": "protein",
            "peptide": "",
            "log2_intensity": None,
            "abundance_log2_normalized": None,
            "abundance_percentile": 0.1,
            "value_status": "",
        },
        {
            "source": "C",
            "granularity": "protein",
            "peptide": "",
            "log2_intensity": 0.0,
            "abundance_log2_normalized": None,
            "abundance_percentile": None,
            "value_status": "",
        },
        {
            "source": "D",
            "granularity": "protein",
            "peptide": "",
            "log2_intensity": None,
            "abundance_log2_normalized": None,
            "abundance_percentile": None,
            "value_status": "below_lod",
        },
        {
            "source": "E",
            "granularity": "protein",
            "peptide": "",
            "log2_intensity": 24.0,
            "abundance_log2_normalized": None,
            "abundance_percentile": 0.5,
            "value_status": "",
        },
    ]
    out = export(tmp_path / "with_cols", "bulk_proteomics", rows)
    obs = pq.read_table(out / "observations/bulk_proteomics.parquet").to_pylist()
    assert [
        (r["value"], r["unit"], r["value_status"], r["qualifier"], r["is_below_lod"]) for r in obs
    ] == [
        (None, "", "missing", "", False),
        (0.1, "percentile", "observed", "=", False),
        (0.0, "log2_intensity", "observed", "=", False),
        (None, "", "below_lod", "", True),
        (24.0, "log2_intensity", "observed", "=", False),
    ]

    # Absent abundance columns altogether must also emit missing, not observed percentile.
    out_absent = export(
        tmp_path / "absent_cols",
        "bulk_proteomics",
        [{"source": "Z", "granularity": "protein", "peptide": ""}],
    )
    (row_z,) = pq.read_table(out_absent / "observations/bulk_proteomics.parquet").to_pylist()
    assert (row_z["value"], row_z["unit"], row_z["value_status"], row_z["qualifier"]) == (
        None,
        "",
        "missing",
        "",
    )


def test_parse_pmid_rejects_malformed_identifiers_1757(tmp_path):
    """#1757: exact PMID parser preserves valid integral IDs & absence, rejects fractions/booleans/text."""
    from hitlist.training_export import parse_pmid

    assert parse_pmid(None) is None
    assert parse_pmid(float("nan")) is None
    assert parse_pmid("") is None
    assert parse_pmid("  nan ") is None
    assert parse_pmid(123) == 123
    assert parse_pmid(123.0) == 123
    assert parse_pmid("123") == 123
    assert parse_pmid("123.0") == 123

    for bad in ("5.6", 5.6, True, False, 0, -5, "0", "-1", "bad", "1e3", "123abc", float("inf")):
        with pytest.raises(ValueError, match="Invalid PMID"):
            parse_pmid(bad)

    # Reproduction from #1757: malformed "5.6" must raise rather than silently rounding to 6.
    with pytest.raises(ValueError, match="Invalid PMID"):
        export(
            tmp_path / "bad_pmid",
            "processing_assays",
            [{"dataset_id": "example", "pmid": "5.6", "measurement_value": 1.0}],
        )

    # Valid integral string + blank absence round-trip cleanly.
    out_ok = export(
        tmp_path / "ok_pmid",
        "processing_assays",
        [
            {"dataset_id": "example", "pmid": "123", "measurement_value": 1.0},
            {"dataset_id": "example", "pmid": "", "measurement_value": 2.0},
        ],
    )
    obs = pq.read_table(out_ok / "observations/antigen_processing.parquet")
    assert obs["pmid"].to_pylist() == [123, None]


def test_alkylation_flanks_tcell_and_contrast_censoring_1771(tmp_path):
    """#1771: unalkylated preserved, flanks on non-elution/contrasts, T-cell delivery/splits/MHC, contrast censoring."""
    from hitlist.training_export import normalize_ms_alkylation_state

    # 1. Alkylation taxonomy distinguishes unalkylated from open_cysteinylation
    assert normalize_ms_alkylation_state("unalkylated") == "unalkylated"
    assert normalize_ms_alkylation_state("no_alkylation") == "unalkylated"
    assert normalize_ms_alkylation_state("unmodified") == "unalkylated"
    assert normalize_ms_alkylation_state(None) == "unknown"
    assert normalize_ms_alkylation_state("none") == "unknown"
    assert normalize_ms_alkylation_state("open_cysteinylation") == "open_cysteinylation"
    assert normalize_ms_alkylation_state("alkylated") == "alkylated"

    # 2. Build synthetic corpus with peptide_mappings, qMS (including unalkylated + LoD-censored KO),
    # bulk_proteomics, and unpartitioned tcell_immunogenicity (with preformed multimer + CD4/CD8).
    src = tmp_path / "corpus"
    src.mkdir()
    pd.DataFrame(
        [
            {
                "peptide": "SLYNTVATL",
                "protein_id": "P00001",
                "gene_id": "ENSG00001",
                "gene_name": "GAG1",
                "gene_biotype": "protein_coding",
                "is_canonical_transcript": True,
                "position": 0,
                "n_flank": "",
                "c_flank": "YCVHQRIDVK",
                "proteome": "homo_sapiens_ensembl_112",
            },
            {
                "peptide": "GILGFVFTL",
                "protein_id": "P00002",
                "gene_id": "ENSG00002",
                "gene_name": "M1",
                "gene_biotype": "protein_coding",
                "is_canonical_transcript": True,
                "position": 57,
                "n_flank": "PLTKGIL",
                "c_flank": "TVPSERG",
                "proteome": "homo_sapiens_ensembl_112",
            },
        ]
    ).to_parquet(src / "peptide_mappings.parquet", index=False)

    # qMS: WT observed (1000.0), B2M_KO vanished (None, lod=10.0 => left_censored log2(10/1000)),
    # ERAP_KO gained (800.0 vs WT vanished lod=10.0 => right_censored log2(800/10)), and unalkylated state.
    qms_rows = [
        observation(
            "wt_1",
            1000.0,
            peptide="SLYNTVATL",
            condition_id="wt",
            control_condition_id="",
            quantity_scale="raw",
            measurement_unit="arbitrary_intensity",
            lod_value=10.0,
            value_status="observed",
            alkylation_state="unalkylated",
        ),
        observation(
            "ko_1",
            None,
            peptide="SLYNTVATL",
            condition_id="b2m_ko",
            control_condition_id="wt",
            quantity_scale="raw",
            measurement_unit="arbitrary_intensity",
            lod_value=10.0,
            value_status="missing",
            alkylation_state="unalkylated",
        ),
        observation(
            "wt_2",
            None,
            peptide="GILGFVFTL",
            condition_id="wt",
            control_condition_id="",
            quantity_scale="raw",
            measurement_unit="arbitrary_intensity",
            lod_value=10.0,
            value_status="missing",
            alkylation_state="unalkylated",
        ),
        observation(
            "ko_2",
            800.0,
            peptide="GILGFVFTL",
            condition_id="erap_ko",
            control_condition_id="wt",
            quantity_scale="raw",
            measurement_unit="arbitrary_intensity",
            lod_value=10.0,
            value_status="observed",
            alkylation_state="unalkylated",
        ),
    ]
    pd.DataFrame(qms_rows).to_parquet(src / "quantitative_ms.parquet", index=False)

    pd.DataFrame(
        [
            {
                "source": "bp_src",
                "granularity": "peptide",
                "peptide": "GILGFVFTL",
                "species": "Homo sapiens",
            }
        ]
    ).to_parquet(src / "bulk_proteomics.parquet", index=False)

    # T-cell without split_partition: multiple PMIDs so deterministic splits span train/val/test,
    # preformed_pmhc_multimer in antigen_delivery, and blank reported_mhc_class with CD4/CD8 coreceptor.
    tcell_rows = [
        {
            "example_id": f"tc_{k}",
            "peptide": "SLYNTVATL" if k % 2 == 0 else "GILGFVFTL",
            "target_value": True,
            "antigen_delivery": "preformed_pmhc_multimer" if k == 0 else "exogenous_peptide",
            "antigen_delivery_mode": "exogenous_peptide",
            "reported_mhc_class": "",
            "coreceptor": "CD8" if k % 2 == 0 else "CD4",
            "reference_pmid": str(1000000 + k),
            "epitope_source_organism": "Homo sapiens",
        }
        for k in range(30)
    ]
    pd.DataFrame(tcell_rows).to_parquet(src / "tcell_immunogenicity.parquet", index=False)

    out = tmp_path / "export_1771"
    export_training_export(out, corpus_dir=src, raw_dataset_dir=src, mhc_catalog={})
    verify_training_export(out)

    # Verify qMS alkylation + flanks
    qms_obs = pq.read_table(out / "observations/quantitative_ms_abundance.parquet").to_pylist()
    assert {r["ms_alkylation_state"] for r in qms_obs} == {"unalkylated"}
    by_pep = {r["peptide"]: r for r in qms_obs}
    assert by_pep["SLYNTVATL"]["source_c"] == "YCVHQRIDVK"
    assert by_pep["SLYNTVATL"]["n_terminus"] is True
    assert by_pep["GILGFVFTL"]["source_n"] == "PLTKGIL"
    assert by_pep["GILGFVFTL"]["source_c"] == "TVPSERG"

    # Verify bulk_proteomics flanks
    (bp_row,) = pq.read_table(out / "observations/bulk_proteomics.parquet").to_pylist()
    assert (bp_row["source_n"], bp_row["source_c"]) == ("PLTKGIL", "TVPSERG")

    # Verify T-cell delivery, flanks, coreceptor class inference, and non-trivial deterministic splits
    tc_obs = pq.read_table(out / "observations/tcell_and_tcr.parquet").to_pylist()
    assert tc_obs[0]["delivery_mode"] == "preformed_pmhc"
    assert tc_obs[1]["delivery_mode"] == "peptide"
    assert tc_obs[0]["mhc_class"] == "I"
    assert tc_obs[1]["mhc_class"] == "II"
    assert tc_obs[1]["source_n"] == "PLTKGIL"
    assert len({r["split"] for r in tc_obs}) >= 2  # not hardcoded 100% "train"

    # Verify contrasts censoring status, target_log2_fc bounds, and flanks
    ctrs = {r["condition_a"]: r for r in pq.read_table(out / "contrasts.parquet").to_pylist()}
    assert ctrs["b2m_ko"]["fc_censor_status"] == "left_censored"
    assert ctrs["b2m_ko"]["delta_unit"] == "presence_delta"
    assert ctrs["b2m_ko"]["target_log2_fc"] == pytest.approx(-6.643856, rel=1e-4)
    assert ctrs["b2m_ko"]["source_c"] == "YCVHQRIDVK"
    assert ctrs["erap_ko"]["fc_censor_status"] == "right_censored"
    assert ctrs["erap_ko"]["target_log2_fc"] == pytest.approx(6.321928, rel=1e-4)
    assert ctrs["erap_ko"]["source_n"] == "PLTKGIL"
