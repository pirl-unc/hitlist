"""A typed candidate alone cannot establish an MS restriction (#1658)."""

import pandas as pd
import pytest

from hitlist import observations
from hitlist.model_training import prepare_ms_training_data
from hitlist.scanner import scan, scan_partitioned_tables
from tests.test_scanner import _write_tiny_iedb_csv

_DR = "HLA-DRB1*03:01"


def _rows():
    result = []
    for i, restriction in enumerate(["HLA class II", _DR]):
        row = [""] * 27
        row[0] = f"http://www.iedb.org/assay/{i + 1}"
        row[2] = "99999999"
        row[5] = "DRVTQSPPLKLE"
        row[6:9] = ["Homo sapiens"] * 3
        row[14] = "Positive"
        row[19:24] = [
            restriction,
            "II",
            _DR,
            "cellular MHC/mass spectrometry",
            "ligand presentation",
        ]
        result.append(row)
    return result


def test_host_allele_is_a_candidate_in_both_scanners(tmp_path):
    src = tmp_path / "iedb.csv"
    _write_tiny_iedb_csv(src, _rows())
    for df in [
        scan(iedb_path=src),
        scan_partitioned_tables("iedb", src, chunk_size=1)[0].to_pandas(),
    ]:
        assert df.mhc_restriction.tolist() == ["HLA class II", _DR]
        assert df.reported_mhc_name_raw.tolist() == df.mhc_restriction.tolist()
        assert df.allele_resolution.tolist() == ["class_only", "four_digit"]
        assert df.mhc_allele_set.tolist() == [_DR] * 2
        result = prepare_ms_training_data(df, mhc_class="II").accepted
        assert result.candidate_bag_status.tolist() == [
            "sample_candidate_bag",
            "experimental_single",
        ]
        assert result.candidate_alleles.tolist() == [_DR] * 2
        assert (
            result.mhc_restriction.tolist()
            == result.reported_mhc_restriction.tolist()
            == ["HLA class II", _DR]
        )
        assert result.host_mhc_types.tolist() == [_DR] * 2


@pytest.mark.parametrize("raw", [True, False])
def test_stored_promotions_do_not_pass_allele_filters(tmp_path, monkeypatch, raw):
    src = tmp_path / "iedb.csv"
    _write_tiny_iedb_csv(src, _rows())
    old = scan(iedb_path=src)
    old["mhc_restriction"] = pd.Categorical([_DR, _DR], categories=[_DR, "HLA class II", ""])
    old["allele_resolution"] = pd.Categorical(["four_digit", "four_digit"])
    if not raw:
        del old["reported_mhc_name_raw"]
    path = tmp_path / "ms.parquet"
    old.to_parquet(path, index=False)
    monkeypatch.setattr(observations, "observations_path", lambda: path)
    cols = ["assay_iri", "mhc_restriction", "allele_resolution"]
    expected = "HLA class II" if raw else ""
    by_allele = observations.load_observations(mhc_restriction=_DR, columns=["assay_iri"])
    assert by_allele.assay_iri.tolist() == old.assay_iri.tolist()[1:]
    by_set = observations.load_observations(mhc_allele_in_set=_DR, columns=cols)
    assert by_set.mhc_restriction.tolist() == [expected, _DR]
    assert by_set.allele_resolution.iloc[0] != "four_digit"
    direct = prepare_ms_training_data(old, mhc_class="II").accepted
    assert direct.reported_mhc_restriction.tolist() == [expected, _DR]
    assert direct.candidate_bag_status.tolist() == ["sample_candidate_bag", "experimental_single"]
    assert old.mhc_restriction.eq(_DR).all()


def test_supplementary_dedup_keeps_distinct_host_candidates(tmp_path):
    from hitlist.supplement import scan_supplementary

    path = tmp_path / "typed.csv"
    path.write_text(
        "peptide,mhc_class,mhc_restriction,host_mhc_types\n"
        "DRVTQSPPLKLE,II,HLA class II,HLA-DRB1*03:01\n"
        "DRVTQSPPLKLE,II,HLA class II,HLA-DRB1*03:01\n"
        "DRVTQSPPLKLE,II,HLA class II,HLA-DRB1*04:01\n"
    )
    rows = scan_supplementary(
        entries=[{"pmid": 99999999, "file": path.name, "study_label": "typed"}], directory=tmp_path
    )
    assert rows.mhc_restriction.tolist() == ["HLA class II"] * 2
    assert rows.mhc_allele_set.tolist() == [_DR, "HLA-DRB1*04:01"]
    assert rows.mhc_allele_provenance.eq("sample_allele_match").all()
    assert rows.assay_iri.nunique() == 2
    selected = prepare_ms_training_data(rows, mhc_class="II").accepted
    assert selected.candidate_alleles.tolist() == rows.mhc_allele_set.tolist()
    assert selected.candidate_bag_status.eq("sample_candidate_bag").all()


def test_complete_host_genotype_can_identify_a_specimen_without_assigning_restriction():
    from hitlist.export import attribute_observation_condition_patterns

    frame = pd.DataFrame(
        {
            "pmid": 33789985,
            "mhc_class": "II",
            "mhc_restriction": "BoLA class II",
            "host_mhc_types": [
                f"BoLA-DRB3*{a}" for a in ("020:02", "016:01", "012:01", "010:01", "011:01")
            ],
            "mhc_allele_provenance": "sample_allele_match",
            "source_tissue": "blood",
            "cell_name": "PBMC",
        }
    )
    patterns, codes = attribute_observation_condition_patterns(frame)
    assert patterns.condition_id.iloc[codes].fillna("").tolist() == [
        "fisch_2021_641tp",
        "fisch_2021_2824tp",
        "fisch_2021_5350tp",
        "",
        "",
    ]
    assert frame.mhc_restriction.eq("BoLA class II").all()
    assert "attributed_sample_label" not in frame


def test_legacy_host_condition_repair_preserves_keys_and_complete_genotypes(tmp_path, monkeypatch):
    from hitlist.curation import clear_ambiguous_host_conditions

    single = "BoLA-DRB3*010:01"
    dual = "BoLA-DRB3*001:01;" + single
    cid = "fisch_2021_pbmc_ova"
    df = pd.DataFrame(
        {
            "pmid": [33789985] * 2,
            "mhc_allele_set": [single, dual],
            "host_mhc_types": [single, dual],
            "condition_id": pd.Categorical([cid] * 2),
            "condition": ["OVA"] * 2,
            "arm_id": [cid] * 2,
            "sample_id": ["a", "b"],
            "is_control_arm": ["false"] * 2,
            "assay_method": ["cellular MHC/mass spectrometry"] * 2,
            "qualitative_measurement": ["Positive"] * 2,
            "response_measured": ["ligand presentation"] * 2,
            "peptide": ["DRVTQSPPLKLE"] * 2,
        }
    )
    path = tmp_path / "ms.parquet"
    df.to_parquet(path, index=False)
    monkeypatch.setattr(observations, "observations_path", lambda: path)
    selected = observations.load_observations(columns=["arm_id", "sample_id"])
    assert selected.set_index("sample_id").arm_id.to_dict() == {"a": "", "b": cid}
    samples = df.drop(columns=["host_mhc_types"])
    clear_ambiguous_host_conditions(samples)
    assert samples.condition_id.tolist() == ["", cid]
    assert samples.condition.tolist() == ["", "OVA"]
    assert samples.sample_id.tolist() == ["a", "b"]


def test_single_candidate_study_policy_and_independent_assignments():
    data = pd.DataFrame(
        {
            "evidence_row_id": list("abcdef"),
            "peptide": ["DRVTQSPPLKLE"] * 6,
            "mhc_restriction": [_DR] * 5 + ["HLA-DR"],
            "mhc_allele_set": [_DR] * 6,
            "mhc_allele_provenance": [
                "pmid_class_pool",
                "sample_allele_match",
                "peptide_attribution",
                "exact",
                "sample_allele_match",
                "sample_locus_match",
            ],
            "restriction_evidence": [
                "unknown",
                "predicted",
                "monoallelic",
                "experimental",
                "unknown",
                "unknown",
            ],
            "is_monoallelic": [False, False, True, False, True, False],
            "mhc_class": ["II"] * 6,
        }
    )
    normal = prepare_ms_training_data(data, mhc_class="II")
    assert normal.excluded.exclusion_reason.tolist() == [
        "study_pool_candidates_excluded",
        "predicted_restriction_excluded",
    ]
    assert normal.accepted.candidate_bag_status.tolist() == [
        "monoallelic_single",
        "experimental_single",
        "sample_candidate_bag",
        "sample_candidate_bag",
    ]
    assert normal.accepted.mhc_restriction.tolist() == [_DR, _DR, "", "HLA-DR"]
    both = prepare_ms_training_data(
        data, mhc_class="II", allow_study_pools=True, allow_predicted_restrictions=True
    ).accepted
    assert both.candidate_bag_status.tolist()[:2] == [
        "study_pool_candidates",
        "predicted_single_restriction",
    ]
    assert both.candidate_bag_provenance.tolist()[:2] == ["pmid_class_pool", "reported_restriction"]
