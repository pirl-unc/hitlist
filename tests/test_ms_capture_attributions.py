"""A captured material, donor genotype and reported restriction are distinct (#1534)."""

import csv
import hashlib
from pathlib import Path

import pandas as pd
import pytest

from hitlist import curation, observations
from hitlist.bundle_tables import _compute_sample_ids_with_patterns, build_samples_table
from hitlist.export import (
    attribute_observation_condition_patterns,
    expand_condition_memberships,
    generate_observations_table,
)
from hitlist.mhc_genotypes import annotate_allele_set_quality, recover_bundle_allele_sets
from hitlist.model_training import prepare_ms_training_data
from hitlist.provenance import ContributorCollector
from hitlist.scanner import scan, scan_partitioned_tables
from hitlist.training_corpus import export_training_corpus
from tests.test_scanner import _write_tiny_iedb_csv
from tests.test_training_corpus import _write_synthetic_bundle

_PMID = 29025906
_DISPUTED = {
    3796908,
    3796913,
    3796921,
    3796968,
    3796979,
    3796990,
    3797021,
    3797022,
    3797057,
    3797090,
}
_HELD = 3796935
_IRI = "http://www.iedb.org/assay/"


def _source_row(assay, peptide, restriction="HLA class II"):
    row = [""] * 28
    row[0] = f"{_IRI}{assay}"
    row[1] = "http://www.iedb.org/reference/1032729"
    row[2] = str(_PMID)
    row[5] = peptide
    row[6:9] = ["Homo sapiens"] * 3
    row[14] = "Positive"
    row[19:21] = [restriction, "II"]
    if assay in _DISPUTED:
        row[21] = "HLA-DRB1*01:07"
    row[22:24] = ["cellular MHC/mass spectrometry", "ligand presentation"]
    row[27] = "Supplementary Figure 1"
    return row


def _write(path, rows):
    _write_tiny_iedb_csv(path, rows, extra_fields=["Assay | Location of assay data in reference"])


def _map_path():
    entry = curation.load_pmid_overrides()[_PMID]
    return Path(curation._asset_path(entry["peptide_attributions"]))


def test_disputed_host_field_cannot_establish_a_restriction(tmp_path):
    src = tmp_path / "iedb.csv"
    single = _source_row(3796913, "DSYEDISAYLLSKNNAIEPR")
    shared = _source_row(3796990, "ISAYLLSKNNAIEPR")
    unreviewed = _source_row(9000000, single[5])
    _write(src, [single, shared, unreviewed])
    frame = scan(iedb_path=src)
    assert frame.iloc[-1].attributed_sample_label == ""
    assigned = frame.iloc[:-1]
    assert len(assigned) == 8
    assert assigned.host_mhc_types.eq("HLA-DRB1*01:07").all()
    assert assigned.mhc_restriction.eq("HLA class II").all()
    assert assigned.allele_resolution.eq("class_only").all()
    assert not assigned.mhc_allele_set.str.contains("01:07", regex=False).any()
    a = assigned.iloc[0]
    assert a.mhc_allele_set == "HLA-DRB1*07:01;HLA-DRB1*14:54"
    assert "Supplementary Figure 1, p. 4, Peyron donor A (HLA-DR)" in a.assay_location_in_reference
    assert set(assigned.iloc[1:].attributed_sample_label) == {
        f"Peyron donor {d} (HLA-{k})"
        for d, k in [
            ("A", "DR"),
            ("C", "DQ"),
            ("D", "DR"),
            ("D", "DQ"),
            ("E", "DR"),
            ("E", "DQ"),
            ("G", "DR"),
        ]
    }
    for changed in [_source_row(3796913, shared[5]), _source_row(3796913, single[5], "HLA-DQ")]:
        _write(src, [changed])
        with pytest.raises(ValueError, match="capture evidence disagrees"):
            scan(iedb_path=src)


def test_legacy_host_promotions_require_source_rebuild(tmp_path):
    src = tmp_path / "iedb.csv"
    _write(src, [_source_row(3796913, "DSYEDISAYLLSKNNAIEPR")])
    old = scan(iedb_path=src)
    old["mhc_restriction"] = old["mhc_allele_set"] = old.host_mhc_types
    old["mhc_allele_provenance"] = "sample_allele_match"
    old["attributed_sample_label"] = ""
    old["mhc_allele_set_size"] = 1
    other = old.assign(pmid=123, assay_iri=_IRI + "1")
    result = prepare_ms_training_data(pd.concat([old, other], ignore_index=True), mhc_class="II")
    assert result.accepted.assay_iri.tolist() == [_IRI + "1"]
    assert result.excluded.exclusion_reason.tolist() == ["capture_membership_requires_rebuild"]


def test_capture_map_requires_pinned_material_and_compatible_header(tmp_path, monkeypatch):
    payload = _map_path().read_bytes()
    entry = curation.load_pmid_overrides()[_PMID]
    path = tmp_path / "changed.csv"
    review = dict(entry["peptide_capture_evidence"])
    monkeypatch.setattr(curation, "_asset_path", lambda rel_path: str(path))
    monkeypatch.setattr(
        curation,
        "load_pmid_overrides",
        lambda: {_PMID: {**entry, "peptide_capture_evidence": review}},
    )
    load = curation._capture_locations.__wrapped__
    path.write_bytes(payload + b"\n")
    with pytest.raises(ValueError, match="checksum"):
        load(_PMID)
    for broken in [
        payload.replace(b",66,78,13", b",66,78,12", 1),
        payload.replace(b",HLA-DQ,4", b",HLA-DR,4", 1),
        payload + payload.splitlines(keepends=True)[1],
    ]:
        assert broken != payload
        path.write_bytes(broken)
        review["map_sha256"] = hashlib.sha256(broken).hexdigest()
        with pytest.raises(ValueError, match="invalid capture membership"):
            load(_PMID)


@pytest.mark.integration
def test_replay_reviewed_parents_through_ms_and_training(tmp_path, monkeypatch):
    # One input per retained parent. Independent controls below pin the published
    # headers, group sizes, overlaps and repeated prints in the registered map.
    with _map_path().open() as stream:
        cells = list(csv.DictReader(stream))
    assert len(cells) == 396
    assert sum(len(row["material_rows"].split(";")) for row in cells) == 407
    parents = {}
    for row in cells:
        assay = int(row["assay_iri"].split("/")[-1])
        parents[assay] = _source_row(assay, row["peptide"], row["mhc_restriction"])
    assert len(parents) == 205 and _HELD not in parents
    parents[_HELD] = _source_row(_HELD, "EVEDNIMVTFRNQASRPYS")
    src = tmp_path / "iedb.csv"
    _write(src, parents.values())
    with ContributorCollector(scratch_dir=tmp_path) as collector:
        table = scan_partitioned_tables("iedb", src, provenance=collector, chunk_size=23)[0]
        obs = table.to_pandas()
        assert len(obs) == obs.provenance_id.nunique() == 397
        assert obs.assay_iri.nunique() == 206
        path = tmp_path / "contributors.parquet"
        collector.write([obs], path)
        links = pd.read_parquet(path)
        assert links.source_record_id.nunique() == 206
        assert set(links.provenance_id) == set(obs.provenance_id)
    assert not obs.duplicated(["assay_iri", "attributed_sample_label"]).any()
    assert not obs.is_monoallelic.any()
    assert not obs.mhc_allele_set.str.contains("01:07", regex=False).any()
    bad = obs[obs.host_mhc_types.eq("HLA-DRB1*01:07")]
    assert set(bad.assay_iri) == {_IRI + str(i) for i in _DISPUTED}
    assert bad.groupby("assay_iri").size().value_counts().to_dict() == {1: 7, 2: 1, 3: 1, 7: 1}
    assert bad.mhc_restriction.eq("HLA class II").all()
    assert bad[bad.attributed_sample_label.eq("Peyron donor A (HLA-DR)")].assay_iri.nunique() == 10
    patterns, codes = attribute_observation_condition_patterns(obs)
    obs = recover_bundle_allele_sets(obs, patterns_df=patterns, pattern_codes=codes)
    obs = annotate_allele_set_quality(obs, patterns_df=patterns, pattern_codes=codes)
    att = _compute_sample_ids_with_patterns(obs, _precomputed_patterns=(patterns, codes))
    obs["sample_id"] = att[0]
    samples = build_samples_table(obs, _precomputed_attribution=att)
    assert len(samples) == 19
    bundle, pa, qms = _write_synthetic_bundle(tmp_path)
    path = bundle / "mhc_ligand_ms_observations.parquet"
    obs.to_parquet(path, index=False)
    samples.to_parquet(bundle / "samples.parquet", index=False)
    monkeypatch.setattr(observations, "observations_path", lambda: path)
    exported = generate_observations_table(exclude_non_peptide_ligand=False)
    held = exported[exported.assay_iri.eq(_IRI + str(_HELD))].squeeze()
    assert held.sample_label == held.sample_mhc == held.mhc_allele_set == held.condition_id == ""
    assert held.ip_antibody == held.mhc_capture_locus == ""
    assert held.mhc_allele_provenance == "unmatched"
    assert len(expand_condition_memberships(exported)) == 396
    dest = tmp_path / "corpus"
    export_training_corpus(
        dest, bundle_dir=bundle, processing_assays_file=pa, quantitative_ms_file=qms
    )
    facts = pd.read_parquet(dest / "ms_presentation.parquet")
    dims = pd.read_parquet(dest / "samples.parquet")
    assert facts.split_partition.nunique() == 1
    assert facts.mhc_restriction.value_counts().to_dict() == {"HLA class II": 396, "HLA-DQ": 1}
    assert facts.loc[facts.mhc_restriction.eq("HLA-DQ"), "assay_iri"].item() == _IRI + "3797144"
    assert facts.host_mhc_types.eq("HLA-DRB1*01:07").sum() == 19
    assert not facts.is_predicted_restriction.any()
    reviewed = dims[dims.donor_status.eq("resolved")]
    assert len(reviewed) == 18 and reviewed.donor_ids.nunique() == 9
    assert reviewed.groupby("donor_ids").mhc_capture_locus.nunique().eq(2).all()
    for locus, reagent, counts in [
        ("DR", "L243", [18, 51, 40, 38, 8, 62, 24, 35, 51]),
        ("DQ", "SPV-L3", [3, 21, 6, 3, 3, 6, 3, 3, 21]),
    ]:
        groups = reviewed[reviewed.mhc_capture_locus.eq("HLA-" + locus)].sort_values("sample_label")
        assert groups.ip_antibody.eq(reagent).all()
        assert groups.n_rows.tolist() == counts
        if locus == "DQ":
            assert groups.allele_pairing_status.eq("unpaired_alpha_beta").all()
        assert groups.iloc[5].mhc_allele_set == groups.iloc[6].mhc_allele_set
        assert groups.iloc[5].donor_ids != groups.iloc[6].donor_ids
    joined = facts.merge(
        reviewed[["sample_id", "donor_ids", "mhc_capture_locus"]], on="sample_id", validate="m:1"
    )
    assert len(joined) == 396 and joined.assay_iri.nunique() == 205
    assert joined.groupby("assay_iri").donor_ids.nunique().gt(1).sum() == 75
    assert joined.groupby("assay_iri").mhc_capture_locus.nunique().gt(1).sum() == 33
    assert not joined.mhc_allele_set.str.contains("01:07", regex=False).any()
    for frame in [obs, pd.concat([facts, facts.iloc[:5]], ignore_index=True)]:
        default = prepare_ms_training_data(frame, mhc_class="II")
        assert len(default.accepted) == 327
        both = prepare_ms_training_data(frame, mhc_class="II", allow_unpaired_class_ii_chains=True)
        assert len(both.accepted) == both.accepted.evidence_row_id.nunique() == 396
        assert both.accepted.candidate_bag_status.eq("sample_candidate_bag").all()
        assert both.excluded.assay_iri.tolist() == [_IRI + str(_HELD)]
