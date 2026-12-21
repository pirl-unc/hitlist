"""Pinned observations and sample memberships are different counts (#1504)."""

import hashlib

import pandas as pd
import pytest

from hitlist import observations
from hitlist.assays import annotate_assays
from hitlist.builder import _drop_short_mhc2_rows
from hitlist.bundle_tables import _compute_sample_ids_with_patterns, build_samples_table
from hitlist.curation import load_pmid_overrides, sample_mhc_metadata
from hitlist.export import (
    attribute_observation_condition_patterns,
    expand_condition_memberships,
    generate_observations_table,
)
from hitlist.mhc_genotypes import annotate_allele_set_quality, recover_bundle_allele_sets
from hitlist.model_training import prepare_ms_training_data
from hitlist.provenance import ContributorCollector, file_digest
from hitlist.study_qualifications import load_study_contract
from hitlist.supplement import load_supplementary_manifest, scan_supplementary
from hitlist.training_corpus import export_training_corpus
from tests.test_training_corpus import _write_synthetic_bundle

_GROUPS = {
    "W": ("PBMC_RG1248", 451),
    "X": ("PBMC_RG1104", 517),
    "Y": ("PBMC_RG1095", 308),
    "Z": ("PBMC_HDSC", 372),
    "AB": ("lung tissue (HLA-DR)", 3852),
    "AC": ("spleen tissue (HLA-DR)", 2969),
}


def _entries():
    return [e for e in load_supplementary_manifest() if e["pmid"] == 31495665]


def test_single_locus_capture_preserves_broader_typing():
    samples = load_pmid_overrides()[31495665]["ms_samples"]
    scoped = {s["sample_label"]: s for s in samples if s.get("mhc_capture_locus")}
    assert set(scoped) == {label for label, _ in _GROUPS.values()}
    for sample in scoped.values():
        assert sample_mhc_metadata(sample)["mhc_capture_locus"] == "HLA-DR"
        assert set(sample["mhc"].split()) == {
            allele for allele in sample["mhc_genotype"].split() if allele.startswith("HLA-DR")
        }
    lung = scoped["lung tissue (HLA-DR)"]
    assert {"HLA-DQB1*02:01", "HLA-DPA1*01:03"} <= set(lung["mhc_genotype"].split())
    for change in [
        {"mhc": lung["mhc"].split(" ", 1)[1]},  # drop one of two DRB1 calls
        {"mhc": lung["mhc"] + " HLA-DQB1*02:01"},
        {"mhc_capture_locus": "HLA-DRB1"},
        {"mhc_capture_locus": "HLA-DQ"},
        {"mhc_basis": "partial_subset"},
        {"ip_antibody": ""},
        {"condition_reference": ""},
        {"condition_evidence": "curated_text"},
        {"mhc_genotype": ""},
    ]:
        with pytest.raises(ValueError, match="mhc_capture_locus"):
            sample_mhc_metadata({**lung, **change})


@pytest.mark.integration
def test_cell_map_preserves_all_parent_identifiers():
    entry = next(e for e in _entries() if "source_memberships" in e)
    spec = entry["source_memberships"]
    assert spec["workbook_sha256"] == load_study_contract("abelin_2019_dm")["workbook_sha256"]
    assert set(spec["columns"]) == set(_GROUPS)
    raw = scan_supplementary(entries=[entry], allow_download=False)
    assert len(raw) == raw.assay_location_in_reference.nunique() == 8710
    assert raw.peptide.nunique() == raw.assay_iri.nunique() == 6156
    assert (
        raw.assay_iri
        == "supplement:31495665:abelin_2019_dr_tissue.csv:" + raw.peptide + ":HLA class II"
    ).all()
    dr = _drop_short_mhc2_rows(raw, "DR")
    assert len(dr) == 8469 and dr.assay_iri.nunique() == 5999
    assert not dr.duplicated(["assay_iri", "attributed_sample_label"]).any()
    assert dr.mhc_restriction.eq("HLA class II").all()
    assert dr.allele_resolution.eq("class_only").all()
    assert not dr.is_monoallelic.any()
    assert dr.mhc_allele_provenance.eq("curated_sample_typing").all()
    assert not dr.mhc_allele_set.str.contains("HLA-D[QP]").any()
    assert dr.mhc_allele_set_size.between(2, 4).all()
    for col, (label, count) in _GROUPS.items():
        rows = dr[dr.attributed_sample_label.eq(label)]
        assert len(rows) == count and rows.mhc_allele_set.nunique() == 1
        assert rows.assay_location_in_reference.str.fullmatch(f"DataS1B!{col}[0-9]+").all()

    counts = dr.groupby("assay_iri").size()
    assert counts.eq(1).sum() == 4134 and counts.gt(1).sum() == 1865
    blood = set(dr[dr.source_tissue.eq("blood")].assay_iri)
    tissue = set(dr[dr.source_tissue.isin(["lung", "spleen"])].assay_iri)
    assert (len(blood - tissue), len(tissue - blood), len(blood & tissue)) == (633, 4937, 429)
    has_secondary = dr.mhc_allele_set.str.contains("DRB3*02:02", regex=False)
    assert len(set(dr.assay_iri) - set(dr[~has_secondary].assay_iri)) == 423


def test_reject_unlinked_cells_and_changed_inputs(tmp_path):
    entry = next(e for e in _entries() if "source_memberships" in e)
    parent = tmp_path / entry["file"]
    parent.write_text(
        "peptide,mhc_class,mhc_restriction\nAAAA,II,HLA class II\nBBBB,II,HLA class II\n"
    )
    spec = entry["source_memberships"]
    mapping = tmp_path / spec["file"]
    pd.DataFrame(
        [(1, "W", 2), (2, "W", 3), (1, "X", 2)],
        columns=["identity_row", "source_column", "source_row"],
    ).to_csv(mapping, index=False)
    small = {
        **entry,
        **file_digest(parent),
        "source_memberships": {
            **spec,
            **file_digest(mapping),
            "columns": {c: spec["columns"][c] for c in ("W", "X")},
        },
    }
    shared = scan_supplementary(entries=[small], directory=tmp_path, classify_source=False)
    assert len(shared) == 3 and shared.assay_iri.nunique() == 2
    assert shared.mhc_restriction.eq("HLA class II").all()
    assert shared.mhc_allele_set.str.contains("DRB3*02:02", regex=False).tolist() == [
        False,
        False,
        True,
    ]

    for cells in [
        [(1, "W", 2)],
        [(1, "W", 2), (2, "W", 2)],
        [(1, "W", 2), (1, "W", 3), (2, "W", 4)],
        [(1, "W", 2), (2, "AA", 3)],
    ]:
        pd.DataFrame(cells, columns=["identity_row", "source_column", "source_row"]).to_csv(
            mapping, index=False
        )
        small = {
            **entry,
            **file_digest(parent),
            "source_memberships": {
                **spec,
                **file_digest(mapping),
                "columns": {"W": spec["columns"]["W"]},
            },
        }
        with pytest.raises(ValueError, match="Invalid or duplicate source membership"):
            scan_supplementary(entries=[small], directory=tmp_path)
    mapping.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        scan_supplementary(entries=[small], directory=tmp_path)


@pytest.mark.integration
def test_whole_study_memberships_through_training(tmp_path, monkeypatch):
    with ContributorCollector(scratch_dir=tmp_path) as collector:
        raw = scan_supplementary(entries=_entries(), provenance=collector, allow_download=False)
        raw["source"] = "supplement"
        annotate_assays(raw)
        obs = _drop_short_mhc2_rows(raw, "Abelin").reset_index(drop=True)
        assert obs.is_ms_observation.all()
        assert len(obs) == obs.provenance_id.nunique() == 62868
        assert obs.assay_iri.nunique() == 60398
        contributors = tmp_path / "contributors.parquet"
        collector.write([obs], contributors)
        links = pd.read_parquet(contributors, columns=["provenance_id", "source_record_id"])
        assert set(links.provenance_id) == set(obs.provenance_id)
        assert links.source_record_id.nunique() == 60398
    dr = obs.supplementary_file.eq("abelin_2019_dr_tissue.csv")
    maptac = obs[~dr]
    assert len(maptac) == maptac.assay_iri.nunique() == 54399
    assert maptac.is_monoallelic.all()
    # Independent DataS1B A-V digest after the class II length filter.
    # Sort original header, tab, identifier, newline. Retain multiplicities.
    headers = (
        maptac.attributed_sample_label.astype("string")
        .fillna("")
        .str.replace("MAPTAC-HLA-", "MAPTAC_", regex=False)
        .str.replace(" (dm", "_dm", regex=False)
        .str.removesuffix(")")
    )
    headers = headers.where(
        maptac.mhc_class.eq("II"), "MAPTAC_" + maptac.mhc_restriction.str.removeprefix("HLA-")
    )
    values = "".join(sorted(headers + "\t" + maptac.peptide + "\n"))
    assert (
        hashlib.sha256(values.encode()).hexdigest()
        == "f91d469ce6a82a6b1b77ef55ddd513b057753de5da3a28ba45750f5e94a1658f"
    )
    # Re-measure all arms from the deposit. The earlier pooled snapshots
    # have one row per DR identifier and lack the workbook cell links.
    path = tmp_path / "study.parquet"
    obs.to_parquet(path, index=False)
    monkeypatch.setattr(observations, "observations_path", lambda: path)
    exported = generate_observations_table(exclude_non_peptide_ligand=False)
    assert len(exported) == len(obs)
    assert exported.arm_resolution.eq("multi_arm_evidence").all()
    assert exported.condition_id.ne("").all() and exported.condition_id.nunique() == 28
    edges = expand_condition_memberships(exported)
    assert len(edges) == edges.provenance_id.nunique() == 62868
    assert set(edges.provenance_id) == set(obs.provenance_id)
    assert edges.membership_status.eq("detected").all()
    assert edges.assay_iri.nunique() == 60398
    assert not edges.duplicated(["assay_iri", "condition_id"]).any()
    assert edges.groupby("assay_iri").condition_id.nunique().gt(1).sum() == 1865
    dr_edges = edges[edges.mhc_capture_locus.eq("HLA-DR")]
    assert len(dr_edges) == 8469
    assert dict(zip(dr_edges.provenance_id, dr_edges.sample_label)) == dict(
        zip(obs[dr].provenance_id, obs[dr].attributed_sample_label)
    )
    del exported, edges, dr_edges

    patterns, codes = attribute_observation_condition_patterns(obs)
    obs = recover_bundle_allele_sets(obs, patterns_df=patterns, pattern_codes=codes)
    obs = annotate_allele_set_quality(obs, patterns_df=patterns, pattern_codes=codes)
    att = _compute_sample_ids_with_patterns(obs, _precomputed_patterns=(patterns, codes))
    obs["sample_id"] = att[0]
    samples = build_samples_table(obs, _precomputed_attribution=att)
    assert len(samples) == 28
    assert set(obs[dr].sample_id).isdisjoint(obs[~dr].sample_id)
    assert obs[dr].sample_id.nunique() == 6
    assert obs[~dr].sample_id.nunique() == 22
    maptac = samples[samples.sample_id.isin(obs[~dr].sample_id)]
    assert len(maptac) == 22
    assert maptac.ip_antibody.eq("").all()
    assert maptac.capture_tag.eq("MAPTAC").all()
    assert maptac.capture_matrix.eq("streptavidin").all()
    selection = prepare_ms_training_data(obs[dr], mhc_class="II")
    assert len(selection.accepted) == 8469 and selection.excluded.empty
    assert selection.accepted.candidate_bag_status.eq("sample_candidate_bag").all()
    assert selection.accepted.allele_pairing_status.eq("beta_only_inferred_monomorphic_alpha").all()
    bundle, pa, qms = _write_synthetic_bundle(tmp_path)
    samples.to_parquet(bundle / "samples.parquet", index=False)
    obs.to_parquet(bundle / "mhc_ligand_ms_observations.parquet", index=False)
    dest = tmp_path / "corpus"
    export_training_corpus(
        dest, bundle_dir=bundle, processing_assays_file=pa, quantitative_ms_file=qms
    )
    facts = pd.read_parquet(dest / "ms_presentation.parquet")
    assert len(facts) == 62868 and facts.assay_iri.nunique() == 60398
    assert facts.split_partition.nunique() == 1
    dims = pd.read_parquet(dest / "samples.parquet").set_index("sample_label")
    assert dims.experimental_origin_ids.nunique() == 28
    assert dims.mhc_capture_locus.fillna("").value_counts().to_dict() == {"": 22, "HLA-DR": 6}
    dr_facts = facts[facts.sample_id.isin(obs[dr].sample_id)]
    # Re-import must keep all explicit source labels when the parent
    # assay also occurs in a second sample (#1659).
    reimported = prepare_ms_training_data(dr_facts, mhc_class="II")
    assert len(reimported.accepted) == 8469
    assert set(reimported.accepted.provenance_id) == set(dr_facts.provenance_id)
    assert dr_facts.mhc_restriction.eq("HLA class II").all()
    assert dr_facts.assay_location_in_reference.nunique() == 8469
    assert dr_facts.mhc_allele_provenance.eq("curated_sample_typing").all()
    for label, count in _GROUPS.values():
        sample = dims.loc[label]
        assert sample.mhc_capture_locus == "HLA-DR"
        rows = dr_facts[dr_facts.sample_id.eq(sample.sample_id)]
        assert len(rows) == sample.n_rows == count
        assert rows.mhc_allele_set.eq(sample.mhc_allele_set).all()
        blood = label.startswith("PBMC_")
        assert sample.ip_antibody == ("tal1b5" if blood else "L243")
        assert ("GSE103643" in sample.condition_reference) == blood
        assert ("no donor match" in sample.condition_reference) == blood
        assert sample.sample_attribution == "curated_sample_label"
