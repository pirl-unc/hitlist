"""Class-level MS means, published scores and instrument/project coverage (#1400)."""

from pathlib import Path

import pandas as pd
import pytest

from hitlist import ms_experiments
from hitlist.builder import _drop_short_mhc2_rows
from hitlist.bundle_tables import build_samples_table, compute_sample_ids
from hitlist.dataset import dataset_snapshot
from hitlist.export import generate_observations_table
from hitlist.model_training import prepare_ms_training_data
from hitlist.ms_capture import attach_ms_captures, scope_sample_captures
from hitlist.ms_experiments import load_ms_acquisition_files, load_ms_experiment_evidence
from hitlist.observations import load_ms_observations
from hitlist.scanner import scan_partitioned_tables
from hitlist.training_corpus import export_training_corpus
from tests.test_training_corpus import _write_synthetic_bundle

_PMID = 31908851
_PROJECT = "PXD015646"


def _controls():
    path = Path(__file__).parent / "data/iedb_experiment_controls.csv"
    frame = scan_partitioned_tables("iedb", path, chunk_size=3)[0].to_pandas()
    assert len(frame) == 12
    frame = _drop_short_mhc2_rows(frame, "controls")
    frame["provenance_id"] = "observation:" + frame.assay_iri
    return frame


def _by_id(frame):
    return frame.set_index(frame.assay_iri.str.rsplit("/", n=1).str[-1].astype(int))


def test_score_rows_and_exclusion_ledger():
    all_rows = load_ms_experiment_evidence(_PMID, include_excluded=True)
    assert len(all_rows) == all_rows.score_id.nunique() == 150
    assert all_rows.assay_iri.nunique() == 137
    assert all_rows.groupby("page").size().to_dict() == {8: 54, 9: 45, 10: 51}
    assert not all_rows.training_eligible.any()
    excluded = all_rows[all_rows.exclusion_reason.ne("")]
    assert len(excluded) == 41 and excluded.assay_iri.nunique() == 40
    assert excluded.mhc_class.eq("II").all() and excluded.peptide.str.len().lt(12).all()
    holds = _by_id(excluded[excluded.modification_review_hold])
    assert holds.peptide_modifications.to_dict() == {6478040: "ACET:K3", 6517717: "ACET:K1"}
    assert holds.source_form.str.contains("(+43.99)", regex=False).all()
    scores = load_ms_experiment_evidence(_PMID)
    assert len(scores) == 109 and scores.assay_iri.nunique() == 97
    assert scores.groupby("mhc_class").assay_iri.nunique().to_dict() == {"I": 43, "II": 54}
    assert scores.score.gt(15).all() and scores.score_name.eq("PEAKS").all()
    assert scores.groupby("assay_iri").cytokine_pretreatment.nunique().eq(2).sum() == 5
    assert scores.groupby("assay_iri").material.nunique().eq(2).sum() == 4
    assert scores.project.notna().equals(scores.experiment.eq(4))
    assert not set(scores.assay_iri) & set(excluded.assay_iri)
    illustrated = _by_id(scores.dropna(subset=["spectral_example"]).drop_duplicates("assay_iri"))
    assert illustrated.spectral_example.str[-1].to_dict() == {
        6477979: "a",
        6477980: "b",
        6477985: "c",
        6478030: "d",
        6478032: "e",
    }
    assert illustrated.loc[6478030, "score"] == 49.14
    assert illustrated.loc[6478032, "score"] == 30.75
    scores.loc[0, "score"] = 0
    assert load_ms_experiment_evidence(_PMID).score.iloc[0] == 24.81
    with pytest.raises(ValueError, match="checksum"):
        spec = ms_experiments._reviews()[_PMID]["scores"]
        ms_experiments._read({**spec, "sha256": "bad"}, ["score_row"])


def test_coverage_does_not_expand_the_deposit():
    obs = load_ms_experiment_evidence(_PMID).drop_duplicates("assay_iri").copy()
    obs["ms_pep"] = obs["ms_qvalue"] = float("nan")
    attach_ms_captures(obs)
    assert len(obs) == 97
    assert obs.capture_accession_status.value_counts().to_dict() == {
        "complete": 56,
        "partial": 4,
        "outside": 37,
    }
    assert obs.capture_material.value_counts().to_dict() == {
        "live": 61,
        "inactivated": 32,
        "inactivated;live": 4,
    }
    assert obs.capture_instrument.value_counts().to_dict() == {
        "Orbitrap Fusion Lumos": 94,
        "TripleTOF 5600": 2,
        "TripleTOF 5600;Orbitrap Fusion Lumos": 1,
    }
    assert obs.capture_accession.notna().equals(obs.capture_accession_status.eq("complete"))
    assert obs.ms_pep.isna().all() and obs.ms_qvalue.isna().all()
    assert obs.capture_source_cells.str.split(";").map(len).sum() == 109
    assert obs.capture_clone.groupby(obs.mhc_class).first().to_dict() == {
        "I": "W6/32",
        "II": "L243",
    }


def test_inventory_has_two_fractions_and_no_treatment_links():
    files = load_ms_acquisition_files(_PMID)
    assert files.project.eq(_PROJECT).all() and files.experiment.eq(4).all()
    assert files.raw_file.nunique() == files.file_accession.nunique() == len(files) == 44
    assert files.source_name.nunique() == 12
    assert files.capture_clone.value_counts().to_dict() == {"W6/32": 24, "L243": 20}
    counts = files.groupby(["source_name", "technical_replicate"]).fraction_id.nunique()
    assert len(counts) == 22 and counts.eq(2).all()
    assert files.treatment_raw.eq("not available").all()
    assert "assay_iri" not in files and "raw_file" not in load_ms_experiment_evidence(_PMID)


def test_material_guards_and_duplicate_index():
    base = _controls()
    row = base.loc[base.assay_iri.str.endswith("/6478044")]
    mixed = pd.concat(
        [
            row,
            *[
                row.assign(**{key: value})
                for key, value in {
                    "pmid": 1,
                    "source": "cedar",
                    "reference_iri": "other",
                    "peptide_modifications": "OX:M3",
                    "peptide": "OTHER",
                    "mhc_class": "I",
                    "mhc_restriction": "other",
                    "assay_location_in_reference": "Table S2",
                    "reported_mhc_name_raw": "other",
                    "assay_method": "other",
                    "restriction_evidence": "experimental",
                    "qualitative_measurement": "Negative",
                    "is_predicted_restriction": False,
                }.items()
            ],
            row,
        ]
    ).assign(
        is_predicted_restriction=lambda df: df.is_predicted_restriction.astype("boolean").fillna(
            True
        )
    )
    for _ in range(2):
        attach_ms_captures(mixed)
        assert mixed.capture_experiments.notna().tolist() == [True] + [False] * 13 + [True]


def test_legacy_projections_and_class_specific_export(tmp_path):
    controls = _controls()
    controls["intervention_type"] = "infection"
    controls["condition_status"] = "annotated"
    controls["capture_status"] = "unresolved"
    controls.drop(columns="reported_mhc_name_raw").to_parquet(
        tmp_path / "mhc_ligand_ms_observations.parquet", index=False
    )
    with dataset_snapshot(directory=tmp_path):
        narrow = load_ms_observations(columns=["condition_status", "intervention_type"])
        assert narrow.eq("mixed").all().all()
        cols = ["assay_iri", "capture_experiments", "capture_accession", "capture_accession_status"]
        brief = load_ms_observations(columns=cols)
        view = generate_observations_table()
        pd.testing.assert_frame_equal(brief.astype("string"), view[cols].astype("string"))
    out = _by_id(view)
    assert len(out) == out.index.nunique() == 10
    assert out.loc[6477982, "capture_experiments"] == "1;2"
    assert out.loc[6477982, "capture_accession_status"] == "outside"
    assert out.loc[6477979, "capture_accession_status"] == "partial"
    assert out.loc[6477979, "capture_experiments"] == "3;4"
    assert out.loc[6477985, "capture_material"] == "inactivated;live"
    assert out.loc[[6477984, 6477987], "instrument"].eq("TripleTOF 5600").all()
    assert out.loc[[6477979, 6477982], "proteomics_accessions"].eq("").all()
    assert out.loc[6478032, "proteomics_accessions"] == _PROJECT
    assert out.loc[6478032, "fdr_min_pct"] == 10.37 and out.loc[6477982, "fdr_max_pct"] == 1.65
    assert out.loc[6478032, "ip_antibody"] == "L243" and out.loc[6477982, "ip_antibody"] == "W6/32"
    assert out.condition_infection.eq("").all()
    assert out.ms_qvalue.isna().all() and out.ms_pep.isna().all()


def test_reexport_preserves_parent_keys_and_prediction_exclusions(tmp_path):
    obs = _controls()
    obs["sample_id"] = compute_sample_ids(obs)
    samples = build_samples_table(obs)
    assert len(samples) == 2
    assert samples.set_index("mhc_class").fdr_min_pct.to_dict() == {"I": 1.65, "II": 10.37}
    stale = samples.assign(
        ip_antibody="W6/32;L243",
        instrument="Orbitrap Fusion Lumos;TripleTOF 5600",
        fdr="1.65%",
        fdr_min_pct=1.65,
        fdr_max_pct=1.65,
        condition_infection="Mycobacterium bovis BCG",
        condition_status="annotated",
        proteomics_accessions=_PROJECT,
    )
    bundle, pa, qms = _write_synthetic_bundle(tmp_path)
    obs.to_parquet(bundle / "mhc_ligand_ms_observations.parquet", index=False)
    stale.to_parquet(bundle / "samples.parquet", index=False)
    scope_sample_captures(stale)
    assert stale.set_index("mhc_class").fdr_min_pct.to_dict() == {"I": 1.65, "II": 10.37}
    dest = tmp_path / "corpus"
    export_training_corpus(
        dest, bundle_dir=bundle, processing_assays_file=pa, quantitative_ms_file=qms
    )
    dims = pd.read_parquet(dest / "samples.parquet")
    facts = pd.read_parquet(dest / "ms_presentation.parquet")
    assert dims.set_index("mhc_class").ip_antibody.to_dict() == {"I": "W6/32", "II": "L243"}
    assert dims.fdr_level.eq("peptide").all() and set(dims.fdr_tier) == {
        "moderate_le_5pct",
        "loose_gt_5pct",
    }
    assert dims.condition_status.eq("mixed").all() and dims.condition_infection.eq("").all()
    assert dims.instrument.eq("").all() and dims.proteomics_accessions.eq("").all()
    assert len(facts) == facts.assay_iri.nunique() == facts.capture_experiments.count() == 10
    assert facts.sample_id.tolist() == obs.sample_id.tolist()
    selection = prepare_ms_training_data(facts, allow_modified_peptides=True)
    assert selection.accepted.empty
    assert selection.excluded.exclusion_reason.eq("predicted_restriction_excluded").all()
