"""Keep mixed capture evidence below the specimen grain (#1463, #1661)."""

import pandas as pd
import pytest

from hitlist import observations
from hitlist.bundle_tables import build_samples_table, compute_sample_ids
from hitlist.curation import load_pmid_overrides
from hitlist.export import generate_observations_table
from hitlist.model_training import prepare_ms_training_data
from hitlist.ms_capture import CAPTURE_COLUMNS, attach_ms_captures, validate_capture_stages
from hitlist.scanner import scan, scan_partitioned_tables
from hitlist.training_corpus import export_training_corpus
from tests.test_scanner import _write_tiny_iedb_csv
from tests.test_training_corpus import _write_synthetic_bundle

_PMID = 41315082
_ECO = "http://purl.obolibrary.org/obo/ECO_"
_T1D = "type 1 diabetes mellitus"
_STUDY = "MSV000096258"
_CONFLICT = "MSV000100384"
_TREATMENT = "The epitope was identified in TNFa and TNFa+NAC treated cells."


def _source(path):
    rows = []
    # Same synthetic material on every row. Matching on peptide or row order
    # would silently put different captures on the same assay.
    for number, name, disease, location, clone, eco in [
        (29891851, "HLA-DQ", _T1D, "Figure 1", "1a3", ""),
        (29895177, "HLA-DR", _T1D, _STUDY, "L243", _ECO + "0008064"),
        (29891852, "HLA-DQ", "healthy", _STUDY, "1a3", ""),
        (29892672, "HLA-DR", "healthy", _STUDY, "L243", _ECO + "0008064"),
        (29897807, "H2-IAg7", "", _CONFLICT, "AG2.42.7", _ECO + "0008047"),
    ]:
        row = [""] * 30
        row[0] = f"http://www.iedb.org/assay/{number}"
        row[2] = str(_PMID)
        row[5] = "DRVTQSPPLKLE"
        mouse = not disease
        row[6:9] = ["Mus musculus" if mouse else "Homo sapiens"] * 3
        row[11] = disease
        row[14] = "Positive"
        row[15:18] = [_TREATMENT, "spleen", "dendritic cell"] if mouse else ["", "blood", "PBMC"]
        row[19:21] = [name, "II"]
        row[22:24] = ["cellular MHC/mass spectrometry", "ligand presentation"]
        row[27:] = [location, "Elution with MHC specific antibody - " + clone, eco]
        rows.append(row)
    _write_tiny_iedb_csv(
        path,
        rows,
        extra_fields=[
            "Assay | Location of assay data in reference",
            "MHC Restriction | Evidence Code",
            "MHC Restriction | Evidence IRI",
        ],
    )
    return path


def test_capture_stages_shuffled_missing_and_conflicting_evidence(tmp_path):
    src = _source(tmp_path / "iedb.csv")
    direct = scan(iedb_path=src, mhc_species=None)
    obs = scan_partitioned_tables("iedb", src, chunk_size=1)[0].to_pandas()
    assert (
        obs.mhc_restriction_evidence_iri.fillna("").tolist()
        == direct.mhc_restriction_evidence_iri.fillna("").tolist()
    )
    broken = pd.concat([obs.iloc[[0]]] * 6, ignore_index=True)
    for i, (field, value) in enumerate(
        [
            ("assay_iri", None),
            ("assay_iri", "http://www.iedb.org/assay/11"),
            ("mhc_restriction", "HLA-DR"),
            ("mhc_species", "Mus musculus"),
            ("mhc_restriction_evidence_code", None),
            ("assay_location_in_reference", _CONFLICT),
        ]
    ):
        broken.loc[i, field] = value
    mixed = pd.concat([obs, broken]).sample(frac=1, random_state=37)
    attach_ms_captures(mixed)
    assert mixed.capture_id.nunique() == mixed.capture_id.count() == 5
    assert mixed.capture_clone.value_counts().to_dict() == {"1a3": 2, "L243": 2, "AG2.42.7": 1}
    attach_ms_captures(obs)
    assert set(mixed.capture_id.dropna()) == set(obs.capture_id)
    assert obs.capture_order.tolist() == [1, 2, 1, 2, 1]
    assert obs.capture_catalog.astype("string").fillna("").tolist() == [
        "H262",
        "H261",
        "H262",
        "H261",
        "",
    ]
    assert obs.capture_accession_status.tolist() == [
        "study_only",
        "reported",
        "reported",
        "reported",
        "reported_conflict",
    ]
    assert obs.capture_accession.eq(_STUDY).all()
    assert obs.mhc_restriction_evidence_iri.isna().tolist() == [True, False, True, False, False]
    assert obs.capture_treatments.iloc[:4].isna().all()
    assert obs.capture_treatments.iloc[4] == "TNFa;TNFa+NAC"
    assert pd.isna(obs.capture_pooling.iloc[4])
    assert obs.capture_pooling.iloc[:4].eq("cohort_and_timepoint").all()
    assert obs.reported_mhc_name_raw.iloc[4] == "H2-IAg7"
    assert obs.assay_location_in_reference.iloc[4] == _CONFLICT
    stages = load_pmid_overrides()[_PMID]["ms_capture_stages"]
    with pytest.raises(ValueError, match="Ambiguous"):
        validate_capture_stages([*stages, {**stages[0], "stage": "duplicate"}])


def test_stored_sample_defaults_and_capture_round_trip(tmp_path, monkeypatch):
    src = _source(tmp_path / "iedb.csv")
    obs = scan(iedb_path=src, mhc_species=None)
    obs["source"] = "iedb"
    obs["provenance_id"] = "observation:" + obs.assay_iri
    obs["sample_id"] = compute_sample_ids(obs)
    samples = build_samples_table(obs)
    assert len(samples) == 3
    assert obs.sample_id.iloc[0] == obs.sample_id.iloc[1] != obs.sample_id.iloc[2]
    assert obs.sample_id.iloc[2] == obs.sample_id.iloc[3]
    assert samples[samples.mhc_species.eq("Homo sapiens")].ip_antibody.eq("").all()
    # Simulate the legacy single-antibody sample dimension.
    samples["ip_antibody"] = "L243"
    bundle, pa, qms = _write_synthetic_bundle(tmp_path)
    path = bundle / "mhc_ligand_ms_observations.parquet"
    obs.to_parquet(path, index=False)
    samples.to_parquet(bundle / "samples.parquet", index=False)
    monkeypatch.setattr(observations, "observations_path", lambda: path)
    assert observations.load_observations(columns=["capture_clone"]).capture_clone.tolist() == [
        "1a3",
        "L243",
        "1a3",
        "L243",
        "AG2.42.7",
    ]
    view = generate_observations_table(exclude_non_peptide_ligand=False)
    assert view.ip_antibody.tolist() == ["1a3", "L243", "1a3", "L243", "AG2.42.7"]
    assert view.mhc_capture_locus.tolist() == ["HLA-DQ", "HLA-DR", "HLA-DQ", "HLA-DR", "H2-IA"]
    dest = tmp_path / "corpus"
    export_training_corpus(
        dest, bundle_dir=bundle, processing_assays_file=pa, quantitative_ms_file=qms
    )
    facts = pd.read_parquet(dest / "ms_presentation.parquet")
    dims = pd.read_parquet(dest / "samples.parquet")
    assert dims.ip_antibody.tolist().count("") == 2
    assert dims.ip_antibody.tolist().count("AG2.42.7") == 1
    assert facts.sample_id.tolist() == obs.sample_id.tolist()
    assert facts.mhc_restriction_evidence_iri.isna().sum() == 2
    assert facts.capture_id.nunique() == 5
    assert facts.capture_treatments.notna().sum() == 1
    selection = prepare_ms_training_data(facts, mhc_class="II", species=None)
    assert selection.accepted.capture_clone.tolist() == ["AG2.42.7"]
    assert len(selection.excluded) == 4
    assert selection.excluded.exclusion_reason.eq("unresolved_mhc_candidates").all()
    for column in CAPTURE_COLUMNS:
        assert column in selection.accepted and column in selection.excluded
