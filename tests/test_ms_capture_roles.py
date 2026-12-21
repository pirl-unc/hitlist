"""Role, class, species and material controls for the MS acquisition review (#1249)."""

from pathlib import Path

import pandas as pd
import pytest

from hitlist import observations
from hitlist.bundle_tables import build_samples_table
from hitlist.export import generate_observations_table
from hitlist.model_training import prepare_ms_training_data
from hitlist.ms_capture import (
    _membership_table,
    _reviews,
    _validate_roles,
    attach_ms_captures,
    scope_sample_captures,
)
from hitlist.training_corpus import export_training_corpus
from tests.test_training_corpus import _write_synthetic_bundle


def _obs(pmid, cls="II", species="Homo sapiens", **kw):
    return dict(pmid=pmid, mhc_class=cls, mhc_species=species, ip_antibody="stale", **kw)


def _evidence(clone):
    return "Elution with MHC specific antibody - " + clone


def test_scope_before_study_default_and_shared_panel():
    data = pd.DataFrame(
        [
            _obs(35051231, "I"),
            _obs(35051231),
            _obs(35051231, "II", "Mus musculus"),
            _obs(29557506, "I"),
            _obs(29557506),
            _obs(42228098),
            _obs(22299025),
            _obs(23386199, "II", "Mus musculus"),
            _obs(33725478, "II", "Mus musculus"),
            _obs(31599954, "II", "Mus musculus"),
            _obs(31599954, "I", "Mus musculus"),
            _obs(34932366, "I"),
            _obs(34932366),
            _obs(99999999),
            _obs(30573663),
            _obs(30573663, "II", "Mus musculus"),
            _obs(32157095, source="iedb"),
            _obs(32157095, source="supplement"),
            _obs(25548167, "I", source="systemhc_atlas"),
            _obs(25548167, "I", source="iedb"),
        ]
    )
    data["mhc_restriction_evidence_code"] = _evidence("Tu36")
    data["mhc_restriction_evidence_iri"] = None
    data["row_id"] = data.index
    data = data.sample(frac=1, random_state=31)
    data.index = [1] * len(data)
    attach_ms_captures(data, export=True)
    data = data.set_index("row_id").sort_index()
    assert data.ip_antibody.tolist() == [
        "W6/32",
        "IVA12",
        "",
        "W6/32",
        "L243;Tü39",
        "B7/21;SPV-L3;LB3.1",
        "Tü36",
        "NYRmI-A",
        "M5/114",
        "Y-3P",
        "20-8-4S;AF6-88.5.3",
        "W6/32",
        "IVA12",
        "stale",
        "LB3.1",
        "M5/114",
        "IVA12",
        "IVA12",
        "",
        "W6/32",
    ]
    assert data.mhc_restriction_evidence_iri.isna().all()
    assert data.mhc_restriction_evidence_code.eq(_evidence("Tu36")).all()
    assert data.at[1, "capture_reported_reagent"] == "HB145"
    assert data.at[1, "capture_hybridoma"] == "HB-145"
    assert data.at[9, "capture_hybridoma"] == "HB-183"
    assert data.at[4, "capture_status"] == "panel"
    assert pd.isna(data.at[4, "capture_order"])
    assert data.capture_order.dropna().tolist() == [1, 2]
    assert data.loc[[2, 18], "capture_status"].eq("unresolved").all()
    assert pd.isna(data.at[13, "capture_status"])


def test_no_single_antibody_from_matrix_quantification_or_alternatives():
    frame = pd.DataFrame(
        [
            _obs(37301199),
            _obs(31495665, "I", supplementary_file="abelin_2019_maptac_class1.csv"),
            _obs(31495665, supplementary_file="abelin_2019_dr_tissue.csv"),
            _obs(31495665, attributed_sample_label="PBMC_RG1248"),
            _obs(38923358, "I", cell_name="dendritic cell"),
            _obs(38923358, "I", cell_name="fibroblast"),
            _obs(25860507, "I", "Gallus gallus"),
            _obs(31848261, "I"),
            _obs(26740625),
            _obs(29317506),
            _obs(34357683, mhc_restriction="HLA-DQ"),
        ]
    )
    frame["instrument"] = "stale"
    frame["search_engine"] = "stale"
    frame["mhc_restriction_evidence_code"] = _evidence("W6/32")
    attach_ms_captures(frame, export=True)
    assert frame.ip_antibody.tolist() == [
        "",
        "",
        "",
        "tal1b5",
        "",
        "W6/32",
        "",
        "",
        "LB3.1",
        "LB3.1",
        "",
    ]
    assert frame.capture_tag.dropna().tolist() == ["Strep-tag II", "MAPTAC", "Strep-tag"]
    assert frame.at[4, "capture_matrix"] == "Strep-Tactin XT 4Flow"
    assert frame.at[6, "capture_alternatives"] == "F21-2;F21-21"
    assert frame.instrument.iloc[7:].tolist() == ["", "Q Exactive", "TripleTOF 5600+", ""]
    assert frame.at[9, "search_engine"] == "ProteinPilot 5"


@pytest.mark.integration
def test_shared_identifiers_report_both_sheets_but_keep_one_assay():
    spec = _reviews()[32387766]["membership"]
    table = _membership_table(spec["file"], spec["sha256"])
    assert len(table) == 41358
    bb = table.source_cells.str.contains("FDR5_BB72!")
    pan = table.source_cells.str.contains("FDR5_w632!")
    assert (bb.sum(), pan.sum(), (bb & pan).sum()) == (22063, 23127, 3832)
    with pytest.raises(ValueError, match="checksum"):
        _membership_table(spec["file"], "0" * 64)
    row = _obs(
        32387766,
        "I",
        assay_iri="http://www.iedb.org/assay/13762947",
        peptide="KLQNLNIFL",
        peptide_modifications="",
        mhc_restriction_evidence_code=_evidence("BB7.2"),
    )
    df = pd.DataFrame(
        [
            row,
            {**row, "peptide": "AAAAAAAAA"},
            {**row, "peptide_modifications": "OX:M1"},
            {**row, "assay_iri": "https://example.org/" + row["assay_iri"]},
            {**row, "mhc_restriction_evidence_code": _evidence("W6/32")},
            {**row, "mhc_class": "II"},
        ]
    )
    attach_ms_captures(df, export=True)
    assert df.capture_source_cells.dropna().tolist() == [
        "FDR1_BB72!A2;FDR1_w632!A5718;FDR5_BB72!A2;FDR5_w632!A6218"
    ]
    assert df.ip_antibody.tolist() == ["BB7.2", "", "", "", "", ""]


def test_source_materials_keep_all_named_lines_once():
    text = "The epitope was eluted from the JTD 5000, K562-DPB1*04:01, and WEW 12494 cell lines using the pan-HLA-DP Ab B7/21."
    df = pd.DataFrame(
        [
            _obs(32350084, cell_name="B cell", assay_comments=t)
            for t in (text, text.replace("JTD 5000", "unknown material"))
        ]
    )
    attach_ms_captures(df, export=True)
    assert df.ip_antibody.tolist() == ["B7/21", "B7/21"]
    assert df.capture_source_materials.dropna().tolist() == ["JTD 5000;K562-DPB1*04:01;WEW 12494"]
    assert df.capture_material.dropna().tolist() == ["EBV-LCL;K562"]


def test_source_code_locus_and_mixed_parent_consensus(tmp_path: Path, monkeypatch):
    rows = []
    for pmid, locus, clone in [
        (40684438, "DR", "LB3.1"),
        (40684438, "DQ", "SPVL3"),
        (34357683, "DP", "B7/21"),
        (34357683, "DR", "SPVL3"),
    ]:
        uid = str(len(rows) + 1)
        rows.append(
            _obs(
                pmid,
                source="iedb",
                mhc_restriction="HLA-" + locus,
                peptide="DRVTQSPPLKLE",
                mhc_allele_set="",
                mhc_allele_provenance="unmatched",
                assay_iri="http://www.iedb.org/assay/" + uid,
                provenance_id="observation:" + uid,
                assay_method="cellular MHC/mass spectrometry",
                qualitative_measurement="Positive",
                response_measured="ligand presentation",
                mhc_restriction_evidence_code=_evidence(clone),
            )
        )
    obs = pd.DataFrame(rows).drop(columns="ip_antibody")
    samples = build_samples_table(obs)
    assert len(samples) == 2 and samples.ip_antibody.eq("").all()
    obs["sample_id"] = obs.pmid.map(samples.set_index("pmid").sample_id)
    bundle, pa, qms = _write_synthetic_bundle(tmp_path)
    path = bundle / "mhc_ligand_ms_observations.parquet"
    obs.to_parquet(path, index=False)
    samples["ip_antibody"] = "stale"
    samples.to_parquet(bundle / "samples.parquet", index=False)
    monkeypatch.setattr(observations, "observations_path", lambda: path)
    wanted = ["LB3.1", "SPV-L3", "B7/21", ""]
    projected = observations.load_observations(columns=["capture_clone"])
    assert projected.capture_clone.fillna("").tolist() == wanted
    full = generate_observations_table()
    assert full.ip_antibody.tolist() == wanted
    assert full.capture_order.dropna().tolist() == [1, 2]
    dest = tmp_path / "corpus"
    export_training_corpus(
        dest, bundle_dir=bundle, processing_assays_file=pa, quantitative_ms_file=qms
    )
    dims = pd.read_parquet(dest / "samples.parquet")
    facts = pd.read_parquet(dest / "ms_presentation.parquet")
    assert dims.ip_antibody.eq("").all()
    assert facts.sample_id.tolist() == obs.sample_id.tolist()
    assert facts.capture_clone.fillna("").tolist() == wanted
    selected = prepare_ms_training_data(facts, mhc_class="II")
    assert selected.excluded.capture_clone.fillna("").tolist() == wanted
    assert selected.accepted.empty
    scope_sample_captures(dims, observations=obs.iloc[[2]])
    assert dims.loc[dims.pmid.eq(34357683), "ip_antibody"].tolist() == ["B7/21"]


def test_duplicate_or_incomplete_roles_rejected():
    study = _reviews()[29557506]
    for rule in [study["rules"][0], {"class": "II", "species": "Homo sapiens", "tag": "alone"}]:
        with pytest.raises(ValueError, match="capture rule"):
            _validate_roles({29557506: {**study, "rules": [*study["rules"], rule]}})
