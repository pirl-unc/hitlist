import json

import pandas as pd
import pytest

from hitlist.evidence_bundle import (
    verify_evidence_bundle,
    write_cta_evidence_bundle,
    write_tissue_blacklist_bundle,
)
from tests import test_cta_expression, test_tissue_blacklist, test_training_bundle

reference = test_cta_expression.reference
atlas_dir = test_tissue_blacklist.atlas_dir
built_index = test_training_bundle.built_index


def rehash(directory, filename):
    from hitlist.provenance import file_digest

    path = directory / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["artifacts"][filename] = file_digest(directory / filename)
    path.write_text(json.dumps(manifest))


@pytest.fixture
def mapped_index(built_index):
    from hitlist.mappings import _mapping_artifact_contract, _obs_fingerprint

    rows = []
    for gene, protein in [("G1", "P1"), ("G4", "P4")]:
        rows.append(
            {
                "peptide": "SLYNTVATL",
                "gene_id": gene,
                "gene_name": "PRAME" if gene == "G1" else "ACTB",
                "protein_id": protein,
                "transcript_id": "T1" if gene == "G1" else "T4",
                "is_canonical_transcript": True,
                "gene_biotype": "protein_coding",
                "position": 0,
                "n_flank": "",
                "c_flank": "",
                "proteome": "Homo sapiens",
                "proteome_source": "ensembl",
            }
        )
    pd.DataFrame(rows).to_parquet(built_index / "peptide_mappings.parquet", index=False)
    metadata = {
        "observations": _obs_fingerprint(),
        "contract": _mapping_artifact_contract(
            release=112, use_uniprot=False, fetch_missing=True, flank=15
        ),
        "unavailable_proteomes": [],
    }
    (built_index / "peptide_mappings_meta.json").write_text(json.dumps(metadata))
    return built_index


def test_blacklist_bundle_is_standalone_reproducible_and_tamper_evident(atlas_dir, tmp_path):
    target = tmp_path / "blacklist"
    write_tissue_blacklist_bundle(target, atlas_dir=atlas_dir)
    manifest = verify_evidence_bundle(target)
    assert manifest["kind"] == "tissue_blacklist"
    assert (target / "forbidden_sequences.txt").read_text() == "SLYNTVATL\n"
    assert manifest["policy"]["hla_filter"] is None
    assert manifest["policy"]["tissue_status"] == "nonmalignant"
    with pytest.raises(FileExistsError):
        write_tissue_blacklist_bundle(target, atlas_dir=atlas_dir)
    (target / "forbidden_sequences.txt").write_text("TAMPER\n")
    with pytest.raises(ValueError, match="artifact mismatch"):
        verify_evidence_bundle(target)


def test_expression_bundle_preserves_shared_mapping_and_raw_contributors(
    mapped_index, reference, atlas_dir, tmp_path
):
    expression = tmp_path / "expression.tsv"
    expression.write_text("gene\ttpm\nPRAME\t10\nMAGEA3\t20\n")
    target = tmp_path / "evidence"
    write_cta_evidence_bundle(
        target, expression, atlas_dir=atlas_dir, id_column="gene", tpm_column="tpm"
    )
    manifest = verify_evidence_bundle(target)
    assert manifest["kind"] == "cta_expression"
    peptides = pd.read_parquet(target / "peptides.parquet")
    assert peptides.iloc[0].blacklisted
    assert peptides.iloc[0].has_non_cta_match
    assert not peptides.iloc[0].cta_specific
    assert peptides.iloc[0].avoid_sequence
    assert len(pd.read_parquet(target / "presentation.parquet")) == 2
    assert len(pd.read_parquet(target / "contributors.parquet")) == 3
    assert set(pd.read_parquet(target / "mappings.parquet").gene_id) == {"G1", "G4"}
    assert len(pd.read_parquet(target / "expression.parquet")) == 2


def test_stale_index_fails_before_creating_bundle(mapped_index, reference, atlas_dir, tmp_path):
    expression = tmp_path / "expression.tsv"
    expression.write_text("gene\ttpm\nPRAME\t10\n")
    (mapped_index / "peptide_mappings_meta.json").unlink()
    with pytest.raises(ValueError, match="mapping"):
        write_cta_evidence_bundle(
            tmp_path / "bad", expression, atlas_dir=atlas_dir, id_column="gene", tpm_column="tpm"
        )
    assert not (tmp_path / "bad").exists()


def test_verifier_rejects_changed_raw_source_link_even_with_refreshed_hash(atlas_dir, tmp_path):
    target = tmp_path / "blacklist"
    write_tissue_blacklist_bundle(target, atlas_dir=atlas_dir)
    evidence = pd.read_parquet(target / "tissue_evidence.parquet")
    evidence.loc[0, "source_record_id"] = "invented:row"
    evidence.to_parquet(target / "tissue_evidence.parquet", index=False)
    rehash(target, "tissue_evidence.parquet")
    with pytest.raises(ValueError, match="source"):
        verify_evidence_bundle(target)


def test_verifier_rejects_expression_relationship_tampering(
    mapped_index, reference, atlas_dir, tmp_path
):
    expression = tmp_path / "expression.tsv"
    expression.write_text("gene\ttpm\nPRAME\t10\n")
    target = tmp_path / "evidence"
    write_cta_evidence_bundle(
        target, expression, atlas_dir=atlas_dir, id_column="gene", tpm_column="tpm"
    )
    links = pd.read_parquet(target / "expression_mappings.parquet")
    links.loc[0, "expression_tpm"] = 9000
    links.to_parquet(target / "expression_mappings.parquet", index=False)
    rehash(target, "expression_mappings.parquet")
    with pytest.raises(ValueError, match="expression"):
        verify_evidence_bundle(target)


def test_longer_candidate_containing_forbidden_sequence_is_avoided(monkeypatch):
    from hitlist import cta_expression
    from hitlist.evidence_bundle import _peptide_summary
    from hitlist.tissue_blacklist import build_tissue_blacklist
    from tests.test_tissue_blacklist import observation

    monkeypatch.setattr(cta_expression, "_canonical_mapping_gene", lambda x: x)
    mappings = pd.DataFrame(
        [
            {
                "peptide": "ASLYNTVATLK",
                "gene_id": "G1",
                "protein_id": "P1",
                "transcript_id": "T1",
                "proteome": "Homo sapiens",
            }
        ]
    )
    risk, _ = build_tissue_blacklist(pd.DataFrame([observation("D1"), observation("D2")]))
    summary, _ = _peptide_summary(mappings, {"G1"}, pd.DataFrame(columns=["peptide"]), risk)
    row = summary.iloc[0]
    assert row.cta_specific
    assert not row.blacklisted  # the longer peptide itself was not observed
    assert row.contains_blacklisted_sequence and row.avoid_sequence
    assert json.loads(row.blacklist_matches) == ["SLYNTVATL"]


def test_empty_selection_keeps_global_blacklist(mapped_index, reference, atlas_dir, tmp_path):
    expression = tmp_path / "expression.tsv"
    expression.write_text("gene\ttpm\nMAGEA3\t10\n")
    target = tmp_path / "empty"
    write_cta_evidence_bundle(
        target, expression, atlas_dir=atlas_dir, id_column="gene", tpm_column="tpm"
    )
    assert pd.read_parquet(target / "peptides.parquet").empty
    assert pd.read_parquet(target / "presentation.parquet").empty
    assert (target / "forbidden_sequences.txt").read_text() == "SLYNTVATL\n"


def test_non_ms_rows_remain_auditable_but_never_count_as_presentation(
    mapped_index, reference, atlas_dir, tmp_path, monkeypatch
):
    from hitlist import export

    original = export.generate_training_table

    def non_ms(**kwargs):
        frame = original(**kwargs)
        frame["assay_method"] = frame.assay_method.astype("string")
        frame.loc[frame.index[0], "assay_method"] = "fluorescence"
        return frame

    monkeypatch.setattr(export, "generate_training_table", non_ms)
    expression = tmp_path / "expression.tsv"
    expression.write_text("gene\ttpm\nPRAME\t10\n")
    target = tmp_path / "evidence"
    write_cta_evidence_bundle(
        target, expression, atlas_dir=atlas_dir, id_column="gene", tpm_column="tpm"
    )
    assert len(pd.read_parquet(target / "presentation.parquet")) == 1
    rejected = pd.read_parquet(target / "excluded_observations.parquet")
    assert rejected.assay_method.tolist() == ["fluorescence"]
    assert len(pd.read_parquet(target / "contributors.parquet")) == 3
    assert pd.read_parquet(target / "peptides.parquet").iloc[0].n_ms_observations == 1


def test_input_change_during_verification_prevents_publication(
    mapped_index, reference, atlas_dir, tmp_path, monkeypatch
):
    from hitlist import evidence_bundle

    expression = tmp_path / "expression.tsv"
    expression.write_text("gene\ttpm\nPRAME\t10\n")
    original = evidence_bundle.verify_evidence_bundle

    def change_input(path):
        result = original(path)
        expression.write_text("gene\ttpm\nPRAME\t999\n")
        return result

    monkeypatch.setattr(evidence_bundle, "verify_evidence_bundle", change_input)
    with pytest.raises(ValueError, match="inputs changed"):
        write_cta_evidence_bundle(
            tmp_path / "changed",
            expression,
            atlas_dir=atlas_dir,
            id_column="gene",
            tpm_column="tpm",
        )
    assert not (tmp_path / "changed").exists()
    assert not list(tmp_path.glob(".changed-*"))


def test_blacklist_cli_round_trip(atlas_dir, tmp_path, monkeypatch, capsys):
    import sys

    from hitlist.cli import main

    target = tmp_path / "cli-bundle"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "hitlist",
            "export",
            "tissue-blacklist",
            "--atlas-dir",
            str(atlas_dir),
            "--bundle",
            str(target),
        ],
    )
    main()
    monkeypatch.setattr(sys, "argv", ["hitlist", "verify-evidence-bundle", str(target)])
    main()
    assert "Verified tissue_blacklist bundle" in capsys.readouterr().out


def test_negative_assay_and_unknown_modality_are_not_positive_ms():
    from hitlist.evidence_bundle import _positive_ms

    rows = pd.DataFrame(
        {
            "assay_method": ["mass spectrometry", "mass spectrometry", "", "", "fluorescence"],
            "qualitative_measurement": ["Positive", "Negative", "", "", "Positive"],
            "source": ["iedb", "iedb", "supplement", "iedb", "supplement"],
        }
    )
    assert _positive_ms(rows).tolist() == [True, False, True, False, False]


def test_verification_uses_captured_tissue_policy_after_installed_policy_changes(
    mapped_index, reference, atlas_dir, tmp_path, monkeypatch
):
    from hitlist import export, tissue_blacklist

    original = export.generate_training_table

    def essential_tissue(**kwargs):
        frame = original(**kwargs)
        frame["source_tissue"] = "Heart"
        frame["src_healthy_tissue"] = True
        frame["src_cell_line"] = False
        return frame

    monkeypatch.setattr(export, "generate_training_table", essential_tissue)
    expression = tmp_path / "expression.tsv"
    expression.write_text("gene\ttpm\nPRAME\t10\n")
    target = tmp_path / "portable"
    write_cta_evidence_bundle(
        target, expression, atlas_dir=atlas_dir, id_column="gene", tpm_column="tpm"
    )
    assert (
        pd.read_parquet(target / "peptides.parquet")
        .iloc[0]
        .n_unresolved_essential_tissue_observations
        == 2
    )
    changed_policy = tissue_blacklist.tissue_blacklist_policy()
    changed_policy["tissue_groups"]["heart"] = ["Myocardium"]
    monkeypatch.setattr(tissue_blacklist, "tissue_blacklist_policy", lambda: changed_policy)
    verify_evidence_bundle(target)


def test_cta_cli_uses_defaults_and_records_resolved_input(
    mapped_index, reference, atlas_dir, tmp_path, monkeypatch, capsys
):
    import sys

    from hitlist.cli import main

    monkeypatch.chdir(tmp_path)
    (tmp_path / "expression.tsv").write_text("gene\tTPM\nPRAME\t10\n")
    target = tmp_path / "defaults"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "hitlist",
            "export",
            "cta-evidence",
            "--atlas-dir",
            str(atlas_dir),
            "--bundle",
            str(target),
        ],
    )
    main()
    manifest = verify_evidence_bundle(target)
    assert all(manifest["expression"]["inferred_inputs"].values())
    assert manifest["expression"]["id_column"] == "gene"
    assert manifest["expression"]["tpm_column"] == "TPM"
    assert "ID=gene; TPM=TPM" in capsys.readouterr().out
    assert pd.read_parquet(target / "expression_mappings.parquet").expression_tpm.tolist() == [10]


def test_bundle_api_infers_columns_from_explicit_file(mapped_index, reference, atlas_dir, tmp_path):
    path = tmp_path / "patient.csv"
    path.write_text("gene,TPM\nPRAME,10\n")
    target = tmp_path / "api"
    write_cta_evidence_bundle(target, path, atlas_dir=atlas_dir)
    manifest = verify_evidence_bundle(target)
    assert manifest["expression"]["inferred_inputs"] == {
        "path": False,
        "id_column": True,
        "tpm_column": True,
        "level": True,
    }


def test_ms_policy_version_is_explicit_and_legacy_bundles_remain_verifiable(
    mapped_index, reference, atlas_dir, tmp_path
):
    expression = tmp_path / "expression.tsv"
    expression.write_text("gene\ttpm\nPRAME\t10\n")
    target = tmp_path / "evidence"
    write_cta_evidence_bundle(
        target, expression, atlas_dir=atlas_dir, id_column="gene", tpm_column="tpm"
    )
    path = target / "manifest.json"
    manifest = json.loads(path.read_text())
    assert manifest.pop("ms_policy_version") == 3
    path.write_text(json.dumps(manifest))
    verify_evidence_bundle(target)
    manifest["ms_policy_version"] = 999
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Unsupported MS evidence policy"):
        verify_evidence_bundle(target)


@pytest.mark.parametrize("built_index", [True], indirect=True)
def test_built_structural_evidence_is_exported_with_contributors(
    mapped_index, reference, atlas_dir, tmp_path
):
    expression = tmp_path / "expression.tsv"
    expression.write_text("gene\ttpm\nPRAME\t10\n")
    target = tmp_path / "evidence"
    write_cta_evidence_bundle(
        target, expression, atlas_dir=atlas_dir, id_column="gene", tpm_column="tpm"
    )
    manifest = verify_evidence_bundle(target)
    assert manifest["ms_policy_version"] == 3
    assert len(pd.read_parquet(target / "presentation.parquet")) == 2
    excluded = pd.read_parquet(target / "excluded_observations.parquet")
    assert excluded.assay_modality.tolist() == ["structural"]
    assert excluded.evidence_kind.tolist() == ["other"]
    assert excluded.assay_iri.tolist() == ["http://iedb.org/assay/3"]
    assert len(pd.read_parquet(target / "contributors.parquet")) == 4
    assert pd.read_parquet(target / "peptides.parquet").iloc[0].n_ms_observations == 2


@pytest.mark.parametrize("policy_version", [1, 2, 3])
def test_unknown_outcome_new_admission_and_saved_policy_replay(
    mapped_index, reference, atlas_dir, tmp_path, monkeypatch, policy_version
):
    from hitlist import evidence_bundle, export
    from hitlist.assays import ANNOTATION_COLUMNS

    original = export.generate_training_table

    def unknown(**kwargs):
        frame = original(**kwargs)
        frame["qualitative_measurement"] = "unknown"
        return frame

    monkeypatch.setattr(export, "generate_training_table", unknown)
    expression = tmp_path / "expression.tsv"
    expression.write_text("gene\tTPM\nPRAME\t10\n")
    target = tmp_path / "evidence"
    # Simulate an export with the historical admission contract. Then remove
    # new annotations, so replay cannot depend on a current derived flag.
    with monkeypatch.context() as saved:
        saved.setattr(evidence_bundle, "MS_POLICY_VERSION", policy_version)
        if policy_version < 3:
            saved.setattr(evidence_bundle, "_positive_ms", evidence_bundle._modality_positive_ms)
        write_cta_evidence_bundle(target, expression, atlas_dir=atlas_dir)
    presentation = pd.read_parquet(target / "presentation.parquet")
    excluded = pd.read_parquet(target / "excluded_observations.parquet")
    assert len(presentation) == (2 if policy_version < 3 else 0)
    assert len(excluded) == (0 if policy_version < 3 else 2)
    assert len(pd.read_parquet(target / "contributors.parquet")) == 3
    if policy_version < 3:
        presentation.drop(columns=list(ANNOTATION_COLUMNS)).to_parquet(
            target / "presentation.parquet", index=False
        )
        rehash(target, "presentation.parquet")
    else:
        assert excluded.ms_outcome_status.tolist() == ["unestablished"] * 2
        assert excluded.exclusion_reason.tolist() == ["unestablished_ms_outcome"] * 2
    assert verify_evidence_bundle(target)["ms_policy_version"] == policy_version
    if policy_version < 3:
        path = target / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["ms_policy_version"] = 3
        path.write_text(json.dumps(manifest))
        with pytest.raises(ValueError, match="Non-MS evidence"):
            verify_evidence_bundle(target)
    else:
        excluded["exclusion_reason"] = "invented"
        excluded.to_parquet(target / "excluded_observations.parquet", index=False)
        rehash(target, "excluded_observations.parquet")
        with pytest.raises(ValueError, match="MS exclusion reasons"):
            verify_evidence_bundle(target)


@pytest.mark.parametrize("built_index", [False, True], indirect=True)
def test_archived_pre_applicability_cta_bundle_verifies_offline_and_partial_applicability_fails(
    mapped_index, reference, atlas_dir, tmp_path
):
    from hitlist.lineage import APPLICABILITY_COLUMNS
    from hitlist.provenance import file_digest

    def strip_to_pre_2_1_18(directory):
        for name in ("presentation.parquet", "excluded_observations.parquet"):
            frame = pd.read_parquet(directory / name)
            assert "assay_method" in frame.columns
            frame.drop(columns=[c for c in APPLICABILITY_COLUMNS if c in frame.columns]).to_parquet(
                directory / name, index=False
            )
            rehash(directory, name)
        identities = pd.read_parquet(directory / "identities.parquet")
        identities.drop(
            columns=[c for c in ("assay_method", *APPLICABILITY_COLUMNS) if c in identities.columns]
        ).to_parquet(directory / "identities.parquet", index=False)
        manifest_path = directory / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["coverage"].pop("applicability", None)
        manifest["artifacts"]["identities.parquet"] = file_digest(directory / "identities.parquet")
        manifest_path.write_text(json.dumps(manifest))

    # 1. Nonempty archived pre-2.1.18 bundle (both MS-only and MS + excluded other_assays).
    expression = tmp_path / "expression.tsv"
    expression.write_text("gene\ttpm\nPRAME\t10\n")
    archived = tmp_path / "archived"
    write_cta_evidence_bundle(
        archived, expression, atlas_dir=atlas_dir, id_column="gene", tpm_column="tpm"
    )
    strip_to_pre_2_1_18(archived)
    verified = verify_evidence_bundle(archived)
    assert "applicability" not in verified["coverage"]

    # 2. Empty-selection archived pre-2.1.18 bundle.
    empty_expr = tmp_path / "empty_expression.tsv"
    empty_expr.write_text("gene\ttpm\nMAGEA3\t10\n")
    archived_empty = tmp_path / "archived_empty"
    write_cta_evidence_bundle(
        archived_empty, empty_expr, atlas_dir=atlas_dir, id_column="gene", tpm_column="tpm"
    )
    strip_to_pre_2_1_18(archived_empty)
    verified_empty = verify_evidence_bundle(archived_empty)
    assert "applicability" not in verified_empty["coverage"]

    # 3. Partial applicability columns (or applicability present in observations/manifest
    # while stripped from identities) must fail verification.
    partial = tmp_path / "partial"
    write_cta_evidence_bundle(
        partial, expression, atlas_dir=atlas_dir, id_column="gene", tpm_column="tpm"
    )
    pd.read_parquet(partial / "identities.parquet").drop(
        columns=["donor_applicability"]
    ).to_parquet(partial / "identities.parquet", index=False)
    rehash(partial, "identities.parquet")
    with pytest.raises(ValueError, match="Incomplete applicability columns"):
        verify_evidence_bundle(partial)


def test_cta_policy_defaults_to_antigens_and_archived_legacy_manifests_verify(
    mapped_index, reference, atlas_dir, tmp_path
):
    """#1274: default CTA policy is now oncoref.antigens; archived pre-2.1.24,
    legacy, and cta_selection manifests remain verifiable offline."""
    expression = tmp_path / "expression.tsv"
    expression.write_text("gene\ttpm\nPRAME\t10\n")
    target = tmp_path / "default-policy"
    write_cta_evidence_bundle(
        target, expression, atlas_dir=atlas_dir, id_column="gene", tpm_column="tpm"
    )
    manifest = verify_evidence_bundle(target)
    policy = manifest["expression"]["cta_policy"]
    assert policy["selector"] == "antigens"
    assert policy["provider"] == "oncoref.antigens"
    assert policy["species"] == "human"
    assert policy["policy_id"] == "oncoref.target-selection.test"
    assert policy["implicit_upgrade"] is False
    assert policy["observed_peptide_blacklist_independent"] is True
    assert "has_policy_unsafe_match" in pd.read_parquet(target / "peptides.parquet").columns

    # Simulate an archived historical legacy bundle (no policy_unsafe columns on peptides).
    peptides = pd.read_parquet(target / "peptides.parquet").drop(
        columns=["has_policy_unsafe_match", "policy_categories"]
    )
    peptides.to_parquet(target / "peptides.parquet", index=False)
    rehash(target, "peptides.parquet")
    manifest_path = target / "manifest.json"
    archived_legacy = json.loads(manifest_path.read_text())
    archived_legacy["expression"]["cta_policy"] = {
        "selector": "legacy",
        "definition": "strict",
        "provider": "oncoref.cta",
        "policy_id": "oncoref.cta.legacy.strict",
        "reference_id": "",
        "source_snapshot_id": "",
        "oncoref_version": "1.65.0",
        "n_cta_genes": len(archived_legacy["expression"]["cta_gene_ids"]),
        "n_unsafe_genes": None,
        "unsafe_gene_ids": None,
        "unsafe_only_forbidden": False,
        "other_is_not_forbidden": True,
        "observed_peptide_blacklist_independent": True,
        "implicit_upgrade": False,
    }
    manifest_path.write_text(json.dumps(archived_legacy))
    verified_legacy = verify_evidence_bundle(target)
    assert verified_legacy["expression"]["cta_policy"]["selector"] == "legacy"

    # Strip cta_policy to simulate a pre-2.1.24 archived bundle.
    archived_pre = json.loads(manifest_path.read_text())
    archived_pre["expression"].pop("cta_policy")
    manifest_path.write_text(json.dumps(archived_pre))
    verified = verify_evidence_bundle(target)
    assert "cta_policy" not in verified["expression"]


def test_archived_cta_selection_bundle_remains_verifiable_offline(
    mapped_index, reference, atlas_dir, tmp_path
):
    """#1274: archived bundles exported under removed cta_selection still verify
    offline without importing oncoref.cta_selection."""
    expression = tmp_path / "expression.tsv"
    expression.write_text("gene\ttpm\nPRAME\t10\n")
    target = tmp_path / "archived-cta-selection"
    write_cta_evidence_bundle(
        target, expression, atlas_dir=atlas_dir, id_column="gene", tpm_column="tpm"
    )
    manifest_path = target / "manifest.json"
    archived = json.loads(manifest_path.read_text())
    archived["expression"]["cta_policy"]["selector"] = "cta_selection"
    archived["expression"]["cta_policy"]["provider"] = "oncoref.cta_selection"
    manifest_path.write_text(json.dumps(archived))
    verified = verify_evidence_bundle(target)
    assert verified["expression"]["cta_policy"]["selector"] == "cta_selection"


@pytest.mark.parametrize("selector", ["target_sets", "target_selection"])
def test_target_sets_and_target_selection_policies_never_treat_neither_or_other_as_unsafe(
    tmp_path, monkeypatch, selector
):
    """#852: target_sets (1.20.0) and target_selection (1.37+) keep Neither/Other
    separate from Unsafe and reject definition='extended'."""
    import sys
    import types

    import oncoref

    from hitlist import cta_expression

    if selector == "target_sets":
        fake_ts = types.ModuleType("oncoref.target_sets")
        fake_ts.POLICY_ID = "oncoref.target-sets.2026-10-25.2"
        fake_ts.results = lambda: pd.DataFrame(
            [
                {"Gene": "CTAG1B", "Gene ID": "G1", "Category": "CTA", "Detail": "Pass"},
                {"Gene": "MAGEA4", "Gene ID": "G2", "Category": "Neither", "Detail": "Variable"},
                {"Gene": "PRAME", "Gene ID": "G3", "Category": "Unsafe", "Detail": "Protein"},
            ]
        )
        fake_pol = types.ModuleType("oncoref.cta_policy")
        fake_pol.POLICY_ID = "oncoref.target-sets.2026-10-25.2"
        fake_pol.manifest = lambda: {
            "policy_id": "oncoref.target-sets.2026-10-25.2",
            "reference": "ensembl-112",
        }
        monkeypatch.setitem(sys.modules, "oncoref.target_sets", fake_ts)
        monkeypatch.setitem(sys.modules, "oncoref.cta_policy", fake_pol)
        monkeypatch.setattr(oncoref, "target_sets", fake_ts, raising=False)
        monkeypatch.setattr(oncoref, "cta_policy", fake_pol, raising=False)
    else:
        fake_tsel = types.ModuleType("oncoref.target_selection")
        fake_tsel.POLICY_ID = "oncoref.target-selection.2026-11-19.4"
        fake_tsel.definition = lambda: {"policy_id": "oncoref.target-selection.2026-11-19.4"}
        fake_tsel.metadata = lambda: {"reference_id": "ensembl-112-rebuilt"}
        fake_tsel.results = lambda: pd.DataFrame(
            [
                {
                    "protein_group_label": "CTAG1B",
                    "member_gene_ids": json.dumps(["G1"]),
                    "category": "CTA",
                    "subtype": "",
                },
                {
                    "protein_group_label": "CA_ONLY",
                    "member_gene_ids": json.dumps(["G2"]),
                    "category": "Cancer Antigen only",
                    "subtype": "",
                },
                {
                    "protein_group_label": "PRAME",
                    "member_gene_ids": json.dumps(["G3"]),
                    "category": "Unsafe",
                    "subtype": "",
                },
            ]
        )
        monkeypatch.setitem(sys.modules, "oncoref.target_selection", fake_tsel)
        monkeypatch.setattr(oncoref, "target_selection", fake_tsel, raising=False)

    monkeypatch.setattr(
        cta_expression,
        "_gene_identity",
        lambda name: {"CTAG1B": ("G1", "CTAG1B"), "G2": ("G2", "G2"), "PRAME": ("G3", "PRAME")}.get(
            name, ("", "")
        ),
    )
    expr_path = tmp_path / "expr.tsv"
    expr_path.write_text("gene\ttpm\nCTAG1B\t10\nG2\t10\nPRAME\t10\n")

    with pytest.raises(ValueError, match="no longer supported"):
        cta_expression.resolve_expression_table(
            expr_path,
            id_column="gene",
            tpm_column="tpm",
            cta_policy=selector,
            definition="extended",
        )

    audit, ref, meta = cta_expression.resolve_expression_table(
        expr_path, id_column="gene", tpm_column="tpm", cta_policy=selector
    )
    assert meta["cta_gene_ids"] == ["G1"]
    assert meta["cta_policy"]["selector"] == selector
    assert meta["cta_policy"]["unsafe_gene_ids"] == ["G3"]
    assert "G2" not in meta["cta_policy"]["unsafe_gene_ids"]
    assert audit.set_index("gene_id")["selection_reason"].to_dict() == {
        "G1": "selected",
        "G2": "not_cta",
        "G3": "not_cta",
    }
    assert set(ref["Ensembl_Gene_ID"]) == {"G1", "G2", "G3"}


def test_cta_evidence_cli_accepts_cta_policy_flag(
    mapped_index, reference, atlas_dir, tmp_path, monkeypatch, capsys
):
    import sys

    from hitlist.cli import main

    expression = tmp_path / "expression.tsv"
    expression.write_text("gene\ttpm\nPRAME\t10\n")
    target = tmp_path / "cli-cta-policy"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "hitlist",
            "export",
            "cta-evidence",
            "--expression",
            str(expression),
            "--id-column",
            "gene",
            "--tpm-column",
            "tpm",
            "--cta-policy",
            "antigens",
            "--atlas-dir",
            str(atlas_dir),
            "--bundle",
            str(target),
        ],
    )
    main()
    out = capsys.readouterr().out
    assert "policy=oncoref.target-selection.test" in out
    assert verify_evidence_bundle(target)["expression"]["cta_policy"]["selector"] == "antigens"


def test_cta_evidence_bundle_rejects_nonhuman_species(mapped_index, atlas_dir, tmp_path):
    """#1274: HLA Ligand Atlas bundle export is human-only and fails explicitly for dog/mouse."""
    expression = tmp_path / "dog_expr.tsv"
    expression.write_text("gene_id\ttpm\nENSCAFG00000000001\t10\n")
    with pytest.raises(ValueError, match="supports species='human' only"):
        write_cta_evidence_bundle(
            tmp_path / "dog-bundle",
            expression,
            atlas_dir=atlas_dir,
            id_column="gene_id",
            tpm_column="tpm",
            species="dog",
        )


def test_no_deprecated_oncoref_imports_in_hitlist():
    """#1274: hitlist source modules must not import deprecated oncoref.cta,
    oncoref.cta_selection, or oncoref._legacy."""
    import ast
    from pathlib import Path

    forbidden = {"oncoref.cta", "oncoref.cta_selection", "oncoref._legacy"}
    forbidden_names = {"cta", "cta_selection", "_legacy"}
    hits = []
    pkg_root = Path(__file__).resolve().parents[1] / "hitlist"
    for path in sorted(pkg_root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in forbidden or any(
                        alias.name.startswith(f"{mod}.") for mod in forbidden
                    ):
                        hits.append(f"{path.name}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod in forbidden or any(mod.startswith(f"{f}.") for f in forbidden):
                    hits.append(f"{path.name}:{node.lineno}: from {mod} import ...")
                elif mod == "oncoref":
                    for alias in node.names:
                        if alias.name in forbidden_names:
                            hits.append(
                                f"{path.name}:{node.lineno}: from oncoref import {alias.name}"
                            )
    assert hits == []


def test_explicit_oncoref_antigens_policy_roundtrip_and_non_unsafe_categories(
    mapped_index, atlas_dir, tmp_path, monkeypatch
):
    """#1131: explicit cta_policy='antigens' uses oncoref.antigens with zero deprecation
    warnings and keeps Other/CA-only/RA-only outside Unsafe."""
    import sys
    import types

    import oncoref

    from hitlist import cta_expression

    fake_antigens = types.ModuleType("oncoref.antigens")
    fake_antigens.table = lambda group="all", *, species="human": pd.DataFrame(
        [
            {
                "entity_id": "prot:PRAME",
                "protein_group_label": "PRAME",
                "member_gene_ids": json.dumps(["G1"]),
                "category": "CTA",
                "subtype": "",
                "classification": "CTA",
                "target_policy_id": "oncoref.target-selection.2026-12-08.2",
            },
            {
                "entity_id": "prot:ACTB",
                "protein_group_label": "ACTB",
                "member_gene_ids": json.dumps(["G4"]),
                "category": "Unsafe",
                "subtype": "",
                "classification": "Unsafe",
                "target_policy_id": "oncoref.target-selection.2026-12-08.2",
            },
            {
                "entity_id": "prot:CA_ONLY",
                "protein_group_label": "CA_ONLY",
                "member_gene_ids": json.dumps(["G5"]),
                "category": "Cancer Antigen only",
                "subtype": "",
                "classification": "Cancer Antigen only",
                "target_policy_id": "oncoref.target-selection.2026-12-08.2",
            },
            {
                "entity_id": "prot:OTHER1",
                "protein_group_label": "OTHER1",
                "member_gene_ids": json.dumps(["G6"]),
                "category": "Other",
                "subtype": "Review",
                "classification": "Other:Review",
                "target_policy_id": "oncoref.target-selection.2026-12-08.2",
            },
        ]
    )
    fake_antigens.summary = lambda *, species="human": pd.DataFrame(
        [
            {
                "species": species,
                "proteins": 4,
                "CTA": 1,
                "Unsafe": 1,
                "Other": 1,
                "CA_only": 1,
                "RA_only": 0,
            }
        ]
    )
    monkeypatch.setitem(sys.modules, "oncoref.antigens", fake_antigens)
    monkeypatch.setattr(oncoref, "antigens", fake_antigens, raising=False)
    monkeypatch.setattr(
        cta_expression,
        "_gene_identity",
        lambda name: {
            "PRAME": ("G1", "PRAME"),
            "ACTB": ("G4", "ACTB"),
            "CA_ONLY": ("G5", "CA_ONLY"),
            "OTHER1": ("G6", "OTHER1"),
        }.get(name, ("", "")),
    )

    expression = tmp_path / "expression.tsv"
    expression.write_text("gene\ttpm\nPRAME\t10\nCA_ONLY\t15\nOTHER1\t12\nACTB\t50\n")
    target = tmp_path / "antigens-bundle"
    write_cta_evidence_bundle(
        target,
        expression,
        atlas_dir=atlas_dir,
        id_column="gene",
        tpm_column="tpm",
        cta_policy="antigens",
    )
    manifest = verify_evidence_bundle(target)
    policy = manifest["expression"]["cta_policy"]
    assert policy["selector"] == "antigens"
    assert policy["provider"] == "oncoref.antigens"
    assert policy["species"] == "human"
    assert policy["policy_id"] == "oncoref.target-selection.2026-12-08.2"
    assert policy["n_cta_genes"] == 1
    assert policy["n_unsafe_genes"] == 1
    assert policy["unsafe_gene_ids"] == ["G4"]
    assert policy["entity_counts"]["CTA"] == 1
    assert policy["entity_counts"]["CA_only"] == 1
    assert policy["implicit_upgrade"] is False

    # Peptide SLYNTVATL maps to G1 (CTA) and G4 (Unsafe) AND is Atlas-blacklisted.
    peptides = pd.read_parquet(target / "peptides.parquet")
    row = peptides.iloc[0]
    assert bool(row.has_policy_unsafe_match) is True
    assert json.loads(row.policy_categories) == ["CTA", "Unsafe"]
    assert "policy_unsafe_reference_match" in row.avoid_reasons
    assert "essential_tissue_blacklist" in row.avoid_reasons

    # Verifier rejects leaking CA-only/Other into unsafe_gene_ids or tampering policy_id.
    manifest_path = target / "manifest.json"
    tampered = json.loads(manifest_path.read_text())
    tampered["expression"]["cta_policy"]["unsafe_gene_ids"] = ["G4", "G5"]
    tampered["expression"]["cta_policy"]["n_unsafe_genes"] = 2
    manifest_path.write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match="Unsafe partition mismatch"):
        verify_evidence_bundle(target)

    tampered = json.loads(manifest_path.read_text())
    tampered["expression"]["cta_policy"]["unsafe_gene_ids"] = ["G4"]
    tampered["expression"]["cta_policy"]["n_unsafe_genes"] = 1
    tampered["expression"]["cta_policy"]["policy_id"] = "oncoref.target-selection.tampered"
    manifest_path.write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match="policy_id mismatch"):
        verify_evidence_bundle(target)


@pytest.mark.parametrize("species", ["human", "dog", "mouse"])
def test_live_installed_oncoref_antigens_policy_emits_no_deprecation(species):
    """#1131 / #1274: live oncoref.antigens runs cleanly across human, dog, and mouse
    with zero DeprecationWarning."""
    import warnings

    from hitlist.cta_expression import _resolve_cta_policy

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        ref, cta_ids, receipt = _resolve_cta_policy("antigens", "strict", species=species)
    oncoref_deprecations = [w for w in caught if "oncoref" in str(w.message)]
    assert not oncoref_deprecations
    assert receipt["selector"] == "antigens"
    assert receipt["provider"] == "oncoref.antigens"
    assert receipt["species"] == species
    assert receipt["policy_id"]
    assert receipt["n_cta_genes"] == len(cta_ids) > 0
    assert receipt["n_unsafe_genes"] > 0
    assert set(cta_ids).isdisjoint(set(receipt["unsafe_gene_ids"]))
    assert {"Ensembl_Gene_ID", "policy_category", "policy_id", "reference_id"} <= set(ref.columns)
