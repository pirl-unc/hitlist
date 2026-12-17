import pytest

from hitlist import supplement
from hitlist.supplement import (
    load_supplementary_manifest,
    scan_supplementary,
)


def test_annotation_reuse_preserves_reported_class_and_row_order(tmp_path, monkeypatch):
    """One annotation per distinct input, including conflicting reported classes."""
    (tmp_path / "tiny.csv").write_text(
        "peptide,mhc_restriction,mhc_class\n"
        "AAAA,HLA-A*02:01,I\nBBBB,HLA-A*02:01,II\n"
        "CCCC,HLA-A*02:01,I\nDDDD,HLA class II,II\nEEEE,HLA class II,II\n"
    )
    monkeypatch.setattr(supplement, "_SUPP_DIR", tmp_path)
    monkeypatch.setattr(
        supplement,
        "load_supplementary_manifest",
        lambda: [{"pmid": 99999999, "file": "tiny.csv", "defaults": {"species": "Homo sapiens"}}],
    )
    original = supplement.resolve_mhc_annotation
    calls = []

    def counted(*args):
        calls.append(args)
        return original(*args)

    monkeypatch.setattr(supplement, "resolve_mhc_annotation", counted)
    result = scan_supplementary(classify_source=False)
    assert result["peptide"].tolist() == ["AAAA", "BBBB", "CCCC", "DDDD", "EEEE"]
    assert result["mhc_class_reported"].tolist() == ["I", "II", "I", "II", "II"]
    assert result["mhc_class"].tolist() == ["I", "I", "I", "II", "II"]
    assert result["mhc_class_corrected"].tolist() == [False, True, False, False, False]
    assert len(calls) == len(set(calls)) == 3


def test_load_manifest():
    """Manifest should load and have at least one entry."""
    entries = load_supplementary_manifest()
    assert len(entries) > 0
    entry = entries[0]
    assert "pmid" in entry
    assert "file" in entry
    assert "defaults" in entry


def test_load_manifest_structure():
    """Each manifest entry should have required fields."""
    entries = load_supplementary_manifest()
    for entry in entries:
        assert isinstance(entry["pmid"], int)
        assert isinstance(entry["file"], str)
        defaults = entry["defaults"]
        assert "culture_condition" in defaults
        assert "cell_name" in defaults


def test_load_supplementary_manifest_rejects_pmid_also_excluded_from_ms(tmp_path, monkeypatch):
    """Hand-vetted supplementary rows and ``exclude_from_ms`` disagree about
    whether a study is an MS elution experiment; that contradiction must fail
    loudly instead of the build silently dropping the supplementary rows a
    few steps later with no warning (#444, #471).
    """
    from hitlist import supplement

    fake_manifest = tmp_path / "supplementary.yaml"
    fake_manifest.write_text(
        "- pmid: 87654321\n  file: fake.csv\n  study_label: fake\n  defaults: {}\n"
    )
    monkeypatch.setattr(supplement, "_MANIFEST_PATH", fake_manifest)
    monkeypatch.setattr(supplement, "ms_excluded_pmids", lambda: frozenset({87654321}))

    with pytest.raises(ValueError, match="87654321"):
        supplement.load_supplementary_manifest()


def test_load_supplementary_manifest_allows_pmids_that_are_not_excluded(tmp_path, monkeypatch):
    from hitlist import supplement

    fake_manifest = tmp_path / "supplementary.yaml"
    fake_manifest.write_text(
        "- pmid: 11111111\n  file: fake.csv\n  study_label: fake\n  defaults: {}\n"
    )
    monkeypatch.setattr(supplement, "_MANIFEST_PATH", fake_manifest)
    monkeypatch.setattr(supplement, "ms_excluded_pmids", lambda: frozenset({99999999}))

    entries = supplement.load_supplementary_manifest()
    assert entries[0]["pmid"] == 11111111


def test_scan_supplementary_not_empty(full_supplementary_df):
    """Scanning supplementary data should produce rows."""
    df = full_supplementary_df
    assert len(df) > 0


def test_scan_supplementary_schema(full_supplementary_df):
    """Supplementary scan output should match scanner output schema."""
    df = full_supplementary_df
    # Core peptide columns
    assert "peptide" in df.columns
    assert "mhc_class" in df.columns
    assert "pmid" in df.columns
    assert "reference_iri" in df.columns
    # Issue #146: supplementary rows must carry assay_iri (synthesized
    # from PMID + peptide + restriction, row-unique within a PMID).
    assert "assay_iri" in df.columns
    assert (df["assay_iri"] != "").all()
    # Source classification columns (from classify_ms_row)
    assert "src_cancer" in df.columns
    assert "src_cell_line" in df.columns
    assert "src_ebv_lcl" in df.columns
    assert "is_monoallelic" in df.columns
    assert "allele_resolution" in df.columns
    assert "mhc_species" in df.columns
    assert "restriction_evidence" in df.columns
    assert set(df["restriction_evidence"]) <= {
        "experimental",
        "monoallelic",
        "predicted",
        "unknown",
    }
    for col in (
        "mhc_class_reported",
        "mhc_class_source",
        "mhc_class_corrected",
        "mhc_species_source",
        "mhc_species_context_disagrees",
    ):
        assert col in df.columns
    # IEDB-equivalent metadata columns
    assert "process_type" in df.columns
    assert "culture_condition" in df.columns
    assert "cell_name" in df.columns
    # Quantitative-binding-assay parity columns (issue #148, #135).  Supp
    # rows are MS-only so all of these must be present-but-empty so the
    # schema lines up with scanner output and the merged observations
    # parquet stays single-typed.
    for col in (
        "assay_method",
        "response_measured",
        "measurement_units",
        "measurement_inequality",
        "quantitative_measurement",
        "quantitative_value",
    ):
        assert col in df.columns, f"missing column: {col}"
    assert (df["response_measured"] == "").all()
    assert df["quantitative_value"].isna().all()

    # Allele-set columns (issue #137).  All three must be populated on
    # every supplementary row.  Most supplementary alleles are 4-digit so
    # provenance should be predominantly "exact".  Empty mhc_allele_set
    # is acceptable for "unmatched" rows but set_size must always be an
    # int so consumers can groupby on it without NaN handling.
    for col in ("mhc_allele_set", "mhc_allele_provenance", "mhc_allele_set_size"):
        assert col in df.columns, f"missing column: {col}"
    assert (
        df["mhc_allele_provenance"]
        .isin(
            {
                "exact",
                "sample_allele_match",
                "curated_sample_typing",
                "pmid_class_pool",
                "unmatched",
            }
        )
        .all()
    )
    assert df["mhc_allele_set_size"].notna().all()
    # On "exact" rows, the set is just the row's mhc_restriction.
    exact_mask = df["mhc_allele_provenance"] == "exact"
    if exact_mask.any():
        assert (df.loc[exact_mask, "mhc_allele_set"] == df.loc[exact_mask, "mhc_restriction"]).all()
        assert (df.loc[exact_mask, "mhc_allele_set_size"] == 1).all()


def test_scan_supplementary_gomez_zepeda(full_supplementary_df):
    """Gomez-Zepeda data should include multiple cell lines."""
    df = full_supplementary_df
    gz = df[df["pmid"] == 38480730]
    assert len(gz) > 50000, f"Expected >50000 GZ peptides, got {len(gz)}"

    # All should be class I
    assert set(gz["mhc_class"]) == {"I"}

    # Should have multiple cell lines via different defaults
    cell_names = set(gz["cell_name"].unique())
    assert "JY" in cell_names
    assert "HeLa" in cell_names
    assert "Raji" in cell_names


def test_supplementary_file_column_is_populated(full_supplementary_df):
    """Every supplementary row carries the originating CSV filename (issue #147).

    Needed so peptides seen in multiple sample CSVs from one paper don't
    collapse onto one arbitrary sample context at dedupe time.
    """
    df = full_supplementary_df
    assert "supplementary_file" in df.columns
    assert (df["supplementary_file"] != "").all()


def test_gomez_zepeda_shared_peptide_survives_in_all_sample_files(full_supplementary_df):
    """Peptides presented by multiple Gomez-Zepeda cell lines must keep
    one row per CSV after dedupe (issue #147).  Pre-fix the key was
    (peptide, mhc_restriction, pmid) so shared (peptide, allele) pairs
    across JY / HeLa / Raji collapsed to a single arbitrary row.
    """
    df = full_supplementary_df
    gz = df[df["pmid"] == 38480730]
    assert not gz.empty

    # Group by peptide + restriction; any shared peptide that exists in
    # multiple supplementary files must have N rows, not 1.
    per_pep = gz.groupby(["peptide", "mhc_restriction"])["supplementary_file"].nunique()
    shared = per_pep[per_pep > 1]
    assert not shared.empty, (
        "expected at least one (peptide, allele) to appear in multiple "
        "Gomez-Zepeda supplementary files; if that is no longer true the "
        "dedupe fix cannot be regression-tested here"
    )

    # Pick the most-shared pair and confirm each file contributes a row.
    top_pep, top_allele = shared.idxmax()
    rows = gz[(gz["peptide"] == top_pep) & (gz["mhc_restriction"] == top_allele)]
    assert rows["supplementary_file"].nunique() == rows.shape[0], (
        "expected one row per (peptide, allele, file) — dedupe collapsed "
        "rows that belong to distinct samples"
    )
    # assay_iri must be row-unique now, even with same peptide+allele.
    assert rows["assay_iri"].nunique() == rows.shape[0]


def test_gomez_zepeda_raji_sample_has_exact_alleles():
    """PMID 38480730 Raji sample entry should carry the curated HLA genotype
    (A*03:01 / B*15:10 / C*03:04 / C*04:01) so Raji supplementary rows
    with those exact alleles join to a real sample instead of the class
    pool (issue #147).
    """
    from hitlist.curation import load_pmid_overrides

    gz = load_pmid_overrides()[38480730]
    raji_samples = [
        s
        for s in gz["ms_samples"]
        if "Raji" in s["sample_label"] and "spike" not in s["sample_label"].lower()
    ]
    assert len(raji_samples) == 1
    mhc = raji_samples[0]["mhc"]
    for allele in ("HLA-A*03:01", "HLA-B*15:10", "HLA-C*03:04", "HLA-C*04:01"):
        assert allele in mhc, f"missing {allele} in Raji sample mhc"


def test_gomez_zepeda_plasma_sample_exists():
    """PMID 38480730 must carry a plasma sample entry so the 973 predicted-
    allele rows in the plasma supplementary CSV can attach sample context
    (even if donor HLA is unknown → class-only restriction).
    """
    from hitlist.curation import load_pmid_overrides

    gz = load_pmid_overrides()[38480730]
    plasma = [s for s in gz["ms_samples"] if "plasma" in s["sample_label"].lower()]
    assert len(plasma) == 1
    assert plasma[0]["mhc_class"] == "I"


def test_gomez_zepeda_src_flags_by_cell_line(full_supplementary_df):
    """Existing src_ebv_lcl / src_cancer flags must still be set correctly
    after the #147 dedupe + curation changes.
    """
    df = full_supplementary_df
    gz = df[df["pmid"] == 38480730]

    # JY rows should be EBV-LCL, not cancer.
    jy = gz[gz["cell_name"] == "JY"]
    assert len(jy) > 15000
    row = jy.iloc[0]
    assert row["src_ebv_lcl"] is True or row["src_ebv_lcl"] == True  # noqa: E712
    assert row["src_cancer"] is False or row["src_cancer"] == False  # noqa: E712

    # HeLa should be cancer.
    hela = gz[gz["cell_name"] == "HeLa"]
    assert len(hela) > 5000
    assert hela.iloc[0]["src_cancer"] is True or hela.iloc[0]["src_cancer"] == True  # noqa: E712


def test_scan_supplementary_strazar(full_supplementary_df):
    """Stražar 2023 should load as class II mono-allelic Expi293F data."""
    df = full_supplementary_df
    st = df[df["pmid"] == 37301199]
    assert len(st) == 308418
    assert set(st["mhc_class"]) == {"II"}
    assert st["mhc_restriction"].nunique() == 42
    assert st["peptide"].nunique() == 176962
    assert (st["cell_name"] == "Expi293F").all()
    assert (st["is_monoallelic"]).all()
    assert set(st["monoallelic_host"].unique()) == {"Strep-tag II"}
    assert (st["mhc_species"] == "Homo sapiens").all()


def test_scan_supplementary_contaminant_flag(full_supplementary_df):
    """is_potential_contaminant should be present and meaningful."""
    df = full_supplementary_df
    assert "is_potential_contaminant" in df.columns
    gz = df[df["pmid"] == 38480730]
    # Should have both True and False values
    assert gz["is_potential_contaminant"].any(), "No contaminants flagged"
    assert not gz["is_potential_contaminant"].all(), "All flagged as contaminants"
    # Contaminants should have empty mhc_restriction
    contams = gz[gz["is_potential_contaminant"]]
    assert (contams["mhc_restriction"] == "").all(), "Contaminants should have no allele"


def test_scan_supplementary_synthetic_iri(full_supplementary_df):
    """Supplementary rows should have synthetic reference IRIs."""
    df = full_supplementary_df
    for iri in df["reference_iri"].head(10):
        assert iri.startswith("supplement:"), f"Expected supplement: prefix, got {iri}"


def test_scan_supplementary_dedup_within(full_supplementary_df):
    """No duplicate rows within a single supplementary file, arm, and peptidoform.

    Issue #147: the dedupe key used to be ``(peptide, mhc_restriction, pmid)``,
    which collapsed the same peptide / allele seen in multiple sample CSVs
    under one PMID.  Now the key mirrors ``supplement.py``: it includes the
    peptidoform identity columns (so distinct PTM states of the same sequence,
    such as unmodified vs oxidized Met in Halabi 2021 or Mötz 2022, remain
    distinct rows), ``supplementary_file``, and ``attributed_sample_label``
    (#853, #980).
    """
    df = full_supplementary_df
    subset = [
        "peptide",
        "mhc_restriction",
        "pmid",
        "has_ptm",
        "peptide_modifications",
        "peptide_extended",
        "peptidoform_review_status",
        "supplementary_file",
    ]
    if "attributed_sample_label" in df.columns:
        subset.append("attributed_sample_label")
    dupes = df.duplicated(subset=subset)
    assert not dupes.any(), f"Found {dupes.sum()} within-file duplicate rows"


@pytest.mark.integration
def test_scan_supplementary_no_classify():
    """scan_supplementary(classify_source=False) should skip classification."""
    df = scan_supplementary(classify_source=False)
    assert len(df) > 0
    # Should have allele_resolution but not src_cancer
    assert "allele_resolution" in df.columns
    assert "restriction_evidence" in df.columns
    assert "src_cancer" not in df.columns


def test_scan_supplementary_mhc_species_propagation(full_supplementary_df):
    """Supplementary rows should have mhc_species even without allele assignment."""
    df = full_supplementary_df
    gz = df[df["pmid"] == 38480730]
    # Rows without mhc_restriction should still have mhc_species from host
    no_allele = gz[gz["mhc_restriction"] == ""]
    assert len(no_allele) > 0, "Expected some peptides without allele assignment"
    assert (no_allele["mhc_species"] == "Homo sapiens").all(), (
        "Peptides without allele assignment should still have mhc_species='Homo sapiens'"
    )


def test_every_supplementary_entry_curates_species():
    """Per-paper species curation guard (#46 / pmhc warning): every
    supplementary entry must declare BOTH source_organism and species in its
    defaults, so the proteome species is never silently assumed. A new entry
    that forgets (or that is genuinely non-human and must say so) fails here."""
    import yaml

    from hitlist.supplement import _MANIFEST_PATH

    entries = yaml.safe_load(_MANIFEST_PATH.read_text())
    for e in entries:
        defaults = e.get("defaults", {})
        assert defaults.get("source_organism"), (
            f"supplementary entry {e.get('file')!r} (PMID {e.get('pmid')}) is missing "
            "a curated 'source_organism' in defaults"
        )
        assert defaults.get("species"), (
            f"supplementary entry {e.get('file')!r} (PMID {e.get('pmid')}) is missing "
            "a curated 'species' in defaults"
        )


def test_named_sample_typing_preserves_measured_restriction(tmp_path):
    entry = {
        "pmid": 40113210,
        "file": "part.csv",
        "typed_ms_sample": "HAP1 wildtype",
        "defaults": {"species": "Homo sapiens"},
    }
    csv = tmp_path / entry["file"]
    csv.write_text(
        "peptide,mhc_restriction,mhc_class\nALPHABET,,I\nSAMPLE,,II\nEXACT,HLA-A*02:01,I\n"
    )
    frame = scan_supplementary(entries=[entry], directory=tmp_path)
    assert frame.mhc_allele_provenance.tolist() == ["curated_sample_typing", "unmatched", "exact"]
    assert frame.mhc_restriction.tolist() == ["", "", "HLA-A*02:01"]
    assert frame.mhc_allele_set.iloc[0] == "HLA-A*02:01;HLA-B*40:01;HLA-C*03:04"
    assert frame.mhc_allele_set_size.tolist() == [3, 0, 1]
    assert frame.restriction_evidence.iloc[0] == "unknown"
    with pytest.raises(ValueError, match="missing MS sample typing"):
        scan_supplementary(entries=[dict(entry, typed_ms_sample="unknown")], directory=tmp_path)


def test_hap1_background_control_keeps_its_detections_without_candidate_typing():
    entries = {
        e["defaults"]["cell_name"]: e
        for e in load_supplementary_manifest()
        if e["pmid"] == 40113210
    }
    assert len(entries) == 12
    assert {name for name, entry in entries.items() if entry.get("typed_ms_sample") == name} == (
        set(entries) - {"HAP1 B2M KO"}
    )
    assert "typed_ms_sample" not in entries["HAP1 B2M KO"]


def test_scan_supplementary_normalizes_host_sex_and_geolocation(tmp_path):
    """#1279: host_sex ('male'/'female') and host_geolocation normalize identically to scanner."""
    entry = {
        "pmid": 27869121,
        "file": "melanoma.csv",
        "defaults": {
            "species": "Homo sapiens",
            "host_sex": "female",
            "host_geolocation": "Switzerland [ID: GAZ_00002941]",
        },
    }
    csv = tmp_path / entry["file"]
    csv.write_text(
        "peptide,mhc_restriction,mhc_class,host_sex,host_geolocation\n"
        "SIINFEKL,HLA-A*02:01,I,male,Germany [ID: GAZ_00002646]\n"
        "GILGFVFTL,HLA-A*02:01,I,female,USA\n"
        "NLVPMVATV,HLA-A*02:01,I,M,\n"
        "ELAGIGILTV,HLA-A*02:01,I,unknown,\n"
    )
    frame = scan_supplementary(entries=[entry], directory=tmp_path)
    assert frame["host_sex"].tolist() == ["M", "F", "M", ""]
    assert frame["host_geolocation"].tolist() == ["Germany", "USA", "", ""]

    # Defaults are also normalized when per-row columns are omitted
    csv_defaults = tmp_path / "defaults_only.csv"
    csv_defaults.write_text("peptide,mhc_restriction,mhc_class\nSIINFEKL,HLA-A*02:01,I\n")
    frame_def = scan_supplementary(
        entries=[dict(entry, file="defaults_only.csv")], directory=tmp_path
    )
    assert frame_def["host_sex"].tolist() == ["F"]
    assert frame_def["host_geolocation"].tolist() == ["Switzerland"]
