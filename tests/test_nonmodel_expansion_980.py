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

"""Tests for non-model vertebrate proteomes, BoLA-I PXD008151 supplement, and Cat/Bat curation (#980)."""

from __future__ import annotations

from pathlib import Path

import pytest
from packaging.version import Version

from hitlist import builder, bundle_tables, curation, downloads, supplement
from hitlist.curation_yaml import load_curation_yaml
from hitlist.perturbation_schema import (
    extract_exposure_records,
    extract_structured_perturbation_contrasts,
)
from hitlist.quantitative_ms import parse_motz_2022_pig_sla_supplement


def test_mhcgnomes_and_mhcseqs_minimum_versions():
    import mhcgnomes
    import mhcseqs

    from hitlist.bundle_tables import _parse_allele_metadata

    assert Version(mhcgnomes.__version__) >= Version("3.91.0")
    assert Version(mhcseqs.__version__) >= Version("2.49.0")
    assert mhcgnomes.parse("FLA-E*00301").to_string() == "FLA-E*003:01"
    # mhcseqs>=2.44.0 (pirl-unc/mhcseqs#237) preserves source-attested canonical
    # MHC prefixes (FLA, Gaga, H2, BoLA, Saha, RT1, ...) even on mhcgnomes>=3.100.
    assert mhcseqs.normalize_allele_name("FLA-E*00301") == "FLA-E*003:01"
    assert mhcseqs.normalize_allele_name("BoLA-6*01301") == "BoLA-6*013:01"
    assert mhcseqs.get_ncbi_taxid("Ptal") == 9402

    # 2-digit <-> 3-digit avian aliasing (Gaga-BF2*21:01 -> Gaga-BF2*021:01) and
    # curated alleles in mhcseqs>=2.49.0 (pirl-unc/mhcseqs#237, #245-#256) resolve
    # as accessioned via AlleleCatalog.get().
    for allele in (
        "Gaga-BF2*21:01",
        "Gaga-BF1*21:01",
        "H2-Q7*b",
        "FLA-E*003:01",
        "RT1-A*a",
        "RT1-A1*c",
        "RT1-A2*c",
        "H2-EB*u",
        "H2-EA*r/EB*r",
    ):
        assert _parse_allele_metadata(allele)["is_accessioned"] is True


def test_nonmodel_vertebrate_reference_proteomes_registered():
    expected = {
        "Felis catus": ("UP000823872", 9685),
        "Felis sp.": ("UP000823872", 9685),
        "Pteropus alecto": ("UP000010552", 9402),
        "Myotis lucifugus": ("UP000001074", 59463),
        "Ovis aries": ("UP000809102", 9940),
        "Ovis sp.": ("UP000809102", 9940),
        "Capra hircus": ("UP000291000", 9925),
        "Anas platyrhynchos": ("UP000016666", 8840),
        "Xenopus laevis": ("UP000186698", 8355),
        "Ailuropoda melanoleuca": ("UP000008912", 9646),
        "Oryctolagus cuniculus": ("UP000001811", 9986),
        "Oryctolagus sp.": ("UP000001811", 9986),
        "Callithrix jacchus": ("UP000008225", 9483),
    }
    for species, (upid, taxon_id) in expected.items():
        entry = downloads.lookup_proteome(species)
        assert entry is not None, f"Missing proteome entry for {species!r}"
        assert entry["kind"] == "uniprot"
        assert entry["proteome_id"] == upid
        assert entry["expected_taxon_id"] == taxon_id


def test_cat_bat_and_cattle_pmid_curations():
    overrides = curation.load_pmid_overrides()

    # Cat: Qiao 2025 cellular/elution vs Liang 2018 crystallography/binding
    qiao = overrides[40073263]
    assert qiao["species"] == "Felis catus"
    assert not qiao.get("exclude_from_ms")
    assert {s["mhc"] for s in qiao["ms_samples"]} == {"FLA-E*003:01", "FLA-K*007:01"}
    assert overrides[29263258]["exclude_from_ms"] is True

    # Bat: Wynne 2016 cellular PaKiT03 elution vs Qu 2019 RPLD-MS and Lu 2019 X-ray
    wynne = overrides[27183594]
    assert wynne["species"] == "Pteropus alecto"
    assert not wynne.get("exclude_from_ms")
    assert wynne["ms_samples"][0]["mhc"] == "Ptal-N*01:01"
    assert overrides[31076531]["exclude_from_ms"] is True
    assert overrides[31498797]["exclude_from_ms"] is True

    # Cattle: Nielsen 2018 BoLA-I PXD008151
    nielsen = overrides[29115832]
    assert nielsen["species"] == "Bos taurus"
    assert len(nielsen["ms_samples"]) == 5


def test_supplement_per_row_host_mhc_types_fixture(tmp_path):
    """Unit test: per-row host_mhc_types resolves each bovine haplotype without PMID pooling."""
    csv_path = tmp_path / "bola_fixture.csv"
    csv_path.write_text(
        "peptide,mhc_class,mhc_restriction,host_mhc_types,attributed_sample_label\n"
        "SYFPEITHI,I,BoLA-6*013:01,BoLA-6*013:01,641_A18_Tpm (BoLA-I A18)\n"
        "SIINFEKLA,I,BoLA class I,BoLA-2*012:01;BoLA-3*002:01,1011_A10_Tpm (BoLA-I A10)\n"
        "GILGFVFTL,I,BoLA class I,BoLA-1*023:01;BoLA-4*024:01;BoLA-2*025:01,104003_A14 (BoLA-I A14)\n",
        encoding="utf-8",
    )
    entry = {
        "pmid": 29115832,
        "file": csv_path.name,
        "study_label": "BoLA fixture",
        "defaults": {
            "host": "Bos taurus (cattle)",
            "species": "Bos taurus",
            "source_organism": "Bos taurus",
            "culture_condition": "Cell Line / Clone",
            "cell_name": "Lymphoblast",
            "source_tissue": "Blood",
            "process_type": "No immunization",
            "disease": "healthy",
        },
    }
    df = supplement.scan_supplementary(entries=[entry], directory=tmp_path, allow_download=False)
    by_pep = df.set_index("peptide")
    assert (df["mhc_species"] == "Bos taurus").all()
    assert by_pep.loc["SYFPEITHI", "mhc_allele_provenance"] == "exact"
    assert by_pep.loc["SYFPEITHI", "mhc_allele_set_size"] == 1
    assert by_pep.loc["SIINFEKLA", "mhc_allele_provenance"] == "sample_allele_match"
    assert by_pep.loc["SIINFEKLA", "mhc_allele_set_size"] == 2
    assert by_pep.loc["GILGFVFTL", "mhc_allele_provenance"] == "sample_allele_match"
    assert by_pep.loc["GILGFVFTL", "mhc_allele_set_size"] == 3


@pytest.mark.integration
def test_nielsen_2018_bola_class1_supplement_scans_with_per_sample_haplotypes():
    entries = [e for e in supplement.load_supplementary_manifest() if e["pmid"] == 29115832]
    assert len(entries) == 1
    entry = entries[0]
    assert entry["file"] == "nielsen_2018_bola_class1.csv.gz"

    df = supplement.scan_supplementary(entries=[entry], allow_download=False)
    assert len(df) == 36_943
    assert df["peptide"].nunique() == 27_314
    assert (df["mhc_species"] == "Bos taurus").all()
    assert (df["mhc_class"] == "I").all()
    assert df["attributed_sample_label"].nunique() == 5

    # Monoallelic A18 sample resolves as exact single allele (BoLA-6*013:01 / Bota-6*013:01)
    a18 = df[df["attributed_sample_label"] == "641_A18_Tpm (BoLA-I A18)"]
    assert len(a18) == 6_911
    assert (a18["mhc_allele_provenance"] == "exact").all()
    assert (a18["mhc_allele_set_size"] == 1).all()

    # Multi-allelic A10 and A14 samples use per-row host_mhc_types (2 and 3 alleles, never pooled)
    a10 = df[df["attributed_sample_label"].str.contains("A10")]
    assert len(a10) == 7_696 + 8_460
    assert (a10["mhc_allele_provenance"] == "sample_allele_match").all()
    assert (a10["mhc_allele_set_size"] == 2).all()

    a14 = df[df["attributed_sample_label"].str.contains("A14")]
    assert len(a14) == 6_821 + 7_055
    assert (a14["mhc_allele_provenance"] == "sample_allele_match").all()
    assert (a14["mhc_allele_set_size"] == 3).all()


def test_apm_orthologs_psmb11_marks_chicken_absent():
    apm = load_curation_yaml(
        Path(__file__).resolve().parent.parent / "hitlist" / "data" / "apm_orthologs.yaml"
    )
    assert "Gallus gallus" in apm["ortholog_groups"]["PSMB11"]["absent_in_species"]


def test_supplement_per_row_source_organism_and_species_fixture(tmp_path):
    """Per-row source_organism/species override manifest defaults; explicit blanks stay blank."""
    csv_mixed = tmp_path / "mixed_organism.csv"
    csv_mixed.write_text(
        "peptide,mhc_class,mhc_restriction,host_mhc_types,source_organism,species\n"
        "SYFPEITHI,I,MHC class I,Gaga-BF2*21:01;Gaga-BF1*21:01,Gallus gallus,Gallus gallus\n"
        "SIINFEKLA,I,MHC class I,Gaga-BF2*21:01;Gaga-BF1*21:01,"
        "Reticuloendotheliosis virus,Reticuloendotheliosis virus\n"
        "GILGFVFTL,I,MHC class I,Gaga-BF2*21:01;Gaga-BF1*21:01,,\n",
        encoding="utf-8",
    )
    csv_default = tmp_path / "default_organism.csv"
    csv_default.write_text(
        "peptide,mhc_class,mhc_restriction\nALWMRLLPL,I,SLA class I\n",
        encoding="utf-8",
    )
    entries = [
        {
            "pmid": 42970346,
            "file": csv_mixed.name,
            "study_label": "Mixed organism fixture",
            "defaults": {
                "host": "Gallus gallus (chicken)",
                "species": "Gallus gallus",
                "source_organism": "Gallus gallus",
                "culture_condition": "Cell Line / Clone",
                "cell_name": "AVOL-1",
                "source_tissue": "Blood",
                "process_type": "No immunization",
                "disease": "healthy",
            },
        },
        {
            "pmid": 36146698,
            "file": csv_default.name,
            "study_label": "Default organism fixture",
            "defaults": {
                "host": "Sus scrofa (pig)",
                "species": "Sus scrofa",
                "source_organism": "Sus scrofa",
                "culture_condition": "Primary Cells",
                "cell_name": "Alveolar macrophage",
                "source_tissue": "Lung",
                "process_type": "No immunization",
                "disease": "healthy",
            },
        },
    ]
    df = supplement.scan_supplementary(entries=entries, directory=tmp_path, allow_download=False)
    by_pep = df.set_index("peptide")
    assert by_pep.loc["SYFPEITHI", "source_organism"] == "Gallus gallus"
    assert by_pep.loc["SIINFEKLA", "source_organism"] == "Reticuloendotheliosis virus"
    assert by_pep.loc["SIINFEKLA", "species"] == "Reticuloendotheliosis virus"
    assert by_pep.loc["GILGFVFTL", "source_organism"] == ""
    assert by_pep.loc["GILGFVFTL", "species"] == ""
    assert by_pep.loc["ALWMRLLPL", "source_organism"] == "Sus scrofa"
    assert by_pep.loc["ALWMRLLPL", "species"] == "Sus scrofa"


def test_wave5_chicken_and_pig_pmid_curations():
    overrides = curation.load_pmid_overrides()

    halabi = overrides[33901176]
    assert "Gallus gallus" in halabi["species"]
    assert len(halabi["ms_samples"]) == 6
    assert {s["mhc_class"] for s in halabi["ms_samples"]} == {"II"}
    assert {s["mhc"] for s in halabi["ms_samples"]} == {"Gaga-BLB1*02:01 Gaga-BLB2*02:01"}

    harrison = overrides[42970346]
    assert "Gallus gallus" in harrison["species"]
    assert len(harrison["ms_samples"]) == 1
    assert harrison["ms_samples"][0]["mhc_class"] == "I"
    assert harrison["ms_samples"][0]["mhc"] == "Gaga-BF2*21:01 Gaga-BF1*21:01"

    motz = overrides[36146698]
    assert "Sus scrofa" in motz["species"]
    assert len(motz["ms_samples"]) == 2
    assert {s["mhc"] for s in motz["ms_samples"]} == {
        "SLA-1*07 SLA-1*08 SLA-1*12 SLA-1*13 SLA-2*06 SLA-2*10 SLA-3*04 SLA-3*05"
    }

    manifest = {e["file"]: e for e in supplement.load_supplementary_manifest()}
    for fname, pmid in (
        ("halabi_2021_chicken_blb_class2.csv.gz", 33901176),
        ("harrison_2026_chicken_bf2_2101_class1.csv.gz", 42970346),
        ("motz_2022_pig_sla_class1.csv.gz", 36146698),
    ):
        assert fname in manifest
        assert manifest[fname]["pmid"] == pmid
        assert len(manifest[fname]["sha256"]) == 64
        assert manifest[fname]["size_bytes"] > 0


def test_measured_comparator_direction_and_scope():
    contrasts = extract_structured_perturbation_contrasts(pmids=[36146698, 33901176, 32983136])
    controls = contrasts.set_index("arm_id")["control_arm_id"]
    assert controls["motz_2022_pam_mock"] == ""
    assert controls["motz_2022_pam_prrsv_aut1533"] == "motz_2022_pam_mock"
    baseline = "halabi_2021_m11_b2_uninfected_2019"
    assert controls[baseline] == ""
    assert controls["halabi_2021_m11_b2_rb1b_2019"] == baseline
    assert controls["halabi_2021_m11_b2_cvi988_2019"] == baseline
    assert controls["halabi_2021_m11_b2_rb1b_2018"] == ""
    assert controls["halabi_2021_m11_b2_rb1b_2020"] == ""
    assert controls["halabi_2021_m11_b2_cvi988_2020"] == ""
    # An intermediate arm can have a comparator and serve as one itself (#1573).
    assert controls["immature_dcs"] == "cd14_monocytes_resting"
    assert controls["mature_dcs"] == "immature_dcs"


@pytest.mark.integration
def test_wave5_halabi_2021_chicken_class2_supplement_offline():
    entries = [e for e in supplement.load_supplementary_manifest() if e["pmid"] == 33901176]
    assert len(entries) == 1
    assert entries[0]["file"] == "halabi_2021_chicken_blb_class2.csv.gz"

    df = supplement.scan_supplementary(entries=entries, allow_download=False)
    assert len(df) == 18_433
    assert df["peptide"].nunique() == 8_680
    assert (df["mhc_species"] == "Gallus gallus").all()
    assert (df["mhc_class"] == "II").all()
    assert df["attributed_sample_label"].nunique() == 6
    assert (df["mhc_allele_provenance"] == "sample_allele_match").all()
    assert (df["mhc_allele_set_size"] == 2).all()
    assert set(df["mhc_allele_set"].unique()) == {"Gaga-BLB1*02:01;Gaga-BLB2*02:01"}
    assert (df["source_organism"] == "Gallus gallus").sum() == 18_320
    assert (df["source_organism"] == "Gallid alphaherpesvirus 2").sum() == 113
    admitted = builder._drop_short_mhc2_rows(df, "MS observations")
    samples = bundle_tables.build_samples_table(admitted)
    assert len(samples) == 6
    assert samples.set_index("condition_id")["n_rows"].to_dict() == {
        "halabi_2021_m11_b2_rb1b_2018": 1758,
        "halabi_2021_m11_b2_uninfected_2019": 695,
        "halabi_2021_m11_b2_rb1b_2019": 3069,
        "halabi_2021_m11_b2_cvi988_2019": 4475,
        "halabi_2021_m11_b2_rb1b_2020": 3983,
        "halabi_2021_m11_b2_cvi988_2020": 3805,
    }
    exposures = extract_exposure_records(samples, table_kind="samples")
    contrasts = extract_structured_perturbation_contrasts(pmids=[33901176])
    assert exposures.set_index("arm_or_sample_id")["control_arm_id"].to_dict() == (
        contrasts.set_index("arm_id")["control_arm_id"].to_dict()
    )
    assert int((df["has_ptm"] == True).sum()) == 2_393  # noqa: E712
    assert int((df["has_ptm"] == False).sum()) == 16_040  # noqa: E712
    # Every attributed_sample_label matches pmid_overrides.yaml verbatim
    curated_labels = {
        s["sample_label"] for s in curation.load_pmid_overrides()[33901176]["ms_samples"]
    }
    assert set(df["attributed_sample_label"].unique()) == curated_labels


@pytest.mark.integration
def test_wave5_harrison_2026_chicken_class1_supplement_offline():
    entries = [e for e in supplement.load_supplementary_manifest() if e["pmid"] == 42970346]
    assert len(entries) == 1
    assert entries[0]["file"] == "harrison_2026_chicken_bf2_2101_class1.csv.gz"

    df = supplement.scan_supplementary(entries=entries, allow_download=False)
    assert len(df) == 3_818
    assert df["peptide"].nunique() == 3_818
    assert (df["mhc_species"] == "Gallus gallus").all()
    assert (df["mhc_class"] == "I").all()
    assert (df["mhc_allele_provenance"] == "sample_allele_match").all()
    assert (df["mhc_allele_set_size"] == 2).all()
    assert (df["source_organism"] == "Gallus gallus").sum() == 3_807
    assert (df["source_organism"] == "Reticuloendotheliosis virus").sum() == 9
    assert (df["source_organism"] == "").sum() == 2
    # Bare-sequence Figure 17 table must stay PTM-unknown rather than fabricating False
    assert df["has_ptm"].isna().all()
    assert (df["peptidoform_review_status"] == "unknown").all()
    curated_labels = {
        s["sample_label"] for s in curation.load_pmid_overrides()[42970346]["ms_samples"]
    }
    assert set(df["attributed_sample_label"].unique()) == curated_labels


@pytest.mark.integration
def test_wave5_motz_2022_pig_class1_supplement_offline():
    entries = [e for e in supplement.load_supplementary_manifest() if e["pmid"] == 36146698]
    assert len(entries) == 1
    assert entries[0]["file"] == "motz_2022_pig_sla_class1.csv.gz"

    df = supplement.scan_supplementary(entries=entries, allow_download=False)
    assert len(df) == 362
    assert df["peptide"].nunique() == 354
    assert (df["mhc_species"] == "Sus sp.").all() or (df["mhc_species"] == "Sus scrofa").all()
    assert (df["mhc_class"] == "I").all()
    assert (df["mhc_restriction"] == "SLA class I").all()
    assert (df["source_organism"] == "Sus scrofa").sum() == 355
    assert (df["source_organism"] == "Betaarterivirus suid 1").sum() == 7
    samples = bundle_tables.build_samples_table(df)
    mock, exposed = "motz_2022_pam_mock", "motz_2022_pam_prrsv_aut1533"
    assert samples.set_index("condition_id")["n_rows"].to_dict() == {mock: 355, exposed: 7}
    assert samples.set_index("condition_id")["condition_control_for"].to_dict() == {
        mock: exposed,
        exposed: "",
    }
    quantitative = parse_motz_2022_pig_sla_supplement(
        Path(supplement.__file__).parent / "data" / "supplementary"
    )
    assert quantitative.groupby(["condition_id", "control_condition_id"]).size().to_dict() == {
        (mock, ""): 355,
        (exposed, mock): 7,
    }
    exposures = extract_exposure_records(samples, table_kind="samples")
    contrasts = extract_structured_perturbation_contrasts(pmids=[36146698])
    assert exposures.set_index("arm_or_sample_id")["control_arm_id"].to_dict() == (
        contrasts.set_index("arm_id")["control_arm_id"].to_dict()
    )
    assert df.loc[df["source_organism"] == "Sus scrofa", "peptide"].nunique() == 347
    assert df.loc[df["source_organism"] == "Betaarterivirus suid 1", "peptide"].nunique() == 7
    assert int((df["has_ptm"] == True).sum()) > 0  # noqa: E712
    assert int((df["has_ptm"] == False).sum()) > 0  # noqa: E712
    curated_labels = {
        s["sample_label"] for s in curation.load_pmid_overrides()[36146698]["ms_samples"]
    }
    assert set(df["attributed_sample_label"].unique()) == curated_labels


def test_wave6_pathogen_reference_proteomes_registered():
    expected = {
        "Gallid alphaherpesvirus 2": ("UP000008072", 10389),
        "Reticuloendotheliosis virus": ("UP000118196", 11636),
        "Betaarterivirus suid 1": ("UP000006687", 11049),
        "Salmonella enterica": ("UP000001014", 99287),
    }
    for species, (upid, taxon_id) in expected.items():
        entry = downloads.lookup_proteome(species)
        assert entry is not None, f"Missing pathogen proteome entry for {species!r}"
        assert entry["kind"] == "uniprot"
        assert entry["proteome_id"] == upid
        assert entry["expected_taxon_id"] == taxon_id


def test_wave6_pig_sla_curations_and_manifest():
    overrides = curation.load_pmid_overrides()

    celis = overrides[39452141]
    assert "Sus scrofa" in celis["species"]
    assert len(celis["ms_samples"]) == 4
    assert {s["mhc_class"] for s in celis["ms_samples"]} == {"II"}

    gao = overrides[41227428]
    assert "Sus scrofa" in gao["species"]
    assert len(gao["ms_samples"]) == 1
    assert gao["ms_samples"][0]["mhc_class"] == "I"

    manifest = {e["file"]: e for e in supplement.load_supplementary_manifest()}
    for fname, pmid in (
        ("celis_giraldo_2024_pig_sla_class2.csv.gz", 39452141),
        ("gao_2025_pig_pk15_fmdv_sla_class1.csv.gz", 41227428),
    ):
        assert fname in manifest
        assert manifest[fname]["pmid"] == pmid
        assert len(manifest[fname]["sha256"]) == 64
        assert manifest[fname]["size_bytes"] > 0


@pytest.mark.integration
def test_wave6_celis_giraldo_2024_pig_class2_supplement_offline():
    entries = [e for e in supplement.load_supplementary_manifest() if e["pmid"] == 39452141]
    assert len(entries) == 1
    assert entries[0]["file"] == "celis_giraldo_2024_pig_sla_class2.csv.gz"

    df = supplement.scan_supplementary(entries=entries, allow_download=False)
    assert len(df) == 99
    assert (df["mhc_species"] == "Sus scrofa").all()
    assert (df["mhc_class"] == "II").all()
    assert df["attributed_sample_label"].nunique() == 4
    assert (df["mhc_allele_provenance"] == "sample_allele_match").all()
    assert (df["source_organism"] == "Sus scrofa").sum() == 68
    assert (df["source_organism"] == "Salmonella enterica").sum() == 31
    assert df["has_ptm"].isna().all()
    curated_labels = {
        s["sample_label"] for s in curation.load_pmid_overrides()[39452141]["ms_samples"]
    }
    assert set(df["attributed_sample_label"].unique()) == curated_labels


@pytest.mark.integration
def test_wave6_gao_2025_pig_class1_supplement_offline():
    entries = [e for e in supplement.load_supplementary_manifest() if e["pmid"] == 41227428]
    assert len(entries) == 1
    assert entries[0]["file"] == "gao_2025_pig_pk15_fmdv_sla_class1.csv.gz"

    df = supplement.scan_supplementary(entries=entries, allow_download=False)
    assert len(df) == 33
    assert df["peptide"].nunique() == 30
    assert (df["mhc_species"] == "Sus scrofa").all()
    assert (df["mhc_class"] == "I").all()
    assert (df["mhc_allele_provenance"] == "sample_allele_match").all()
    assert (df["mhc_allele_set_size"] >= 2).all()
    assert df["mhc_allele_set"].str.contains("SLA-1\\*04:01").all()
    assert df["mhc_allele_set"].str.contains("SLA-2\\*04:02").all()
    assert (df["source_organism"] == "Foot-and-mouth disease virus").all()
    assert int((df["has_ptm"] == True).sum()) > 0  # noqa: E712
    assert int((df["has_ptm"] == False).sum()) > 0  # noqa: E712
    curated_labels = {
        s["sample_label"] for s in curation.load_pmid_overrides()[41227428]["ms_samples"]
    }
    assert set(df["attributed_sample_label"].unique()) == curated_labels
