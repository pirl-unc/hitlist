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

"""Tests for mhcseqs>=2.49.0 AlleleCatalog lookup, PMID restriction rewrites, and accession QC (#1076, #1077, #1078, #1083)."""

from __future__ import annotations

import pandas as pd
import pytest

from hitlist import bundle_tables, curation, qc


def test_allele_catalog_lookup_and_mutation_validation():
    """#1077/#1078: AlleleCatalog.get() accessions RT1-A*a / H2-EB*u and surfaces mutation ValueErrors."""
    for ok_allele in (
        "RT1-A*a",
        "RT1-A1*c",
        "RT1-A2*c",
        "H2-EB*u",
        "H2-EA*r/EB*r",
        "HLA-DRA*01:01/DRB1*03:01",
        "HLA-DRA*01:02/DRB1*03:01",
        "HLA-DRA*01:01/DRB1*03:01 R74Q mutant",
        "HLA-DPA1*01:03/DPB1*02:01 E69K mutant",
    ):
        meta = bundle_tables._parse_allele_metadata(ok_allele)
        assert meta["is_accessioned"] is True, f"Expected accessioned: {ok_allele}"
        assert meta["mutation_error"] == ""

    # Ambiguous rat RT1-A*c (A1*c vs A2*c) must remain unaccessioned without PMID context.
    rt1_ac = bundle_tables._parse_allele_metadata("RT1-A*c")
    assert rt1_ac["is_accessioned"] is False
    assert rt1_ac["mutation_error"] == ""

    # Impossible Q74R mutant on wild-type DRB1*03:01 (which naturally carries Arg74)
    # must surface mhcseqs's ValueError instead of silently turning into a lookup miss.
    bad_mut = bundle_tables._parse_allele_metadata("HLA-DRA*01:01/DRB1*03:01 Q74R mutant")
    assert bad_mut["is_accessioned"] is False
    assert "Q74R" in str(bad_mut["mutation_error"])

    # build_alleles_table emits a UserWarning when an invalid mutant is present.
    binding = pd.DataFrame(
        {
            "peptide": ["LQPFPQPQLPY"],
            "mhc_allele_set": ["HLA-DRA*01:01/DRB1*03:01 Q74R mutant"],
            "mhc_restriction": ["HLA-DRA*01:01/DRB1*03:01 Q74R mutant"],
            "pmid": [31980336],
        }
    )
    with pytest.warns(UserWarning, match="Q74R"):
        alleles_df = bundle_tables.build_alleles_table(binding=binding)
    assert list(alleles_df["allele"]) == ["HLA-DRA*01:01/DRB1*03:01 Q74R mutant"]
    assert "mutation_error" not in alleles_df.columns


def test_pmid_mhc_restriction_rewrites_scoped_only_to_curated_pmids():
    """#1077/#1078/#1083: primary-source rewrites apply strictly to the curated PMIDs."""
    assert curation.apply_pmid_mhc_restriction_rewrite(12470953, "RT1-Ac") == "RT1-A1*c"
    assert curation.apply_pmid_mhc_restriction_rewrite(12470953, "RT1-A*c") == "RT1-A1*c"
    assert (
        curation.apply_pmid_mhc_restriction_rewrite(
            19776016, "HLA-DRA*01:02/DRB1*03:01 Q74R mutant"
        )
        == "HLA-DRA*01:02/DRB1*03:01"
    )
    assert (
        curation.apply_pmid_mhc_restriction_rewrite(
            26703475, "HLA-DRA*01:01/DRB1*03:01 Q74R mutant"
        )
        == "HLA-DRA*01:01/DRB1*03:01"
    )
    assert (
        curation.apply_pmid_mhc_restriction_rewrite(
            31980336, "HLA-DRA*01:01/DRB1*03:01 Q74R mutant"
        )
        == "HLA-DRA*01:01/DRB1*03:01"
    )
    assert (
        curation.apply_pmid_mhc_restriction_rewrite(
            11423174, "HLA-DPA1*01:03/DPB1*02:12 E69K mutant"
        )
        == "HLA-DPA1*01:03/DPB1*02:01 E69K mutant"
    )

    # Unrelated PMIDs must never be silently rewritten.
    assert curation.apply_pmid_mhc_restriction_rewrite(99999999, "RT1-Ac") == "RT1-Ac"
    assert (
        curation.apply_pmid_mhc_restriction_rewrite(
            99999999, "HLA-DRA*01:01/DRB1*03:01 Q74R mutant"
        )
        == "HLA-DRA*01:01/DRB1*03:01 Q74R mutant"
    )
    assert curation.apply_pmid_mhc_restriction_rewrite(None, "RT1-Ac") == "RT1-Ac"


def test_allele_accession_audit_catches_invalid_mutants_and_nonexistent_hla(tmp_path):
    """#1076/#1077: allele_accession_audit and presto_readiness_audit catch both defect classes."""
    alleles = pd.DataFrame(
        {
            "allele": [
                "HLA-A*02:01",
                "HLA-B*43:01",
                "HLA-DRA*01:01/DRB1*03:01 Q74R mutant",
                "HLA-DPA1*01:03/DPB1*02:12 E69K mutant",
                "RT1-A*c",
                "HLA-A*02",
            ]
        }
    )
    alleles.to_parquet(tmp_path / "alleles.parquet", index=False)

    audit = qc.allele_accession_audit(bundle=tmp_path, include_curated_yaml=False)
    by_allele = {row["allele"]: row["status"] for _, row in audit.iterrows()}
    assert by_allele == {
        "HLA-B*43:01": "unaccessioned_classical_hla",
        "HLA-DPA1*01:03/DPB1*02:12 E69K mutant": "unaccessioned_classical_hla",
        "HLA-DRA*01:01/DRB1*03:01 Q74R mutant": "invalid_mutation",
    }
    assert (audit["severity"] == "error").all()

    # presto_readiness_audit surfaces both counts and fails invariants loudly.
    obs = pd.DataFrame(
        {
            "peptide": ["GILGFVFTL"],
            "pmid": [1001],
            "source": ["iedb"],
            "mhc_class": ["I"],
            "mhc_species": ["Homo sapiens"],
            "mhc_allele_set": ["HLA-A*02:01"],
            "mhc_restriction": ["HLA-A*02:01"],
            "mhc_allele_provenance": ["exact"],
            "mhc_allele_set_size": [1],
            "is_monoallelic": [True],
            "sample_id": ["s1"],
        }
    )
    obs.to_parquet(tmp_path / "observations.parquet", index=False)
    readiness = qc.presto_readiness_audit(bundle=tmp_path)
    assert readiness["n_invalid_mhc_mutations"] == 1
    assert readiness["n_unaccessioned_classical_hla"] == 2
    assert readiness["invariants"]["checks"]["zero_invalid_mhc_mutations"] is False
    assert readiness["invariants"]["checks"]["zero_unaccessioned_classical_hla"] is False
    assert readiness["invariants"]["all_passed"] is False


def test_curated_yaml_has_zero_nonexistent_classical_hla_or_invalid_mutants(tmp_path):
    """#1076/#1077: all curated YAML alleles (including PMID 33968037 fix) pass mhcseqs audit."""
    audit = qc.allele_accession_audit(bundle=tmp_path, include_curated_yaml=True)
    assert audit.empty, f"Curated YAML allele accession defects:\n{audit.to_string()}"

    # Verify PMID 33968037 (MDA-MB-231, CVCL_0062) Class II alleles no longer contain
    # mistyped HLA-DPA1*02:01 or non-existent HLA-DQA1*02:02.
    goncalves = curation.load_pmid_overrides()[33968037]
    assert set(goncalves["hla_alleles"]["class_ii"]) == {
        "HLA-DRB1*07:01",
        "HLA-DRB1*13:05",
        "HLA-DPB1*02:01",
        "HLA-DPB1*17:01",
        "HLA-DQB1*02:02",
        "HLA-DQB1*03:01",
    }


def test_scanner_applies_pmid_mhc_restriction_rewrites_end_to_end(tmp_path):
    """#1077/#1078/#1083: scanner applies PMID-scoped rewrites and leaves other PMIDs intact."""
    import csv

    from hitlist.scanner import scan

    csv_path = tmp_path / "iedb.csv"
    header = [
        "Assay ID | IEDB IRI",
        "Reference IRI",
        "Reference | PMID",
        "Submission ID",
        "Title",
        "Epitope | Name",
        "Epitope | Source Organism",
        "Epitope | Species",
        "Host",
        "Host Age",
        "Host | Process Type",
        "Host | Disease",
        "Host | Disease Stage",
        "Antigen Processing Comments",
        "Qualitative Measurement",
        "Assay Comments",
        "Effector Cells | Source Tissue",
        "Effector Cells | Cell Name",
        "Assay | Culture Condition",
        "MHC Restriction | Name",
        "MHC Allele Class",
        "Host | MHC Types Present",
        "Assay | Method",
        "Assay | Response measured",
        "Measurement Units",
        "Measurement Inequality",
        "Quantitative measurement",
    ]

    def _row(iri: str, pmid: str, peptide: str, mhc: str, mhc_cls: str, method: str, resp: str):
        rec = dict.fromkeys(header, "")
        rec["Assay ID | IEDB IRI"] = iri
        rec["Reference | PMID"] = pmid
        rec["Epitope | Name"] = peptide
        rec["Qualitative Measurement"] = "Positive"
        rec["MHC Restriction | Name"] = mhc
        rec["MHC Allele Class"] = mhc_cls
        rec["Assay | Method"] = method
        rec["Assay | Response measured"] = resp
        return [rec[col] for col in header]

    rows = [
        _row(
            "http://www.iedb.org/assay/1588617",
            "12470953",
            "NPRAMQALL",
            "RT1-Ac",
            "I",
            "x-ray crystallography",
            "3D structure",
        ),
        _row(
            "http://www.iedb.org/assay/6480630",
            "31980336",
            "LQPFPQPQLPY",
            "HLA-DRA*01:01/DRB1*03:01 Q74R mutant",
            "II",
            "cellular MHC/direct/fluorescence",
            "qualitative binding",
        ),
        _row(
            "http://www.iedb.org/assay/1684751",
            "11423174",
            "KPVSKMRMATPLLMQA",
            "HLA-DPA1*01:03/DPB1*02:12 E69K mutant",
            "II",
            "purified MHC/competitive/fluorescence",
            "half maximal inhibitory concentration (IC50)",
        ),
        _row(
            "http://www.iedb.org/assay/9999999",
            "99999999",
            "NPRAMQALL",
            "RT1-Ac",
            "I",
            "x-ray crystallography",
            "3D structure",
        ),
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["Category"] * len(header))
        w.writerow(header)
        w.writerows(rows)

    df = scan(
        peptides=None,
        iedb_path=csv_path,
        cedar_path=None,
        mhc_species=None,
    )
    by_iri = dict(zip(df["assay_iri"], df["mhc_restriction"]))
    assert by_iri["http://www.iedb.org/assay/1588617"] == "RT1-A1*c"
    assert by_iri["http://www.iedb.org/assay/6480630"] == "HLA-DRA*01:01/DRB1*03:01"
    assert by_iri["http://www.iedb.org/assay/1684751"] == "HLA-DPA1*01:03/DPB1*02:01 E69K mutant"
    # Unrelated PMID must NOT be rewritten to RT1-A1*c.
    assert by_iri["http://www.iedb.org/assay/9999999"] == "RT1-A*c"
