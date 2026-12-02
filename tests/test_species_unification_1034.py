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

"""Tests for #1034: unified canonical species identifiers and TaxIDs across bundle Parquet tables."""

from __future__ import annotations

import pandas as pd

from hitlist import bulk_proteomics, bundle_tables, line_expression
from hitlist.curation import canonical_binomial_species, canonical_species_taxon_id


def test_1034_canonical_binomial_species_and_taxon_id():
    assert canonical_binomial_species("Homo sapiens (human)") == "Homo sapiens"
    assert canonical_binomial_species("Mus musculus (mouse)") == "Mus musculus"
    assert canonical_binomial_species("Mus musculus C57BL/6") == "Mus musculus"
    assert canonical_binomial_species("Bos sp.") == "Bos taurus"
    assert canonical_binomial_species("Sus sp.") == "Sus scrofa"
    assert canonical_binomial_species("Rattus sp.") == "Rattus norvegicus"
    assert canonical_binomial_species("Canis sp.") == "Canis lupus"
    assert canonical_binomial_species("") == ""

    assert canonical_species_taxon_id("Homo sapiens (human)") == 9606
    assert canonical_species_taxon_id("Homo sapiens") == 9606
    assert canonical_species_taxon_id("Mus musculus") == 10090
    assert canonical_species_taxon_id("Bos sp.") == 9913
    assert canonical_species_taxon_id("Sus sp.") == 9823
    assert canonical_species_taxon_id("Rattus sp.") == 10116
    assert canonical_species_taxon_id("Gallus gallus") == 9031
    assert canonical_species_taxon_id("") is None


def test_1034_bulk_proteomics_sources_and_legacy_parquet_normalize_species(tmp_path):
    sources = bulk_proteomics.load_bulk_sources()
    assert sources
    for s in sources:
        assert "(" not in s["species"], f"Parenthetical species left in bulk source: {s['species']}"
        assert s["species"] == "Homo sapiens"
        assert s["species_taxon_id"] == 9606

    # Legacy parquet on disk with parenthetical species normalizes transparently on read.
    legacy = pd.DataFrame(
        {
            "granularity": ["peptide"],
            "peptide": ["GILGFVFTL"],
            "cell_line_name": ["HeLa"],
            "species": ["Homo sapiens (human)"],
            "source": ["Bekker-Jensen_2017"],
            "reference": ["PMID:28601559"],
        }
    )
    pq_path = tmp_path / "bulk_proteomics.parquet"
    legacy.to_parquet(pq_path, index=False)
    st = pq_path.stat()
    loaded = bulk_proteomics._read_parquet_cached(str(pq_path), st.st_mtime_ns, st.st_size)
    assert loaded["species"].tolist() == ["Homo sapiens"]
    assert loaded["species_taxon_id"].tolist() == [9606]


def test_1034_line_expression_uses_canonical_binomial_and_taxon_id():
    assert "species_taxon_id" in line_expression.LINE_EXPRESSION_COLUMNS
    rows = line_expression.enrich_line_expression_rows(
        pd.DataFrame(
            {
                "line_key": ["K562"],
                "source_id": ["DepMap_24Q4_gene"],
                "granularity": ["gene"],
                "gene_id": ["ENSG00000141510"],
                "gene_name": ["TP53"],
                "transcript_id": [""],
                "tpm": [42.0],
                "log2_tpm": [5.43],
            }
        )
    )
    assert rows["species"].tolist() == ["Homo sapiens"]
    assert rows["species_taxon_id"].tolist() == [9606]
    assert "(" not in rows["species"].iloc[0]


def test_1034_samples_and_alleles_carry_unified_species_and_taxon_id():
    obs = pd.DataFrame(
        {
            "pmid": pd.Series([1001, 1002, 1003], dtype="Int64"),
            "source": ["iedb", "iedb", "iedb"],
            "mhc_class": ["I", "I", "I"],
            "mhc_species": ["Homo sapiens", "Bos sp.", "Sus sp."],
            "mhc_restriction": ["HLA-A*02:01", "BoLA-1*023:01", "SLA-1*04:01"],
            "mhc_allele_set": ["HLA-A*02:01", "BoLA-1*023:01", "SLA-1*04:01"],
            "cell_line_name": ["K562", "", ""],
            "cell_type": ["", "", ""],
            "source_tissue": ["Blood", "Blood", "Blood"],
            "disease": ["healthy", "healthy", "healthy"],
            "attributed_sample_label": ["", "", ""],
            "peptide": ["GILGFVFTL", "ALFGKLLTV", "SLYNTVATL"],
            "source_organism": ["Homo sapiens", "Bos taurus", "Sus scrofa"],
        }
    )
    samples = bundle_tables.build_samples_table(obs)
    assert set(samples["species_taxon_id"].tolist()) == {9606, 9913, 9823}

    alleles = bundle_tables.build_alleles_table(obs=obs).set_index("allele")
    assert alleles.loc["HLA-A*02:01", "mhc_species"] == "Homo sapiens"
    assert int(alleles.loc["HLA-A*02:01", "species_taxon_id"]) == 9606
    # Genus-only mhcgnomes species promoted to canonical binomials on alleles.parquet!
    assert alleles.loc["BoLA-1*023:01", "mhc_species"] == "Bos taurus"
    assert int(alleles.loc["BoLA-1*023:01", "species_taxon_id"]) == 9913
    assert alleles.loc["SLA-1*04:01", "mhc_species"] == "Sus scrofa"
    assert int(alleles.loc["SLA-1*04:01", "species_taxon_id"]) == 9823
