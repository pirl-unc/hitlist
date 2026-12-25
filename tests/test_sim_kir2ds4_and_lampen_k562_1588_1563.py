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

"""Unit tests for #1588 (Sim 2023 KIR2DS4 & assay roles) and #1563 (Lampen 2013 K562 HLA-E)."""

from __future__ import annotations

import pandas as pd

from hitlist.curation import classify_ms_row, load_ms_acquisition, load_pmid_overrides
from hitlist.line_expression import resolve_sample_expression_anchor
from hitlist.ms_capture import attach_ms_captures, scope_sample_captures
from hitlist.processing_assays import (
    ingestible_processing_assay_datasets,
    load_processing_assays_registry,
)
from hitlist.training_corpus import _refresh_curated_sample_context


def test_1588_sim_2023_includes_kir2ds4_versioned_preprint_and_distinct_assay_roles():
    reg = load_processing_assays_registry()
    entry = reg["sim_2023_kir_hlac_specificity"]

    assert entry["pmid"] == 37683038
    assert entry["doi"] == "10.1126/sciimmunol.adh1781"
    # Existing access status stands independently until final AAAS tables are verified.
    assert entry["ingestion_status"] == "access_gated_or_manual_download"
    assert entry["license_status"] == "aaas_subscription_paywall"
    assert "sim_2023_kir_hlac_specificity" not in set(ingestible_processing_assay_datasets())

    # All five KIRs from the published PubMed 37683038 abstract are present.
    machinery = set(entry["active_machinery"])
    assert {"KIR2DL1", "KIR2DL2", "KIR2DL3", "KIR2DS1", "KIR2DS4"} <= machinery

    # Preprint citation is explicitly versioned.
    preprint = entry["preprint_reference"]
    assert preprint["doi"] == "10.1101/2023.02.06.527249v1"
    assert preprint["version"] == "v1"
    assert "2023.02.06.527249v1" in preprint["url"]

    # Flow cytometry, SPR receptor binding, and NK functional readouts are separated.
    roles = {r["role"]: r for r in entry["assay_roles"]}
    assert set(roles) == {"flow_cytometry_screen", "spr_receptor_binding", "nk_functional_readout"}
    assert "mhc_surface_stabilization" in entry["endpoints"]
    assert "kir_binding" in entry["endpoints"]
    assert "nk_degranulation_ifng" in entry["endpoints"]
    assert "SPR" in roles["spr_receptor_binding"]["method_basis"]


def test_1563_lampen_2013_restores_k562_proxy_and_provider_capture_provenance():
    overrides = load_pmid_overrides()
    entry = overrides[22898188]
    assert entry["cell_name"] == "K562"
    arm = entry["ms_samples"][0]
    assert arm["condition_id"] == "tap_deficient_cells_expressing_hla_e_01_03"
    assert arm["condition_background"] == "TAP_deficient"
    assert arm["condition_mhc_context"] == "mhc_transfectant"

    # Row classification restores K562 from generic IEDB "lymphoblast" while preserving raw input.
    res = classify_ms_row(
        process_type="No immunization",
        disease="",
        culture_condition="Cell Line / Clone",
        source_tissue="bone marrow",
        cell_name="lymphoblast",
        pmid=22898188,
        mhc_restriction="HLA-E*01:03",
    )
    assert res["cell_line_name"] == "K562"
    assert res["src_cell_line"] is True
    assert res["src_cancer"] is True
    assert res["src_ex_vivo"] is False

    # Expression anchor resolves parental K562 as a tier-2 proxy (never tier-1 exact, never HPA:bone marrow).
    anchor = resolve_sample_expression_anchor(
        sample_label=arm["sample_label"],
        cell_name=res["cell_line_name"],
        pmid=22898188,
        engineered=True,
        lineage_tissue="bone marrow",
        available_profiles={("K562", "depmap_rna"), ("HPA:bone marrow", "hpa_tissue")},
    )
    assert anchor.expression_key == "K562"
    assert anchor.expression_backend == "depmap_rna"
    assert anchor.expression_match_tier == 2
    assert anchor.expression_parent_key == "K562"

    # Study-level ms_acquisition retains IEDB provider provenance.
    acq = load_ms_acquisition()["pmids"][22898188]
    assert acq["ip_antibody"] == "W6/32"
    assert acq["instrument"] == "LTQ-FT Ultra"
    assert "2856154" in acq["source"]

    # Frozen v12/v13 sample replay restores K562, tier-2 proxy, W6/32, LTQ-FT Ultra, and capture_reference.
    frozen_sample = pd.DataFrame(
        [
            {
                "sample_id": "pmid22898188:601d72c90be9",
                "pmid": 22898188,
                "source": "iedb",
                "mhc_class": "non-classical",
                "mhc_species": "Homo sapiens",
                "host_species": "Homo sapiens",
                "mhc_restriction": "HLA-E*01:03",
                "cell_name": "lymphoblast",
                "cell_line_name": "lymphoblast",
                "source_tissue": "bone marrow",
                "sample_label": "TAP-deficient cells expressing HLA-E*01:03",
                "attributed_sample_label": "",
                "condition_id": "tap_deficient_cells_expressing_hla_e_01_03",
                "condition_background": "TAP_deficient",
                "condition_mhc_context": "",
                "line_key": "HPA:bone marrow",
                "expression_backend": "hpa_tissue",
                "expression_match_tier": 5,
                "expression_parent_key": "",
                "has_line_expression": True,
                "ip_antibody": "",
                "mhc_capture_locus": "",
                "instrument": "",
                "instrument_type": "",
                "instrument_family": "unknown",
                "ms1_resolution_tier": "unknown",
            }
        ]
    )
    scope_sample_captures(frozen_sample)
    refreshed = _refresh_curated_sample_context(
        frozen_sample,
        indexed_expression_pairs=frozenset(
            {("K562", "depmap_rna"), ("HPA:bone marrow", "hpa_tissue")}
        ),
    )
    row = refreshed.iloc[0]
    assert row["cell_line_name"] == "K562"
    assert row["condition_mhc_context"] == "mhc_transfectant"
    assert row["condition_background"] == "TAP_deficient"
    assert row["line_key"] == "K562"
    assert row["expression_backend"] == "depmap_rna"
    assert int(row["expression_match_tier"]) == 2
    assert row["expression_parent_key"] == "K562"
    assert bool(row["has_line_expression"]) is True
    assert row["ip_antibody"] == "W6/32"
    assert row["mhc_capture_locus"] == "HLA-E"
    assert row["instrument"] == "LTQ-FT Ultra"
    assert row["instrument_family"] == "fticr"
    assert row["capture_reference"] == "https://www.iedb.org/assay/2856154"

    # Observation-level capture attachment also preserves provider provenance.
    obs = pd.DataFrame(
        [
            {
                "pmid": 22898188,
                "source": "iedb",
                "mhc_class": "non-classical",
                "mhc_species": "Homo sapiens",
                "mhc_restriction": "HLA-E*01:03",
                "ip_antibody": "",
                "instrument": "",
            }
        ]
    )
    attach_ms_captures(obs, export=True)
    assert obs.at[0, "ip_antibody"] == "W6/32"
    assert obs.at[0, "instrument"] == "LTQ-FT Ultra"
    assert obs.at[0, "capture_reference"] == "https://www.iedb.org/assay/2856154"
