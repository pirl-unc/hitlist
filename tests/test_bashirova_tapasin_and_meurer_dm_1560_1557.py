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

"""Unit tests for #1560 (Bashirova tapasin_dependence_score) and #1557 (Meurer HLA-DM arms)."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from hitlist.curation import load_pmid_overrides
from hitlist.processing_assays import (
    ENDPOINT_FAMILY_VALUES,
    load_processing_assays_registry,
    parse_bashirova_2020_tapasin_dependence,
)
from hitlist.quantitative_ms import parse_meurer_2021_dp_dm_supplements
from hitlist.training_corpus import (
    _harmonize_processing_assays_frame,
    _refresh_curated_sample_context,
    derive_sample_processing_stages,
)


def test_1560_bashirova_uses_tapasin_dependence_score_and_preserves_all_97_values():
    assert "tapasin_dependence_score" in ENDPOINT_FAMILY_VALUES
    assert "tapasin_independence_score" not in ENDPOINT_FAMILY_VALUES

    reg = load_processing_assays_registry()["bashirova_2020_tapasin_dependence"]
    assert reg["endpoints"] == ["tapasin_dependence_score"]

    df = parse_bashirova_2020_tapasin_dependence()
    assert len(df) == 97
    assert set(df["endpoint"]) == {"tapasin_dependence_score"}
    assert set(df["quant_unit"]) == {"mfi_ratio_tpn_plus_over_minus"}
    assert set(df["assay_method"]) == {
        "flow_cytometry_surface_mfi_ratio_721_220_plus_over_minus_tpn"
    }

    b4402 = df[df["mhc_allele_set"] == "HLA-B*44:02"].iloc[0]
    b4405 = df[df["mhc_allele_set"] == "HLA-B*44:05"].iloc[0]
    assert b4402["quant_value"] == pytest.approx(190.40)
    assert b4405["quant_value"] == pytest.approx(1.82)
    assert b4402["log2_fc_vs_control"] == pytest.approx(math.log2(190.40))
    assert b4405["log2_fc_vs_control"] == pytest.approx(math.log2(1.82))
    assert ";sd=" in b4402["source_locator"]

    # Legacy frozen processing_assays rows with the inverted label are normalized cleanly on export.
    legacy = df.head(3).copy()
    legacy["endpoint"] = "tapasin_independence_score"
    harmonized = _harmonize_processing_assays_frame(legacy)
    assert set(harmonized["measurement_kind"]) == {"tapasin_dependence_score"}
    assert harmonized["measurement_value"].tolist() == pytest.approx(legacy["quant_value"].tolist())
    assert harmonized["log2_fc_vs_control"].tolist() == pytest.approx(
        legacy["log2_fc_vs_control"].tolist()
    )
    assert harmonized["source_locator"].tolist() == legacy["source_locator"].tolist()


def test_1557_meurer_2021_aligns_four_dm_negative_arms_without_conflating_knockout(tmp_path):
    entry = load_pmid_overrides()[33025005]
    arms = {a["condition_id"]: a for a in entry["ms_samples"]}

    dm_neg = {"dp10_a", "dp10_b", "dp402_a", "dp402_b"}
    dm_pos = {"dp10_dm_a", "dp10_dm_b", "dp401_dm_a", "dp401_dm_b", "dp402_dm_a", "dp402_dm_b"}
    assert set(arms) == dm_neg | dm_pos

    for cid in dm_neg:
        assert arms[cid].get("condition_background") == "HLA-DM_negative"
        assert not arms[cid].get("condition_knockout_genes")
        assert arms[cid].get("condition_transduction") == "none"

    for cid in dm_pos:
        assert not arms[cid].get("condition_background")
        assert not arms[cid].get("condition_knockout_genes")
        assert arms[cid].get("condition_transduction") == "HLA-DM"

    # Build tiny synthetic supplement fixtures for all 10 Meurer arms to exercise qMS stage derivation.
    sup_dir = tmp_path / "meurer"
    sup_dir.mkdir()
    for cid in sorted(dm_neg | dm_pos):
        pd.DataFrame(
            [
                {
                    "peptide": "ACDEFGHIKLMNPQ",
                    "mhc_class": "II",
                    "mhc_restriction": arms[cid]["mhc"],
                    "attributed_sample_label": arms[cid]["sample_label"],
                    "n_supporting_psms": 5,
                    "n_acquisitions": 2,
                    "source_accession": "PXD017154",
                }
            ]
        ).to_csv(sup_dir / f"meurer_2021_dp_dm_{cid}.csv.gz", index=False, compression="gzip")

    # Frozen v12/v13 samples lacking condition_background are refreshed from curation and aligned with qMS.
    frozen_samples = pd.DataFrame(
        [
            {
                "sample_id": f"pmid33025005:{cid}",
                "pmid": 33025005,
                "condition_id": cid,
                "mhc_class": "II",
                "mhc_species": "Homo sapiens",
                "host_species": "Homo sapiens",
                "condition_knockout_genes": "",
                "condition_mhc_context": "mhc_transfectant;monoallelic",
                "condition_drugs": "",
                "condition_background": "",
                "condition_transduction": "HLA-DM" if cid in dm_pos else "none",
                "cell_line_name": "HeLa",
                "source_tissue": "Cervix",
                "sample_label": cid.upper(),
                "attributed_sample_label": cid.upper(),
                "line_key": "HELA",
                "expression_backend": "depmap_rna",
                "expression_match_tier": 2,
                "expression_parent_key": "HeLa",
                "has_line_expression": True,
            }
            for cid in sorted(dm_neg | dm_pos)
        ]
    )
    refreshed = _refresh_curated_sample_context(
        frozen_samples, indexed_expression_pairs=frozenset({("HELA", "depmap_rna")})
    )

    qms = parse_meurer_2021_dp_dm_supplements(sup_dir)
    qms_stages = (
        qms.groupby("condition_id")[
            ["included_processing_stages", "excluded_processing_stages", "absent_machinery"]
        ]
        .first()
        .to_dict("index")
    )

    for _, row in refreshed.iterrows():
        cid = row["condition_id"]
        pway, inc, exc, _, absent = derive_sample_processing_stages(
            row["mhc_class"],
            condition_knockout_genes=row["condition_knockout_genes"],
            condition_mhc_context=row["condition_mhc_context"],
            condition_drugs=row["condition_drugs"],
            condition_background=row["condition_background"],
            condition_transduction=row["condition_transduction"],
        )
        assert pway == "endogenous_whole_cell"
        # Knockout genes remain strictly empty on background-absent arms.
        assert row["condition_knockout_genes"] == ""
        q_info = qms_stages[cid]
        assert set(inc.split(";")) == set(q_info["included_processing_stages"].split(";"))
        assert ("hla_dm_do_editing" in exc.split(";")) == (
            "hla_dm_do_editing" in q_info["excluded_processing_stages"].split(";")
        )
        assert absent == q_info["absent_machinery"]
        if cid in dm_neg:
            assert row["condition_background"] == "HLA-DM_negative"
            assert "hla_dm_do_editing" not in inc.split(";")
            assert "hla_dm_do_editing" in exc.split(";")
            assert absent == "HLA-DM"
        else:
            assert "hla_dm_do_editing" in inc.split(";")
            assert "hla_dm_do_editing" not in exc.split(";")
            assert absent == ""
