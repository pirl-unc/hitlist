"""Regression tests for #63 hot-path optimizations (curation, supplement, indexer)."""

from __future__ import annotations

import pandas as pd
import pytest

from hitlist import curation
from hitlist.indexer import get_index
from hitlist.supplement_peptidoforms import peptidoform_keys, supplementary_peptidoforms


class TestMhcFieldScanOptimization:
    def test_multi_allele_space_list_avoids_quadratic_parses(self):
        curation._mhc_field_scan.cache_clear()
        text = (
            "HLA-A*02:01 HLA-A*03:01 HLA-B*07:02 HLA-B*44:02 "
            "HLA-C*05:01 HLA-C*07:02 HLA-DRB1*01:01 HLA-DRB1*04:01"
        )
        before_misses = curation._cached_parse.cache_info().misses
        spans, unparsed = curation._mhc_field_scan(text)
        after_misses = curation._cached_parse.cache_info().misses
        assert unparsed == ()
        assert [sp for sp, _ in spans] == text.split()
        # O(N) parses (<= 8 unique alleles), not O(N^2) = 36+ doomed sub-slices.
        assert (after_misses - before_misses) <= 8

    @pytest.mark.parametrize(
        ("text", "expected_spans", "expected_unparsed"),
        [
            ("HLA class I", ["HLA class I"], ()),
            ("Carassius gibelio class II", ["Carassius gibelio class II"], ()),
            ("HLA A2", ["HLA A2"], ()),
            ("H-2 Db", ["H-2 Db"], ()),
            ("BoLA N*018:01", ["BoLA N*018:01"], ()),
            ("HLA-DQA1*01:02 / HLA-DQB1*06:02", ["HLA-DQA1*01:02 / HLA-DQB1*06:02"], ()),
            (
                "HLA-DQA1*01:02 / HLA-DQB1*06:02 HLA-A*02:01",
                ["HLA-DQA1*01:02 / HLA-DQB1*06:02", "HLA-A*02:01"],
                (),
            ),
            ("HLA-A*02:01 Y84C mutant", ["HLA-A*02:01 Y84C mutant"], ()),
            (
                "H-2Kb E76C mutant HLA-A*02:01",
                ["H-2Kb E76C mutant", "HLA-A*02:01"],
                (),
            ),
            (
                "HLA-A*02:01 HLA-B*07:02 HLA class II",
                ["HLA-A*02:01", "HLA-B*07:02", "HLA class II"],
                (),
            ),
            ("HLA-A*02:01, HLA-B*07:NEW", ["HLA-A*02:01"], ("HLA-B*07:NEW",)),
            ("HLA-A*02:01; HLA class II", ["HLA-A*02:01", "HLA class II"], ()),
        ],
    )
    def test_multi_token_and_mixed_cases_preserved(self, text, expected_spans, expected_unparsed):
        spans, unparsed = curation._mhc_field_scan(text)
        assert [sp for sp, _ in spans] == expected_spans
        assert unparsed == expected_unparsed

    @pytest.mark.parametrize("bad", ["Y84C", "mutant", "HLA-A*02:01 mutant", "HLA-B*08:01 E76C"])
    def test_unassigned_mutation_still_raises(self, bad):
        with pytest.raises(ValueError, match="mutation"):
            curation._mhc_field_scan(bad)


class TestSupplementaryPeptidoformsOptimization:
    def test_fast_path_without_chemistry_columns_and_policy(self):
        frame = pd.DataFrame({"peptide": ["SIINFEKL", "GILGFVFTL"]})
        res_unknown = supplementary_peptidoforms(frame, {})
        assert res_unknown["has_ptm"].dtype.name == "boolean"
        assert res_unknown["has_ptm"].isna().all()
        assert (res_unknown["peptidoform_review_status"] == "unknown").all()
        assert (res_unknown["_peptidoform_suffix"] == "").all()
        assert list(res_unknown["peptide_extended"]) == ["SIINFEKL", "GILGFVFTL"]

        policy = {"status": "unmodified", "reference": "PMID:123", "locator": "Table S1"}
        res_pol = supplementary_peptidoforms(frame, {"peptidoform_policy": policy})
        assert (res_pol["has_ptm"] == False).all()  # noqa: E712
        assert (res_pol["peptidoform_review_status"] == "source_policy_unmodified").all()
        assert (res_pol["_peptidoform_suffix"].str.startswith(":form:")).all()
        assert res_pol["_peptidoform_suffix"].nunique() == 1

    def test_row_level_chemistry_and_peptidoform_keys(self):
        frame = pd.DataFrame(
            {
                "peptide": ["SIINFEKL", "GILGFVFTL", "ELAGIGILTV"],
                "has_ptm": ["", "true", "false"],
                "peptide_modifications": ["", "OX:M", ""],
                "peptide_extended": ["SIINFEKL", "GILGFVFTL(ox)", "ELAGIGILTV(ox)"],
            }
        )
        res = supplementary_peptidoforms(frame, {})
        assert pd.isna(res.loc[0, "has_ptm"])
        assert res.loc[1, "has_ptm"] == True  # noqa: E712
        assert res.loc[1, "peptidoform_review_status"] == "reported_modified"
        assert pd.isna(res.loc[2, "has_ptm"])
        assert res.loc[2, "peptidoform_review_status"] == "conflicting"

        keys = peptidoform_keys(res.assign(peptide=frame["peptide"]))
        assert len(keys) == 3
        assert keys.iloc[0] == '["","",""]'
        assert keys.iloc[1] != keys.iloc[0]


class TestVectorizedGetIndex:
    def test_get_index_merged_and_all(self, monkeypatch):
        sample_obs = pd.DataFrame(
            {
                "source": ["iedb", "iedb", "cedar", "iedb"],
                "pmid": [100, 100, 100, 200],
                "mhc_class": ["I", "I", "I", "II"],
                "mhc_species": ["Homo sapiens"] * 4,
                "peptide": ["SIINFEKL", "SIINFEKL", "GILGFVFTL", "PKYVKQNTLKLAT"],
                "mhc_restriction": ["HLA-A*02:01", "HLA-A*02:01", "HLA-A*02:01", "HLA-DRB1*01:01"],
            }
        )
        monkeypatch.setattr("hitlist.observations.is_built", lambda: True)
        monkeypatch.setattr(
            "hitlist.observations.load_observations", lambda source=None: sample_obs
        )

        study_merged, alleles = get_index(source="merged")
        assert list(study_merged.columns) == [
            "source",
            "pmid",
            "mhc_class",
            "mhc_species",
            "n_peptides",
            "n_observations",
        ]
        row_100 = study_merged.loc[study_merged["pmid"] == 100].iloc[0]
        assert row_100["source"] == "iedb+cedar"
        assert row_100["n_peptides"] == 2
        assert row_100["n_observations"] == 3
        assert alleles.loc[alleles["allele"] == "HLA-A*02:01", "n_occurrences"].iloc[0] == 3

        study_all, _ = get_index(source="all")
        iedb_100 = study_all.loc[(study_all["source"] == "iedb") & (study_all["pmid"] == 100)].iloc[
            0
        ]
        assert iedb_100["n_peptides"] == 1
        assert iedb_100["n_observations"] == 2


class TestExportRowDictsOptimization:
    def test_frame_row_dicts_preserves_values_and_handles_empty(self):
        from hitlist.export import _frame_row_dicts

        assert _frame_row_dicts(pd.DataFrame()) == []
        df = pd.DataFrame(
            {
                "pmid": pd.Series([100, 200], dtype="Int64"),
                "label": pd.Series(["ArmA", "ArmB"], dtype="string"),
                "flag": [True, False],
            }
        )
        rows = _frame_row_dicts(df)
        assert rows == [
            {"pmid": 100, "label": "ArmA", "flag": True},
            {"pmid": 200, "label": "ArmB", "flag": False},
        ]
        subset = _frame_row_dicts(df, ("pmid", "label", "missing_col"))
        assert subset == [
            {"pmid": 100, "label": "ArmA"},
            {"pmid": 200, "label": "ArmB"},
        ]
