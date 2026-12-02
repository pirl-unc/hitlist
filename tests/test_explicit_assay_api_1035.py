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

"""Tests for #1035: explicit per-assay loaders, bundle helpers, and modality aliases."""

from __future__ import annotations

import inspect

import pytest

import hitlist
from hitlist import _DEPRECATED_API, _PUBLIC_API
from hitlist.dataset import BUNDLE_TABLE_ALIASES, MS_LIGAND_FILE
from hitlist.observations import (
    load_all_evidence,
    load_binding,
    load_mhc_binding,
    load_mhc_elution,
    load_observations,
    load_other_assays,
    load_other_mhc_assays,
)


def test_1035_explicit_per_assay_api_promoted_and_legacy_deprecated():
    expected_public = {
        "load_mhc_elution",
        "load_mhc_binding",
        "load_other_mhc_assays",
        "load_bulk_proteomics",
        "build_mhc_bundle",
        "ensure_mhc_bundle_built",
        "mhc_bundle_is_current",
        "generate_mhc_elution_table",
        "verify_package",
    }
    assert expected_public <= set(_PUBLIC_API)
    assert expected_public <= set(hitlist.__all__)
    assert len(hitlist.__all__) <= 42

    replacements = {
        "load_observations": "load_mhc_elution",
        "load_ms_observations": "load_mhc_elution",
        "load_binding": "load_mhc_binding",
        "load_other_assays": "load_other_mhc_assays",
        "build_observations": "build_mhc_bundle",
        "ensure_observations_built": "ensure_mhc_bundle_built",
        "observations_cache_is_current": "mhc_bundle_is_current",
        "generate_observations_table": "generate_mhc_elution_table",
    }
    for old_name, new_name in replacements.items():
        assert old_name in _DEPRECATED_API
        assert old_name not in hitlist.__all__
        with pytest.warns(DeprecationWarning, match=rf"hitlist\.{new_name}"):
            resolved = getattr(hitlist, old_name)
        assert callable(resolved)


def test_1035_explicit_loaders_preserve_full_signatures():
    assert inspect.signature(load_mhc_elution) == inspect.signature(load_observations)
    assert inspect.signature(load_mhc_binding) == inspect.signature(load_binding)
    assert inspect.signature(load_other_mhc_assays) == inspect.signature(load_other_assays)
    assert load_mhc_elution.__name__ == "load_mhc_elution"
    assert load_mhc_binding.__name__ == "load_mhc_binding"
    assert load_other_mhc_assays.__name__ == "load_other_mhc_assays"


def test_1035_explicit_modality_aliases_in_bundle_path_and_load_all_evidence(tmp_path):
    assert BUNDLE_TABLE_ALIASES["mhc_elution"] == MS_LIGAND_FILE
    assert BUNDLE_TABLE_ALIASES["mhc_binding"] == "binding.parquet"
    assert BUNDLE_TABLE_ALIASES["other_mhc"] == "other_assays.parquet"
    assert BUNDLE_TABLE_ALIASES["bulk_proteomics"] == "bulk_proteomics.parquet"

    # Explicit modality names accepted by load_all_evidence alongside short names.
    with hitlist.dataset_snapshot(directory=tmp_path):
        empty = load_all_evidence(modalities=("mhc_elution", "mhc_binding", "other_mhc"))
    assert empty.empty
    assert "evidence_kind" in empty.columns

    with pytest.raises(ValueError, match="Unknown evidence modality"):
        load_all_evidence(modalities=("mhc_elution", "unknown_modality"))
