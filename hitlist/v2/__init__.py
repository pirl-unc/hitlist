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

"""Backward-compatible shim for ``hitlist.release`` (#1829).

New code should import from :mod:`hitlist` (``hitlist.open_release``,
``hitlist.build_release``, ``hitlist.verify_release_dir``) or :mod:`hitlist.release`.
"""

from __future__ import annotations

from typing import Any

from .. import release as _release
from ..release import (
    BIOPHYSICAL_QUANTITY_VALUES,
    DIMENSION_TABLES,
    EXPRESSION_MODALITY_VALUES,
    EXPRESSION_QUANTITY_TYPE_VALUES,
    FACT_TABLES,
    FORMAT_NAME,
    MONOMER_CHEMISTRY_SCHEMA,
    MONOMER_KIND_VALUES,
    MRNA_ABUNDANCE_COLUMNS,
    OPTIONAL_TABLES,
    PEPTIDE_PROPERTIES_SCHEMA,
    PEPTIDE_PROPERTY_EVAL_REGIME_VALUES,
    PEPTIDE_PROPERTY_NAME_VALUES,
    PEPTIDE_TOPOLOGY_VALUES,
    PROTEIN_ABUNDANCE_COLUMNS,
    PROTEIN_ABUNDANCE_QUANTITY_TYPES,
    PROTEIN_SYNTHESIS_RATE_COLUMNS,
    PROTEIN_SYNTHESIS_RATE_QUANTITY_TYPES,
    QUALIFIER_PROVENANCE_VALUES,
    QUANTITATIVE_AFFINITY_ENDPOINTS,
    RNA_EXPRESSION_QUANTITY_TYPES,
    SCHEMA_VERSION,
    SMILES_SCOPE_VALUES,
    TABLE_SCHEMAS,
    TRANSLATION_EFFICIENCY_QUANTITY_TYPES,
    TRANSLATION_EFFICIENCY_SPECS,
    HitlistRelease,
    align_table_to_schema,
    empty_table,
    open_release,
    translation_efficiency_to_multiplier,
    validate_table_schema,
    validate_translation_efficiency_quantity_type,
    verify_release_dir,
    write_release,
)


def __getattr__(name: str) -> Any:
    return getattr(_release, name)


__all__ = list(_release.__all__)
