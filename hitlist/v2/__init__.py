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

"""Hitlist v2: unified normalized star-schema release, SHA-256 bronze cache, and fast proteome mapping (#1740)."""

from __future__ import annotations

from importlib import import_module
from typing import Any

from .release import HitlistRelease, open_release, write_release
from .schema import (
    BIOPHYSICAL_QUANTITY_VALUES,
    DIMENSION_TABLES,
    EXPRESSION_MODALITY_VALUES,
    EXPRESSION_QUANTITY_TYPE_VALUES,
    FACT_TABLES,
    FORMAT_NAME,
    MRNA_ABUNDANCE_COLUMNS,
    OPTIONAL_TABLES,
    PROTEIN_ABUNDANCE_COLUMNS,
    PROTEIN_ABUNDANCE_QUANTITY_TYPES,
    PROTEIN_SYNTHESIS_RATE_COLUMNS,
    PROTEIN_SYNTHESIS_RATE_QUANTITY_TYPES,
    RNA_EXPRESSION_QUANTITY_TYPES,
    SCHEMA_VERSION,
    TABLE_SCHEMAS,
    TRANSLATION_EFFICIENCY_QUANTITY_TYPES,
    align_table_to_schema,
    empty_table,
    validate_table_schema,
    verify_release_dir,
)
from .vocab import (
    TRANSLATION_EFFICIENCY_SPECS,
    translation_efficiency_to_multiplier,
    validate_translation_efficiency_quantity_type,
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "BronzeArtifact": (".bronze", "BronzeArtifact"),
    "bronze_root": (".bronze", "bronze_root"),
    "ensure_bronze_table": (".bronze", "ensure_bronze_table"),
    "ingest_iedb_cedar_bronze": (".bronze", "ingest_iedb_cedar_bronze"),
    "ProteomeSourceSpec": (".proteome_mapper", "ProteomeSourceSpec"),
    "build_deduplicated_proteins": (".proteome_mapper", "build_deduplicated_proteins"),
    "map_peptides_fast": (".proteome_mapper", "map_peptides_fast"),
    "build_v2_release": (".collate", "build_v2_release"),
    "fetch_pmid_years_ncbi": (".collate", "fetch_pmid_years_ncbi"),
    "ImgtTcrGermlineCatalog": (".collate", "ImgtTcrGermlineCatalog"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(import_module(mod_name, __name__), attr_name)
    globals()[name] = value
    return value


__all__ = [
    "BIOPHYSICAL_QUANTITY_VALUES",
    "DIMENSION_TABLES",
    "EXPRESSION_MODALITY_VALUES",
    "EXPRESSION_QUANTITY_TYPE_VALUES",
    "FACT_TABLES",
    "FORMAT_NAME",
    "MRNA_ABUNDANCE_COLUMNS",
    "OPTIONAL_TABLES",
    "PROTEIN_ABUNDANCE_COLUMNS",
    "PROTEIN_ABUNDANCE_QUANTITY_TYPES",
    "PROTEIN_SYNTHESIS_RATE_COLUMNS",
    "PROTEIN_SYNTHESIS_RATE_QUANTITY_TYPES",
    "RNA_EXPRESSION_QUANTITY_TYPES",
    "SCHEMA_VERSION",
    "TABLE_SCHEMAS",
    "TRANSLATION_EFFICIENCY_QUANTITY_TYPES",
    "TRANSLATION_EFFICIENCY_SPECS",
    "BronzeArtifact",
    "HitlistRelease",
    "ImgtTcrGermlineCatalog",
    "ProteomeSourceSpec",
    "align_table_to_schema",
    "bronze_root",
    "build_deduplicated_proteins",
    "build_v2_release",
    "empty_table",
    "ensure_bronze_table",
    "fetch_pmid_years_ncbi",
    "ingest_iedb_cedar_bronze",
    "map_peptides_fast",
    "open_release",
    "translation_efficiency_to_multiplier",
    "validate_table_schema",
    "validate_translation_efficiency_quantity_type",
    "verify_release_dir",
    "write_release",
]
