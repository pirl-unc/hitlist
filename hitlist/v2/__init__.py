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

from .bronze import BronzeArtifact, bronze_root, ensure_bronze_table, ingest_iedb_cedar_bronze
from .proteome_mapper import (
    ProteomeSourceSpec,
    build_deduplicated_proteins,
    map_peptides_fast,
)
from .release import HitlistRelease, open_release, write_release
from .schema import (
    DIMENSION_TABLES,
    FACT_TABLES,
    FORMAT_NAME,
    OPTIONAL_TABLES,
    SCHEMA_VERSION,
    TABLE_SCHEMAS,
    align_table_to_schema,
    empty_table,
    validate_table_schema,
    verify_release_dir,
)

__all__ = [
    "DIMENSION_TABLES",
    "FACT_TABLES",
    "FORMAT_NAME",
    "OPTIONAL_TABLES",
    "SCHEMA_VERSION",
    "TABLE_SCHEMAS",
    "BronzeArtifact",
    "HitlistRelease",
    "ProteomeSourceSpec",
    "align_table_to_schema",
    "bronze_root",
    "build_deduplicated_proteins",
    "empty_table",
    "ensure_bronze_table",
    "ingest_iedb_cedar_bronze",
    "map_peptides_fast",
    "open_release",
    "validate_table_schema",
    "verify_release_dir",
    "write_release",
]
