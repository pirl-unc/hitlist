"""Primary-literature evidence for cross-species experimental contexts.

The derived ``is_chimeric``, ``is_engineered_mhc`` and ``xenograft`` flags are
useful search leads, but they are functions of the same species labels they
would otherwise appear to validate.  This module reads an independent,
arm-scoped literature registry.  A record reaches an MS sample only through an
exact ``(pmid, condition_id)`` link; records without that link remain available
for audit and cannot be broadcast over a whole study.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from os.path import dirname, join
from types import MappingProxyType

import pandas as pd

from .curation_yaml import load_curation_yaml

SPECIES_CONTEXT_STATUS_VALUES = ("resolved", "partial", "unresolved")
SPECIES_CONTEXT_KIND_VALUES = (
    "culture_supplement",
    "exogenous_antigen",
    "mhc_transfectant",
    "mhc_transgenic",
    "native",
    "xenograft",
    "xenograft_derived_culture",
)
EFFECTOR_RECEPTOR_FAMILY_VALUES = (
    "tcr_cd8",
    "tcr_cd4",
    "tcr_dn",
    "tcr_gd",
    "nkg2a_cd94",
    "nkg2c_cd94",
    "kir",
    "lilrb1",
    "lilrb2",
    "unknown",
)
_EFFECTOR_RECEPTOR_FAMILY_SET = frozenset(EFFECTOR_RECEPTOR_FAMILY_VALUES)

# Ordered exactly as the columns appear in sample and observation exports.
SPECIES_CONTEXT_FIELDS = MappingProxyType(
    {
        "species_context_id": "stable literature-context identity within one PMID",
        "species_context_status": (
            "review result: resolved, partial, or unresolved; independent of derived flags"
        ),
        "species_context_scope": "the exact experimental material or arm reviewed",
        "species_context_kind": (
            "sorted semicolon-separated mechanisms supported by the primary source"
        ),
        "species_context_reference": (
            "primary-source URL or identifier plus the section, table, figure, or supplement"
        ),
        "presenting_species": (
            "species of the cells or tissue carrying the immunoprecipitated MHC"
        ),
        "in_vivo_host_species": "host species containing the material when it was harvested",
        "lineage_host_species": (
            "earlier host species in the material's passage history, absent at harvest"
        ),
        "introduced_mhc_species": "species origin of an experimentally introduced MHC",
        "mhc_groove_species": (
            "species origin of the peptide-binding groove (alpha1/alpha2 or alpha1/beta1) "
            "when explicitly established for engineered or chimeric MHC systems (#1128)"
        ),
        "mhc_stalk_species": (
            "species origin of the membrane-proximal / coreceptor-binding stalk "
            "(alpha3 for Class I; alpha2/beta2 for Class II), e.g. Mus musculus in "
            "AAD/HHD/A2-Kb chimeric transgenic mice (#1128)"
        ),
        "mhc_stalk_allele": (
            "canonical allele of a chimeric or swapped stalk domain (e.g. H2-Dd in AAD, "
            "H2-Db in HHD/T11D3/T23D3, H2-Kb in HLA-A2.1/Kb) (#1128)"
        ),
        "b2m_species": (
            "species origin of the associated beta-2-microglobulin light chain for "
            "Class I molecules (empty for Class II) (#1128)"
        ),
        "effector_species": (
            "species of immune effector cells (e.g. adoptive T cells) when distinct from "
            "host or presenting cells (#46)"
        ),
        "effector_receptor_family": (
            "controlled immune effector receptor / coreceptor family (tcr_cd8, tcr_cd4, "
            "tcr_dn, tcr_gd, nkg2a_cd94, nkg2c_cd94, kir, lilrb1, lilrb2, unknown; "
            "empty when no effector readout is present) (#1128)"
        ),
        "mhc_donor_individual": (
            "identifier for the HLA/MHC donor individual when an engineered-MHC system "
            "carries allele provenance distinct from the host or effector donor (#46)"
        ),
        "supported_foreign_species": (
            "foreign peptide-source species independently supported for this context"
        ),
        "reviewed_candidate_species": (
            "candidate source species reviewed, including unsupported candidates"
        ),
        "species_context_note": (
            "curator conclusion, including the unresolved boundary of the evidence"
        ),
    }
)
SPECIES_CONTEXT_COLUMNS = tuple(SPECIES_CONTEXT_FIELDS)

# These describe one review record, rather than a biological fact that can be
# retained when every candidate arm independently agrees on it.
ARM_SPECIFIC_SPECIES_CONTEXT_COLUMNS = frozenset(
    {
        "species_context_id",
        "species_context_status",
        "species_context_scope",
        "species_context_reference",
        "reviewed_candidate_species",
        "species_context_note",
    }
)

_TOP_LEVEL_FIELDS = frozenset({"schema_version", "inventory", "records"})
_RECORD_FIELDS = frozenset({"pmid", "condition_ids", *SPECIES_CONTEXT_COLUMNS})
_CONTEXT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_]*$")
_MULTI_VALUE_FIELDS = (
    "species_context_kind",
    "supported_foreign_species",
    "reviewed_candidate_species",
)


def _data_path() -> str:
    return join(dirname(__file__), "data", "species_contexts.yaml")


def empty_species_context_columns() -> dict[str, str]:
    """Return the empty export record for evidence not linked to a sample."""

    return dict.fromkeys(SPECIES_CONTEXT_COLUMNS, "")


def _validate_multivalue(record: dict, field: str, where: str) -> None:
    value = record.get(field, "")
    if not isinstance(value, str):
        raise ValueError(f"{where}: {field} must be a string")
    if not value:
        return
    tokens = value.split(";")
    if any(not token or token != token.strip() for token in tokens):
        raise ValueError(f"{where}: {field} contains an empty or unstripped token")
    if tokens != sorted(set(tokens)):
        raise ValueError(f"{where}: {field} must be sorted and unique")


def _validate_record(record: dict, index: int) -> None:
    where = f"species_contexts records[{index}]"
    if not isinstance(record, dict):
        raise ValueError(f"{where} must be a mapping")
    unknown = sorted(set(record) - _RECORD_FIELDS)
    if unknown:
        raise ValueError(f"{where} has unknown field(s) {unknown}")
    missing = sorted(
        field
        for field in (
            "pmid",
            "species_context_id",
            "species_context_status",
            "species_context_scope",
            "species_context_reference",
            "species_context_note",
        )
        if not record.get(field)
    )
    if missing:
        raise ValueError(f"{where} is missing required field(s) {missing}")
    if type(record["pmid"]) is not int or record["pmid"] <= 0:
        raise ValueError(f"{where}: pmid must be a positive integer")
    if not _CONTEXT_ID_RE.fullmatch(record["species_context_id"]):
        raise ValueError(f"{where}: malformed species_context_id")
    status = record["species_context_status"]
    if status not in SPECIES_CONTEXT_STATUS_VALUES:
        raise ValueError(f"{where}: invalid species_context_status {status!r}")
    condition_ids = record.get("condition_ids", [])
    if (
        not isinstance(condition_ids, list)
        or any(
            not isinstance(value, str) or not _CONTEXT_ID_RE.fullmatch(value)
            for value in condition_ids
        )
        or condition_ids != sorted(set(condition_ids))
    ):
        raise ValueError(f"{where}: condition_ids must be sorted, unique IDs")
    for field in SPECIES_CONTEXT_COLUMNS:
        value = record.get(field, "")
        if not isinstance(value, str) or value != value.strip():
            raise ValueError(f"{where}: {field} must be a stripped string")
    for field in _MULTI_VALUE_FIELDS:
        _validate_multivalue(record, field, where)
    kinds = set(record.get("species_context_kind", "").split(";")) - {""}
    unknown_kinds = sorted(kinds - set(SPECIES_CONTEXT_KIND_VALUES))
    if unknown_kinds:
        raise ValueError(f"{where}: unknown species_context_kind token(s) {unknown_kinds}")
    if status == "resolved" and not kinds:
        raise ValueError(f"{where}: resolved context has no species_context_kind")
    if record.get("introduced_mhc_species") and not kinds.intersection(
        {"mhc_transfectant", "mhc_transgenic"}
    ):
        raise ValueError(f"{where}: introduced_mhc_species requires an MHC engineering kind")
    if record.get("lineage_host_species") and "xenograft_derived_culture" not in kinds:
        raise ValueError(f"{where}: lineage_host_species requires xenograft_derived_culture")
    if "xenograft" in kinds and not (
        record.get("presenting_species") and record.get("in_vivo_host_species")
    ):
        raise ValueError(f"{where}: xenograft requires presenting and in-vivo host species")
    if record.get("supported_foreign_species") and not kinds.intersection(
        {"culture_supplement", "exogenous_antigen"}
    ):
        raise ValueError(
            f"{where}: supported_foreign_species requires a foreign-source context kind"
        )
    if record.get("mhc_stalk_allele") and not record.get("mhc_stalk_species"):
        raise ValueError(f"{where}: mhc_stalk_allele requires mhc_stalk_species")
    receptor_family = record.get("effector_receptor_family", "")
    if receptor_family and receptor_family not in _EFFECTOR_RECEPTOR_FAMILY_SET:
        raise ValueError(f"{where}: invalid effector_receptor_family {receptor_family!r}")


@lru_cache(maxsize=1)
def load_species_contexts() -> dict:
    """Load and validate the packaged literature registry and review manifest."""

    payload = load_curation_yaml(_data_path()) or {}
    if not isinstance(payload, dict):
        raise ValueError("species_contexts.yaml must contain a mapping")
    unknown = sorted(set(payload) - _TOP_LEVEL_FIELDS)
    if unknown:
        raise ValueError(f"species_contexts.yaml has unknown top-level field(s) {unknown}")
    if payload.get("schema_version") != 1:
        raise ValueError("species_contexts.yaml schema_version must be 1")
    inventory = payload.get("inventory")
    records = payload.get("records")
    if not isinstance(inventory, dict) or not isinstance(records, list):
        raise ValueError("species_contexts.yaml requires inventory mapping and records list")
    identities: set[tuple[int, str]] = set()
    targets: set[tuple[int, str]] = set()
    for index, record in enumerate(records):
        _validate_record(record, index)
        identity = (record["pmid"], record["species_context_id"])
        if identity in identities:
            raise ValueError(f"duplicate species context identity {identity}")
        identities.add(identity)
        for condition_id in record.get("condition_ids", []):
            target = (record["pmid"], condition_id)
            if target in targets:
                raise ValueError(f"condition target {target} has multiple species contexts")
            targets.add(target)

    reviewed = inventory.get("reviewed_pmids")
    queued = inventory.get("review_queue_pmids")
    if (
        not isinstance(reviewed, list)
        or reviewed != sorted(set(reviewed))
        or not isinstance(queued, list)
        or queued != sorted(set(queued))
        or set(reviewed).intersection(queued)
    ):
        raise ValueError("inventory PMID lists must be sorted, unique, and disjoint")
    record_pmids = {record["pmid"] for record in records}
    if record_pmids != set(reviewed):
        raise ValueError("inventory reviewed_pmids must equal the PMIDs represented by records")
    expected_counts = {
        "n_reviewed_pmids": len(reviewed),
        "n_review_queue_pmids": len(queued),
    }
    for field, expected in expected_counts.items():
        if inventory.get(field) != expected:
            raise ValueError(f"inventory {field} must equal {expected}")
    return payload


def validate_species_context_condition_links(overrides: dict[int, dict]) -> None:
    """Require every declared condition target to exist in PMID curation."""

    for record in load_species_contexts()["records"]:
        if not record.get("condition_ids"):
            continue
        # Tests and downstream tools may load a deliberately small synthetic
        # PMID registry. Validate links for studies present in that registry;
        # absence of an unrelated packaged study says nothing about its links.
        if record["pmid"] not in overrides:
            continue
        known = {
            sample.get("condition_id")
            for sample in overrides.get(record["pmid"], {}).get("ms_samples", [])
        }
        missing = sorted(set(record["condition_ids"]) - known)
        if missing:
            raise ValueError(
                f"PMID {record['pmid']} species context {record['species_context_id']}: "
                f"unknown condition_id target(s) {missing}"
            )


@lru_cache(maxsize=1)
def _condition_index() -> dict[tuple[int, str], dict[str, str]]:
    index = {}
    for record in load_species_contexts()["records"]:
        exported = {column: record.get(column, "") for column in SPECIES_CONTEXT_COLUMNS}
        for condition_id in record.get("condition_ids", []):
            index[(record["pmid"], condition_id)] = exported
    return index


def species_context_for_sample(pmid: int, condition_id: str) -> dict[str, str]:
    """Return independently sourced context for an exactly linked sample."""

    return dict(_condition_index().get((pmid, condition_id), empty_species_context_columns()))


def generate_species_contexts_table() -> pd.DataFrame:
    """Return every reviewed literature context, including unattached records."""

    columns = ["pmid", "condition_ids", *SPECIES_CONTEXT_COLUMNS]
    rows = []
    for record in load_species_contexts()["records"]:
        row = {column: record.get(column, "") for column in columns}
        row["condition_ids"] = ";".join(record.get("condition_ids", []))
        rows.append(row)
    return pd.DataFrame(rows, columns=columns)


# ── Chimeric MHC construct registry & effector receptor classifier (#1128) ───

_CHIMERIC_CONSTRUCT_REQUIRED_FIELDS = frozenset(
    {
        "construct_id",
        "label",
        "mhc_class",
        "mhc_groove_species",
        "mhc_groove_allele",
        "mhc_stalk_species",
        "mhc_stalk_allele",
        "b2m_species",
        "host_species",
        "is_chimeric_stalk",
        "endogenous_mhc_ko",
        "pmid",
        "reference",
        "host_patterns",
    }
)


@dataclass(frozen=True)
class MhcConstructDomains:
    """Domain-level provenance of an MHC molecule's groove, stalk, and B2M (#1128)."""

    construct_id: str
    mhc_groove_species: str
    mhc_stalk_species: str
    mhc_stalk_allele: str
    b2m_species: str
    is_chimeric_stalk: bool
    reference_pmid: int | None


def _chimeric_constructs_path() -> str:
    return join(dirname(__file__), "data", "chimeric_mhc_constructs.yaml")


@lru_cache(maxsize=1)
def load_chimeric_mhc_constructs() -> dict:
    """Load and validate :file:`hitlist/data/chimeric_mhc_constructs.yaml` (#1128)."""

    payload = load_curation_yaml(_chimeric_constructs_path()) or {}
    if not isinstance(payload, dict):
        raise ValueError("chimeric_mhc_constructs.yaml must contain a mapping")
    if payload.get("schema_version") != 1:
        raise ValueError("chimeric_mhc_constructs.yaml schema_version must be 1")
    families = payload.get("effector_receptor_families")
    if not isinstance(families, dict) or set(families) != _EFFECTOR_RECEPTOR_FAMILY_SET:
        raise ValueError(
            "chimeric_mhc_constructs.yaml effector_receptor_families must match "
            "EFFECTOR_RECEPTOR_FAMILY_VALUES"
        )
    constructs = payload.get("constructs")
    if not isinstance(constructs, list) or not constructs:
        raise ValueError("chimeric_mhc_constructs.yaml must declare a non-empty constructs list")
    seen_ids: set[str] = set()
    for idx, entry in enumerate(constructs):
        where = f"chimeric_mhc_constructs constructs[{idx}]"
        if not isinstance(entry, dict):
            raise ValueError(f"{where} must be a mapping")
        missing = sorted(_CHIMERIC_CONSTRUCT_REQUIRED_FIELDS - set(entry))
        if missing:
            raise ValueError(f"{where} is missing required field(s) {missing}")
        cid = entry["construct_id"]
        if not isinstance(cid, str) or not _CONTEXT_ID_RE.fullmatch(cid):
            raise ValueError(f"{where}: malformed construct_id {cid!r}")
        if cid in seen_ids:
            raise ValueError(f"{where}: duplicate construct_id {cid!r}")
        seen_ids.add(cid)
        if type(entry["pmid"]) is not int or entry["pmid"] <= 0:
            raise ValueError(f"{where}: pmid must be a positive integer")
        if not isinstance(entry["is_chimeric_stalk"], bool):
            raise ValueError(f"{where}: is_chimeric_stalk must be a bool")
        patterns = entry["host_patterns"]
        if not isinstance(patterns, list) or not patterns:
            raise ValueError(f"{where}: host_patterns must be a non-empty list")
        for pat in patterns:
            re.compile(str(pat), re.IGNORECASE)
    return payload


@lru_cache(maxsize=1)
def _compiled_chimeric_constructs() -> tuple[tuple[dict, tuple[re.Pattern[str], ...]], ...]:
    compiled: list[tuple[dict, tuple[re.Pattern[str], ...]]] = []
    for entry in load_chimeric_mhc_constructs()["constructs"]:
        pats = tuple(re.compile(str(p), re.IGNORECASE) for p in entry["host_patterns"])
        compiled.append((entry, pats))
    return tuple(compiled)


def _normalize_class_bucket(mhc_class: str) -> str:
    raw = (mhc_class or "").strip().casefold()
    if not raw:
        return ""
    if raw in {"ii", "class ii", "mhc ii", "hla class ii", "2", "iia"}:
        return "II"
    if raw in {"ib", "ic", "id", "non-classical", "nonclassical"}:
        return "non-classical"
    if raw in {"i", "ia", "class i", "mhc i", "hla class i", "1"}:
        return "I"
    return ""


def resolve_mhc_construct_domains(
    *,
    host_name: str = "",
    apc_name: str = "",
    mhc_species: str = "",
    host_species: str = "",
    mhc_class: str = "",
) -> MhcConstructDomains:
    """Resolve groove, stalk, stalk allele, and B2M species from host/APC/MHC metadata (#1128).

    Matches named chimeric or transgenic constructs from
    :file:`hitlist/data/chimeric_mhc_constructs.yaml` first. When a named construct
    does not match:
    - Native syngeneic systems (``mhc_species == host_species``) inherit groove,
      stalk, and (for Class I / non-classical) B2M from ``mhc_species``.
    - Unspecified chimeric hosts (``mhc_species != host_species`` with no named
      construct) record ``mhc_groove_species = mhc_species`` while leaving
      ``mhc_stalk_species`` and ``b2m_species`` empty rather than guessing.
    """
    class_bucket = _normalize_class_bucket(mhc_class)
    combined = " ".join(part.strip() for part in (host_name, apc_name) if part and part.strip())
    if combined:
        for entry, patterns in _compiled_chimeric_constructs():
            entry_cls = _normalize_class_bucket(entry["mhc_class"])
            if class_bucket == "II" and entry_cls in {"I", "non-classical"}:
                continue
            if class_bucket in {"I", "non-classical"} and entry_cls == "II":
                continue
            if any(pat.search(combined) for pat in patterns):
                b2m = str(entry["b2m_species"] or "")
                if not b2m and entry_cls in {"I", "non-classical"} and host_species:
                    b2m = host_species
                return MhcConstructDomains(
                    construct_id=str(entry["construct_id"]),
                    mhc_groove_species=str(entry["mhc_groove_species"]),
                    mhc_stalk_species=str(entry["mhc_stalk_species"]),
                    mhc_stalk_allele=str(entry["mhc_stalk_allele"]),
                    b2m_species=b2m,
                    is_chimeric_stalk=bool(entry["is_chimeric_stalk"]),
                    reference_pmid=int(entry["pmid"]),
                )

    groove = (mhc_species or "").strip()
    host = (host_species or "").strip()
    if groove and host and groove == host:
        b2m = groove if class_bucket in {"I", "non-classical"} else ""
        return MhcConstructDomains(
            construct_id="",
            mhc_groove_species=groove,
            mhc_stalk_species=groove,
            mhc_stalk_allele="",
            b2m_species=b2m,
            is_chimeric_stalk=False,
            reference_pmid=None,
        )
    return MhcConstructDomains(
        construct_id="",
        mhc_groove_species=groove,
        mhc_stalk_species="",
        mhc_stalk_allele="",
        b2m_species="",
        is_chimeric_stalk=False,
        reference_pmid=None,
    )


_RECEPTOR_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("nkg2a_cd94", re.compile(r"\b(?:cd94\s*[/\-]\s*)?nkg2a\b|\bklrc1\b", re.IGNORECASE)),
    ("nkg2c_cd94", re.compile(r"\b(?:cd94\s*[/\-]\s*)?nkg2c\b|\bklrc2\b", re.IGNORECASE)),
    ("kir", re.compile(r"\bkir[23]d[ls]\d+[a-z0-9]*\b|\bkir\b", re.IGNORECASE)),
    ("lilrb1", re.compile(r"\blilrb1\b|\bilt-?2\b|\bcd85j\b", re.IGNORECASE)),
    ("lilrb2", re.compile(r"\blilrb2\b|\bilt-?4\b|\bcd85d\b", re.IGNORECASE)),
    (
        "tcr_gd",
        re.compile(
            r"gamma[\s\-]*delta|γδ|\bgd\s*t(?:[\s\-]*cell)?\b|\bv(?:gamma|delta)\d|\btr[gd]v\d",
            re.IGNORECASE,
        ),
    ),
    (
        "tcr_dn",
        re.compile(
            r"cd4[\-\u2212]\s*cd8[\-\u2212]|cd8[\-\u2212]\s*cd4[\-\u2212]|"
            r"double[\s\-]+negative|\bdn\s*t[\s\-]*cell|\bmait\b|\bi?nkt\b",
            re.IGNORECASE,
        ),
    ),
    (
        "tcr_cd8",
        re.compile(
            r"\bcd8(?:\+|\s*positive|\s*t[\s\-]*cell|\s*t\b)|\bctl\b|cytotoxic\s+t[\s\-]*lymphocyte",
            re.IGNORECASE,
        ),
    ),
    (
        "tcr_cd4",
        re.compile(
            r"\bcd4(?:\+|\s*positive|\s*t[\s\-]*cell|\s*t\b)|helper\s+t[\s\-]*cell|"
            r"\bth(?:1|2|17)\b|\btreg\b",
            re.IGNORECASE,
        ),
    ),
)


def classify_effector_receptor_family(
    *,
    effector_cell_name: str = "",
    effector_tcr_name: str = "",
    effector_culture_condition: str = "",
    assay_method: str = "",
    response_measured: str = "",
    reported_mhc_name: str = "",
) -> str:
    """Classify immune effector receptor / coreceptor family from explicit assay metadata (#1128).

    Returns a value in :data:`EFFECTOR_RECEPTOR_FAMILY_VALUES`, defaulting to
    ``"unknown"`` when coreceptor or innate-receptor identity is not explicitly
    reported (rather than guessing CD8 vs CD4 from MHC class alone).
    """
    text = " ".join(
        part.strip()
        for part in (
            effector_cell_name,
            effector_tcr_name,
            effector_culture_condition,
            assay_method,
            response_measured,
        )
        if part and part.strip()
    )
    if text:
        for family, pattern in _RECEPTOR_PATTERNS:
            if pattern.search(text):
                return family
    mhc_upper = (reported_mhc_name or "").strip().upper()
    if any(tok in mhc_upper for tok in ("MR1", "CD1A", "CD1B", "CD1C", "CD1D")):
        return "tcr_dn"
    return "unknown"


#: Canonical interacting coreceptor / innate receptor enum across NK/KIR/LILRB & T-cell tables (#1616).
CANONICAL_CORECEPTOR_VALUES: frozenset[str] = frozenset(
    {
        "CD8",
        "CD4",
        "NKG2A_CD94",
        "NKG2C_CD94",
        "KIR2DL1",
        "KIR2DL2",
        "KIR2DL3",
        "KIR2DS1",
        "KIR2DS2",
        "KIR2DS4",
        "KIR3DL1",
        "KIR3DS1",
        "LILRB1",
        "LILRB2",
    }
)

#: Canonical HGNC gene symbol(s) corresponding to each :data:`CANONICAL_CORECEPTOR_VALUES` entry.
CORECEPTOR_RECEPTOR_GENE_MAP: dict[str, str] = {
    "CD8": "CD8A;CD8B",
    "CD4": "CD4",
    "NKG2A_CD94": "KLRC1;KLRD1",
    "NKG2C_CD94": "KLRC2;KLRD1",
    "KIR2DL1": "KIR2DL1",
    "KIR2DL2": "KIR2DL2",
    "KIR2DL3": "KIR2DL3",
    "KIR2DS1": "KIR2DS1",
    "KIR2DS2": "KIR2DS2",
    "KIR2DS4": "KIR2DS4",
    "KIR3DL1": "KIR3DL1",
    "KIR3DS1": "KIR3DS1",
    "LILRB1": "LILRB1",
    "LILRB2": "LILRB2",
}

_CANONICAL_CORECEPTOR_LOOKUP: dict[str, str] = {
    **{k.casefold(): k for k in CANONICAL_CORECEPTOR_VALUES},
    "nkg2a:cd94": "NKG2A_CD94",
    "cd94/nkg2a": "NKG2A_CD94",
    "cd94-nkg2a": "NKG2A_CD94",
    "nkg2a": "NKG2A_CD94",
    "klrc1": "NKG2A_CD94",
    "nkg2c:cd94": "NKG2C_CD94",
    "cd94/nkg2c": "NKG2C_CD94",
    "cd94-nkg2c": "NKG2C_CD94",
    "nkg2c": "NKG2C_CD94",
    "klrc2": "NKG2C_CD94",
    "ilt2": "LILRB1",
    "ilt-2": "LILRB1",
    "cd85j": "LILRB1",
    "ilt4": "LILRB2",
    "ilt-4": "LILRB2",
    "cd85d": "LILRB2",
    "tcr_cd8": "CD8",
    "tcr_cd4": "CD4",
}

_KIR_GENE_RE = re.compile(r"\b(KIR[23]D[LS]\d+)\b", re.IGNORECASE)
_KIR_PREFIX_RE = re.compile(r"^(KIR[23]D[LS]\d+)(?:_|$)", re.IGNORECASE)
_KIR_GATE_TOKEN_RE = re.compile(r"(?:KIR)?([23]D[LS]\d+)([+-])", re.IGNORECASE)


def _normalize_single_canonical_receptor(raw: str) -> str | None:
    cleaned = (raw or "").strip()
    if not cleaned:
        return None
    hit = _CANONICAL_CORECEPTOR_LOOKUP.get(cleaned.casefold())
    if hit is not None:
        return hit
    pm = _KIR_PREFIX_RE.match(cleaned)
    if pm:
        cand = pm.group(1).upper()
        if cand in CANONICAL_CORECEPTOR_VALUES:
            return cand
    return None


def resolve_canonical_coreceptor(
    *,
    effector_receptor_family: str = "",
    effector_receptor_name: str = "",
    active_machinery: str = "",
    perturbation_target: str = "",
    effector_cell_name: str = "",
    effector_tcr_name: str = "",
    effector_culture_condition: str = "",
    assay_method: str = "",
    response_measured: str = "",
) -> tuple[str | None, str | None]:
    """Resolve canonical ``(coreceptor, receptor_gene)`` strictly from explicit evidence (#1616).

    Returns ``(None, None)`` when receptor/coreceptor identity is genuinely
    unreported, multi-receptor/ambiguous (e.g. dual-positive KIR gates or
    KIR-negative controls), or unmapped — never guessing ``CD8``/``CD4`` from
    MHC class alone.
    """
    # 1. Explicit canonical effector_receptor_name takes highest precedence.
    explicit = _normalize_single_canonical_receptor(effector_receptor_name)
    if explicit is not None:
        return explicit, CORECEPTOR_RECEPTOR_GENE_MAP[explicit]

    fam = (effector_receptor_family or "").strip().casefold()
    if fam in {"nkg2a_cd94", "nkg2c_cd94", "lilrb1", "lilrb2", "tcr_cd8", "tcr_cd4"}:
        canon = _CANONICAL_CORECEPTOR_LOOKUP[fam]
        return canon, CORECEPTOR_RECEPTOR_GENE_MAP[canon]

    # 2. KIR resolution from explicit single-KIR perturbation target, single-positive flow gate,
    #    or unambiguous single-KIR active_machinery (never collapsing dual-positive or negative gates).
    if fam == "kir" or (perturbation_target and "kir" in perturbation_target.casefold()):
        pt = (perturbation_target or "").strip()
        if pt:
            gate_matches = _KIR_GATE_TOKEN_RE.findall(pt)
            if gate_matches:
                positives = sorted(
                    {
                        f"KIR{tok.upper()}"
                        for tok, sign in gate_matches
                        if sign == "+" and f"KIR{tok.upper()}" in CANONICAL_CORECEPTOR_VALUES
                    }
                )
                if len(positives) == 1:
                    return positives[0], CORECEPTOR_RECEPTOR_GENE_MAP[positives[0]]
                return None, None
            from_pt = _normalize_single_canonical_receptor(pt)
            if from_pt is not None:
                return from_pt, CORECEPTOR_RECEPTOR_GENE_MAP[from_pt]

        if active_machinery:
            mach_kirs = sorted(
                {
                    m.upper()
                    for m in _KIR_GENE_RE.findall(active_machinery)
                    if m.upper() in CANONICAL_CORECEPTOR_VALUES
                }
            )
            if len(mach_kirs) == 1:
                return mach_kirs[0], CORECEPTOR_RECEPTOR_GENE_MAP[mach_kirs[0]]
            if len(mach_kirs) > 1:
                return None, None

    # 3. Free-text explicit receptor / coreceptor mention (T-cell or innate assay metadata).
    text = " ".join(
        part.strip()
        for part in (
            effector_cell_name,
            effector_tcr_name,
            effector_culture_condition,
            assay_method,
            response_measured,
        )
        if part and part.strip()
    )
    if text:
        text_kirs = sorted(
            {
                m.upper()
                for m in _KIR_GENE_RE.findall(text)
                if m.upper() in CANONICAL_CORECEPTOR_VALUES
            }
        )
        if len(text_kirs) == 1:
            return text_kirs[0], CORECEPTOR_RECEPTOR_GENE_MAP[text_kirs[0]]
        if len(text_kirs) > 1:
            return None, None
        inferred_fam = classify_effector_receptor_family(
            effector_cell_name=effector_cell_name,
            effector_tcr_name=effector_tcr_name,
            effector_culture_condition=effector_culture_condition,
            assay_method=assay_method,
            response_measured=response_measured,
        )
        if inferred_fam in {"nkg2a_cd94", "nkg2c_cd94", "lilrb1", "lilrb2", "tcr_cd8", "tcr_cd4"}:
            canon = _CANONICAL_CORECEPTOR_LOOKUP[inferred_fam]
            return canon, CORECEPTOR_RECEPTOR_GENE_MAP[canon]
    return None, None


def attach_canonical_coreceptor_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Populate nullable ``coreceptor`` and ``receptor_gene`` columns in place (#1616)."""
    import pandas as pd

    for col in ("coreceptor", "receptor_gene"):
        if col not in frame.columns:
            frame[col] = pd.Series(pd.NA, index=frame.index, dtype="string")
        else:
            raw_s = frame[col].astype("string")
            frame[col] = raw_s.where(raw_s.fillna("").str.strip().ne(""), None)
    if frame.empty:
        return frame
    needs = frame["coreceptor"].isna() | frame["receptor_gene"].isna()
    if not needs.any():
        return frame
    sub = frame.loc[needs]

    def _s(col_name: str) -> list[str]:
        if col_name not in sub.columns:
            return [""] * len(sub)
        return sub[col_name].astype("string").fillna("").tolist()

    keys = list(
        zip(
            _s("effector_receptor_family"),
            _s("effector_receptor_name"),
            _s("active_machinery"),
            _s("perturbation_target"),
            strict=True,
        )
    )
    cache_map = {
        k: resolve_canonical_coreceptor(
            effector_receptor_family=k[0],
            effector_receptor_name=k[1],
            active_machinery=k[2],
            perturbation_target=k[3],
        )
        for k in set(keys)
    }
    pairs = [cache_map[k] for k in keys]
    frame.loc[needs, "coreceptor"] = frame.loc[needs, "coreceptor"].combine_first(
        pd.Series(
            [p[0] if p[0] is not None else pd.NA for p in pairs],
            index=sub.index,
            dtype="string",
        )
    )
    frame.loc[needs, "receptor_gene"] = frame.loc[needs, "receptor_gene"].combine_first(
        pd.Series(
            [p[1] if p[1] is not None else pd.NA for p in pairs],
            index=sub.index,
            dtype="string",
        )
    )
    return frame
