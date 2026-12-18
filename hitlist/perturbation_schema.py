"""Structured perturbation contrast schema and APM expression provenance (#945, #1294).

Normalizes curated ``pmid_overrides.yaml`` ``ms_samples`` arms and MS observation
frames into paired, contrast-ready perturbation records with:
- ``arm_id`` / ``control_arm_id``
- ``intervention_type`` (primary canonical intervention class; ``unresolved``
  when no affirmative baseline or intervention evidence is curated, ``mixed``
  when ``condition_status == "mixed"``)
- ``intervention_types`` (all active intervention axes, ``;``-delimited) and
  ``is_multi_factor`` / ``condition_combination`` for multi-factor arms
- ``is_control_arm`` / ``control_role`` (explicit experimental comparator role
  from ``condition_control``, kept distinct from the sample dimension's derived
  ``condition_category == "unperturbed"`` baseline flag)
- ``profiled`` (tri-state ``"true"`` / ``"false"`` / ``""``; explicitly unprofiled
  arms are excluded from measured comparisons by default while preserved in full
  inventory resolution when ``include_unprofiled=True``)
- ``target_gene`` (canonical HGNC ortholog symbol via :mod:`hitlist.apm_orthologs`)
- Structured exposure and context fields: ``stimulation``, ``transfection``,
  ``transduction``, ``antigen_exposure``, ``infection``, ``cytokines``, ``drugs``,
  ``variant_or_allele``, ``vehicle``, ``baseline_engineering``,
  ``antigen_expression_mode``, ``condition_status``, ``dose``, ``dose_unit``,
  ``exposure_duration_hours``
- Orthogonal lineage columns (``cell_lineage``, ``malignancy_status``,
  ``tumor_type``, ``activation_state``)

Also provides standardized expression provenance tags separating
``study_matched_measured`` RNA/proteomics from reference cell-line, tissue, and
primary-immune baselines.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import curation
from .apm_orthologs import map_apm_genes_to_canonical
from .cell_lineage import classify_cell_lineage
from .conditions import asserts_condition
from .curation_yaml import load_curation_yaml

_OVERRIDES_PATH = Path(__file__).resolve().parent / "data" / "pmid_overrides.yaml"

INTERVENTION_TYPES: tuple[str, ...] = (
    "knockout",
    "knockdown",
    "overexpression",
    "rescue",
    "cytokine",
    "small_molecule_drug",
    "infection",
    "maturation",
    "stimulation",
    "transfection",
    "antigen_exposure",
    "unperturbed_control",
    "mixed",
    "unresolved",
)

PERTURBED_INTERVENTION_TYPES: frozenset[str] = frozenset(INTERVENTION_TYPES) - {
    "unperturbed_control",
    "mixed",
    "unresolved",
}

ARM_CONDITION_LINKAGE_VALUES: tuple[str, ...] = (
    "direct_sample_condition",
    "direct_label_match",
    "single_arm_study",
    "homogeneous_multi_arm",
    "shared_multi_arm",
    "statement_excluded",
    "multi_arm_ambiguous",
    "unregistered_pmid",
)

OBSERVATION_ARM_LINKAGE_COLUMNS: tuple[str, ...] = (
    "arm_id",
    "condition_id",
    "supported_condition_ids",
    "arm_condition_linkage",
    "intervention_type",
    "intervention_types",
    "is_control_arm",
    "control_role",
    "condition_status",
    "profiled",
)

_NULLABLE_ARM_ID_COLUMNS: frozenset[str] = frozenset({"arm_id", "condition_id"})

_NON_GENE_CONSTRUCT_TOKENS: frozenset[str] = frozenset(
    {"unspecified", "empty_vector", "mock", "none", "control"}
)
_MATURATION_STIM_TOKENS: frozenset[str] = frozenset(
    {"dc_maturation", "lps", "poly(i:c)", "poly_i_c", "maturation"}
)
_CONTRAST_COLUMNS: tuple[str, ...] = (
    "pmid",
    "study_label",
    "arm_id",
    "sample_label",
    "profiled",
    "condition_status",
    "condition_combination",
    "control_arm_id",
    "is_control_arm",
    "control_role",
    "intervention_type",
    "intervention_types",
    "is_multi_factor",
    "target_gene",
    "knockout_genes",
    "knockdown_genes",
    "overexpression_genes",
    "variant_or_allele",
    "cytokines",
    "drugs",
    "infection",
    "stimulation",
    "transfection",
    "transduction",
    "antigen_exposure",
    "antigen_expression_mode",
    "vehicle",
    "baseline_engineering",
    "dose",
    "dose_unit",
    "exposure_duration_hours",
    "mhc_class",
    "mhc",
    "cell_lineage",
    "malignancy_status",
    "tumor_type",
    "activation_state",
)

APM_EXPRESSION_PROVENANCE_TIERS: tuple[str, ...] = (
    "study_matched_measured",
    "reference_cell_line_ccle_depmap",
    "reference_cell_line_encode",
    "reference_tissue_gtex_hpa",
    "reference_primary_immune_dice_monaco",
    "parent_line_proxy",
    "unknown",
)

_BACKEND_TO_PROVENANCE: dict[str, str] = {
    "study_matched_measured": "study_matched_measured",
    "study_matched": "study_matched_measured",
    "depmap_rna": "reference_cell_line_ccle_depmap",
    "ccle": "reference_cell_line_ccle_depmap",
    "depmap": "reference_cell_line_ccle_depmap",
    "encode_rnaseq": "reference_cell_line_encode",
    "encode": "reference_cell_line_encode",
    "packaged_rnaseq": "reference_cell_line_encode",
    "hpa": "reference_tissue_gtex_hpa",
    "gtex": "reference_tissue_gtex_hpa",
    "gtex_hpa": "reference_tissue_gtex_hpa",
    "dice": "reference_primary_immune_dice_monaco",
    "monaco": "reference_primary_immune_dice_monaco",
    "dice_monaco": "reference_primary_immune_dice_monaco",
    "pirlygenes": "reference_tissue_gtex_hpa",
}


def _raw_assertion(value) -> str:
    """Return the stripped source assertion while preserving explicit ``'none'`` (#1584).

    ``""`` represents missing / not established, ``"none"`` represents an
    explicitly curated assertion of absence, ``"unspecified"`` represents an
    unnamed active intervention, and any other string is the curated value.
    """
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return ""
    return str(value).strip()


def _active_assertion(value) -> str:
    """Return the stripped assertion iff :func:`hitlist.conditions.asserts_condition`
    is true; missing values and explicit ``'none'`` both return ``""`` (#1584)."""
    return _raw_assertion(value) if asserts_condition(value) else ""


def _non_empty(value) -> str:
    """Return the active (non-empty, non-'none') assertion string."""
    return _active_assertion(value)


def _gene_targets_for_assertion(raw_genes: str) -> str:
    """Normalize gene symbols for an active gene-targeted assertion, ignoring sentinels."""
    if not raw_genes or raw_genes.casefold() in _NON_GENE_CONSTRUCT_TOKENS:
        return ""
    tokens = [
        tok
        for tok in map_apm_genes_to_canonical(raw_genes)
        if tok and tok.casefold() not in _NON_GENE_CONSTRUCT_TOKENS
    ]
    return ";".join(tokens)


def _profiled_status(arm: dict) -> str:
    """Return tri-state profiling status matching ``export.py`` ('true' / 'false' / '').

    Missing profiling status (``""``) remains distinguishable from explicit
    ``"false"`` (``profiled: false`` or ``n_samples == 0``) and ``"true"`` (#1294).
    """
    profiled_field = arm.get("profiled")
    if profiled_field is None:
        return "false" if arm.get("n_samples") == 0 else ""
    return "true" if bool(profiled_field) else "false"


def _construct_target_gene(raw_construct: str) -> str:
    """Map a transfection/transduction construct prefix to canonical gene symbols."""
    if not raw_construct:
        return ""
    first_tok = raw_construct.split()[0].strip()
    if not first_tok or first_tok.casefold() in _NON_GENE_CONSTRUCT_TOKENS:
        return ""
    return ";".join(map_apm_genes_to_canonical(first_tok))


def _classify_arm_interventions(arm: dict) -> tuple[str, str, tuple[str, ...], bool]:
    """Return ``(primary_type, target_gene, all_types, is_multi_factor)`` for one arm (#1294).

    Reserves ``"unperturbed_control"`` for affirmative baseline control evidence
    (an explicit ``condition_control`` role with no active perturbation/exposure
    or ``mixed`` status). Role-free arms without active interventions return
    ``"unresolved"`` rather than silently defaulting to ``"unperturbed_control"``.
    A background ``condition_genetic_variants`` annotation alone is never treated
    as a perturbation.
    """
    cond_status = _active_assertion(arm.get("condition_status")).casefold()
    combo = _active_assertion(arm.get("condition_combination")).casefold()
    if cond_status == "mixed":
        return "mixed", "", ("mixed",), combo in {"simultaneous", "sequential"}
    if cond_status == "unreported":
        return "unresolved", "", ("unresolved",), False

    ko = _active_assertion(arm.get("condition_knockout_genes"))
    kd = _active_assertion(arm.get("condition_knockdown_genes"))
    oe = _active_assertion(arm.get("condition_overexpression_genes"))
    trans = _active_assertion(arm.get("condition_transduction"))
    transf = _active_assertion(arm.get("condition_transfection"))
    base_eng = _active_assertion(arm.get("condition_baseline_engineering"))
    cyt = _active_assertion(arm.get("condition_cytokines"))
    drugs = _active_assertion(arm.get("condition_drugs"))
    inf = _active_assertion(arm.get("condition_infection"))
    stim = _active_assertion(arm.get("condition_stimulation"))
    ag_exp = _active_assertion(arm.get("condition_antigen_exposure"))
    ctrl = _active_assertion(arm.get("condition_control"))
    cond_text = _active_assertion(arm.get("condition")).casefold()

    stim_tokens = [tok.strip() for tok in stim.split(";") if tok.strip()] if stim else []
    is_rescue = bool(trans and base_eng and ("ko" in base_eng.casefold() or "rescue" in cond_text))
    is_maturation = any(
        tok in cond_text for tok in ("lps", "maturation", "mature dc", "poly(i:c)")
    ) or any(tok.casefold() in _MATURATION_STIM_TOKENS for tok in stim_tokens)
    has_non_maturation_stim = any(
        tok.casefold() not in _MATURATION_STIM_TOKENS for tok in stim_tokens
    )

    detected: list[tuple[str, str]] = []
    if ko:
        detected.append(("knockout", _gene_targets_for_assertion(ko)))
    if kd:
        detected.append(("knockdown", _gene_targets_for_assertion(kd)))
    if is_rescue:
        detected.append(("rescue", _construct_target_gene(trans)))
    if oe:
        detected.append(("overexpression", _gene_targets_for_assertion(oe)))
    if drugs:
        detected.append(("small_molecule_drug", ""))
    if inf:
        detected.append(("infection", ""))
    if is_maturation:
        detected.append(("maturation", ""))
    if cyt:
        detected.append(("cytokine", _gene_targets_for_assertion(cyt)))
    if has_non_maturation_stim:
        detected.append(("stimulation", ""))
    if trans and not is_rescue and "overexpression" not in {k for k, _ in detected}:
        detected.append(("overexpression", _construct_target_gene(trans)))
    if transf:
        detected.append(("transfection", _construct_target_gene(transf)))
    if ag_exp:
        detected.append(("antigen_exposure", ""))

    if detected:
        primary_type, target_gene = detected[0]
        all_types = tuple(sorted({k for k, _ in detected}))
        is_multi = len(all_types) > 1 or combo in {"simultaneous", "sequential"}
        return primary_type, target_gene, all_types, is_multi

    if ctrl:
        return "unperturbed_control", "", ("unperturbed_control",), False
    return "unresolved", "", ("unresolved",), False


def _classify_arm_intervention(arm: dict) -> tuple[str, str]:
    """Return ``(intervention_type, target_gene)`` for a curated ``ms_samples`` arm."""
    primary_type, target_gene, _, _ = _classify_arm_interventions(arm)
    return primary_type, target_gene


def _resolved_overrides_path(overrides_path: Path | None) -> Path:
    if overrides_path is not None:
        return Path(overrides_path)
    return Path(curation._data_path("pmid_overrides.yaml"))


@lru_cache(maxsize=8)
def _extract_all_contrasts_cached(
    path_str: str,
    mtime_ns: int,
    size: int,
    include_unprofiled: bool,
) -> pd.DataFrame:
    entries = load_curation_yaml(path_str) or []
    rows: list[dict] = []

    for study in entries:
        pmid = int(study["pmid"])
        arms = study.get("ms_samples") or []
        if not arms:
            continue

        # Keep full arm inventory for comparator resolution before filtering
        # explicitly unprofiled arms out of measured comparisons (#1294).
        arm_profiled: dict[str, str] = {}
        control_for_arm: dict[str, list[str]] = {}
        for arm in arms:
            arm_id = _non_empty(arm.get("condition_id"))
            prof = _profiled_status(arm)
            if arm_id:
                arm_profiled[arm_id] = prof
            ctrl_targets = _non_empty(arm.get("condition_control_for"))
            if arm_id and ctrl_targets:
                for target_id in ctrl_targets.split(";"):
                    target_id = target_id.strip()
                    if target_id:
                        control_for_arm.setdefault(target_id, []).append(arm_id)

        for arm in arms:
            prof = _profiled_status(arm)
            if not include_unprofiled and prof == "false":
                continue
            arm_id = _non_empty(arm.get("condition_id"))
            intervention_type, target_gene, all_types, is_multi = _classify_arm_interventions(arm)
            raw_controls = control_for_arm.get(arm_id, ())
            if include_unprofiled:
                resolved_controls = sorted(set(raw_controls))
            else:
                resolved_controls = sorted(
                    {cid for cid in raw_controls if arm_profiled.get(cid) != "false"}
                )
            lineage = classify_cell_lineage(
                cell_name=_active_assertion(arm.get("sample_label"))
                or _active_assertion(arm.get("source")),
                condition=_active_assertion(arm.get("condition")),
                condition_cytokines=_active_assertion(arm.get("condition_cytokines")),
                condition_stimulation=_active_assertion(arm.get("condition_stimulation")),
                condition_material=_active_assertion(arm.get("condition_material")),
                src_cell_line=study.get("override") == "cell_line",
            )
            dose_val = arm.get("condition_dose")
            dur_val = arm.get("condition_duration_hours")
            control_role = _active_assertion(arm.get("condition_control"))
            rows.append(
                {
                    "pmid": pmid,
                    "study_label": _raw_assertion(study.get("study_label")),
                    "arm_id": arm_id,
                    "sample_label": _raw_assertion(arm.get("sample_label")),
                    "profiled": prof,
                    "condition_status": _raw_assertion(arm.get("condition_status")),
                    "condition_combination": _raw_assertion(arm.get("condition_combination")),
                    "control_arm_id": ";".join(resolved_controls),
                    "is_control_arm": bool(control_role),
                    "control_role": control_role,
                    "intervention_type": intervention_type,
                    "intervention_types": ";".join(all_types),
                    "is_multi_factor": is_multi,
                    "target_gene": target_gene,
                    "knockout_genes": _raw_assertion(arm.get("condition_knockout_genes")),
                    "knockdown_genes": _raw_assertion(arm.get("condition_knockdown_genes")),
                    "overexpression_genes": _raw_assertion(
                        arm.get("condition_overexpression_genes")
                    ),
                    "variant_or_allele": _raw_assertion(arm.get("condition_genetic_variants")),
                    "cytokines": _raw_assertion(arm.get("condition_cytokines")),
                    "drugs": _raw_assertion(arm.get("condition_drugs")),
                    "infection": _raw_assertion(arm.get("condition_infection")),
                    "stimulation": _raw_assertion(arm.get("condition_stimulation")),
                    "transfection": _raw_assertion(arm.get("condition_transfection")),
                    "transduction": _raw_assertion(arm.get("condition_transduction")),
                    "antigen_exposure": _raw_assertion(arm.get("condition_antigen_exposure")),
                    "antigen_expression_mode": _raw_assertion(arm.get("antigen_expression_mode")),
                    "vehicle": _raw_assertion(arm.get("condition_vehicle")),
                    "baseline_engineering": _raw_assertion(
                        arm.get("condition_baseline_engineering")
                    ),
                    "dose": float(dose_val) if dose_val is not None else float("nan"),
                    "dose_unit": _raw_assertion(arm.get("condition_dose_unit")),
                    "exposure_duration_hours": (
                        float(dur_val) if dur_val is not None else float("nan")
                    ),
                    "mhc_class": _raw_assertion(arm.get("mhc_class")),
                    "mhc": _raw_assertion(arm.get("mhc")),
                    "cell_lineage": lineage.cell_lineage,
                    "malignancy_status": lineage.malignancy_status,
                    "tumor_type": lineage.tumor_type,
                    "activation_state": lineage.activation_state,
                }
            )

    if not rows:
        return pd.DataFrame(columns=list(_CONTRAST_COLUMNS))
    return pd.DataFrame(rows)


def extract_structured_perturbation_contrasts(
    pmids: list[int] | set[int] | None = None,
    *,
    overrides_path: Path | None = None,
    include_unprofiled: bool = False,
) -> pd.DataFrame:
    """Extract normalized paired perturbation contrasts from curated ``pmid_overrides.yaml``.

    Every row represents one curated experimental arm linked to its matched
    ``control_arm_id`` (inverted from ``condition_control_for`` over the full
    study arm inventory), with canonical ``intervention_type`` and
    ``intervention_types``, ``is_multi_factor``, tri-state ``profiled`` status,
    explicit ``is_control_arm`` / ``control_role`` comparator metadata,
    ortholog-normalized ``target_gene``, structured exposure fields
    (``stimulation``, ``transfection``, ``transduction``, ``antigen_exposure``,
    ``infection``, ``cytokines``, ``drugs``, ``variant_or_allele``, ``vehicle``,
    ``dose``, ``dose_unit``, ``exposure_duration_hours``), and orthogonal
    lineage annotations (#945, #1294).

    By default (``include_unprofiled=False``), arms explicitly marked unprofiled
    (``profiled: false`` or ``n_samples == 0``) are excluded from the returned
    measured-comparison table while still participating in full arm-inventory
    validation; pass ``include_unprofiled=True`` to retain them with
    ``profiled="false"``.
    """
    resolved = _resolved_overrides_path(overrides_path)
    st = os.stat(resolved)
    df = _extract_all_contrasts_cached(
        str(resolved), st.st_mtime_ns, st.st_size, bool(include_unprofiled)
    )
    if pmids is None or df.empty:
        return df.copy()
    target_pmids = {int(p) for p in pmids}
    filtered = df[df["pmid"].isin(target_pmids)].reset_index(drop=True)
    if filtered.empty:
        return pd.DataFrame(columns=list(_CONTRAST_COLUMNS))
    return filtered


_ArmMeta = tuple[str, str, bool, str, str, str]


def _build_contrast_lookup(
    contrasts: pd.DataFrame,
) -> dict[int, tuple[dict[str, _ArmMeta], dict[str, str], str | None, _ArmMeta | None]]:
    """Build per-PMID lookup tables from ``extract_structured_perturbation_contrasts``.

    Returns ``pmid -> (arm_meta_by_id, unique_label_to_arm_id, sole_arm_id, homogeneous_meta)``.
    """
    if contrasts.empty:
        return {}

    lookup: dict[int, tuple[dict[str, _ArmMeta], dict[str, str], str | None, _ArmMeta | None]] = {}
    for pmid_val, grp in contrasts.groupby("pmid", sort=False):
        if pd.isna(pmid_val):
            continue
        pmid_int = int(float(str(pmid_val)))
        arm_meta: dict[str, _ArmMeta] = {}
        active_ids: list[str] = []
        active_metas: list[_ArmMeta] = []
        all_ids: list[str] = []
        all_metas: list[_ArmMeta] = []
        label_to_active_ids: dict[str, list[str]] = {}
        label_to_all_ids: dict[str, list[str]] = {}

        for (
            arm_id_raw,
            sample_label_raw,
            itype_raw,
            itypes_raw,
            is_ctrl_raw,
            ctrl_role_raw,
            cstatus_raw,
            prof_raw,
        ) in zip(
            grp["arm_id"].astype("string").fillna("").tolist(),
            grp["sample_label"].astype("string").fillna("").tolist(),
            grp["intervention_type"].astype("string").fillna("").tolist(),
            grp["intervention_types"].astype("string").fillna("").tolist(),
            grp["is_control_arm"].fillna(False).astype(bool).tolist(),
            grp["control_role"].astype("string").fillna("").tolist(),
            grp["condition_status"].astype("string").fillna("").tolist(),
            grp["profiled"].astype("string").fillna("").tolist(),
            strict=False,
        ):
            aid = arm_id_raw.strip()
            lbl = sample_label_raw.strip()
            meta: _ArmMeta = (
                itype_raw.strip(),
                itypes_raw.strip(),
                bool(is_ctrl_raw),
                ctrl_role_raw.strip(),
                cstatus_raw.strip(),
                prof_raw.strip(),
            )
            if aid:
                arm_meta[aid] = meta
            all_ids.append(aid)
            all_metas.append(meta)
            if lbl and aid:
                label_to_all_ids.setdefault(lbl, []).append(aid)
            if meta[5] != "false":
                active_ids.append(aid)
                active_metas.append(meta)
                if lbl and aid:
                    label_to_active_ids.setdefault(lbl, []).append(aid)

        use_ids = active_ids if active_ids else all_ids
        use_metas = active_metas if active_metas else all_metas
        use_label_map = label_to_active_ids if active_ids else label_to_all_ids

        unique_label_to_arm: dict[str, str] = {
            lbl: ids[0] for lbl, ids in use_label_map.items() if len(set(ids)) == 1
        }
        non_empty_use_ids = [aid for aid in use_ids if aid]
        sole_arm_id: str | None = (
            non_empty_use_ids[0] if len(use_ids) == 1 and len(non_empty_use_ids) == 1 else None
        )
        homogeneous_meta: _ArmMeta | None = None
        if len(use_metas) >= 2 and len(set(use_metas)) == 1:
            homogeneous_meta = use_metas[0]
        elif len(use_metas) == 1 and sole_arm_id is None:
            # Single curated arm without a condition_id still shares a unanimous perturbation profile.
            homogeneous_meta = use_metas[0]

        lookup[pmid_int] = (arm_meta, unique_label_to_arm, sole_arm_id, homogeneous_meta)
    return lookup


def _empty_arm_linkage_frame(index: pd.Index) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "arm_id": pd.Series(pd.NA, index=index, dtype="string"),
            "condition_id": pd.Series(pd.NA, index=index, dtype="string"),
            "supported_condition_ids": pd.Series("", index=index, dtype="string"),
            "arm_condition_linkage": pd.Series("", index=index, dtype="string"),
            "intervention_type": pd.Series("", index=index, dtype="string"),
            "intervention_types": pd.Series("", index=index, dtype="string"),
            "is_control_arm": pd.Series(False, index=index, dtype=bool),
            "control_role": pd.Series("", index=index, dtype="string"),
            "condition_status": pd.Series("", index=index, dtype="string"),
            "profiled": pd.Series("", index=index, dtype="string"),
        },
        index=index,
    )


def _clean_obs_str_series(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series("", index=df.index, dtype="string")
    return df[col].astype("string").fillna("").str.strip()


@lru_cache(maxsize=8)
def _extract_elution_group_members_cached(
    path_str: str,
    mtime_ns: int,
    size: int,
) -> dict[int, dict[str, tuple[str, ...]]]:
    """Extract ``pmid -> {'group:<name>': (condition_id, ...)}`` from curated YAML (#1198)."""
    entries = load_curation_yaml(path_str) or []
    out: dict[int, dict[str, tuple[str, ...]]] = {}
    for study in entries:
        elution_map = study.get("elution_condition_ids")
        if not isinstance(elution_map, dict):
            continue
        pmid = int(study["pmid"])
        for spec in elution_map.values():
            if isinstance(spec, dict) and isinstance(spec.get("detected_groups"), dict):
                for grp_name, members in spec["detected_groups"].items():
                    if isinstance(grp_name, str) and isinstance(members, list):
                        out.setdefault(pmid, {})[f"group:{grp_name.strip()}"] = tuple(
                            str(m).strip() for m in members if str(m).strip()
                        )
    return out


def _resolved_elution_group_members(
    overrides_path: Path | None,
) -> dict[int, dict[str, tuple[str, ...]]]:
    try:
        resolved = _resolved_overrides_path(overrides_path)
        st = os.stat(resolved)
    except OSError:
        return {}
    return _extract_elution_group_members_cached(str(resolved), st.st_mtime_ns, st.st_size)


def resolve_observation_arm_linkage(
    obs: pd.DataFrame,
    *,
    samples: pd.DataFrame | None = None,
    contrasts: pd.DataFrame | None = None,
    overrides_path: Path | None = None,
) -> pd.DataFrame:
    """Resolve deterministic observation-level arm linkage and perturbation metadata (#1570).

    Links observations to curated arms in
    :func:`extract_structured_perturbation_contrasts` (with ``include_unprofiled=True``)
    in strict priority order while preserving exact 1:1 row count and index:

    1. Direct ``(pmid, condition_id)`` match (from ``obs`` or via ``sample_id -> samples``)
       -> ``"direct_sample_condition"`` (or ``"single_arm_study"`` when attributed via
       ``single_sample_pmid``), populating nullable scalar ``arm_id`` and ``condition_id``.
    2. Multi-arm ``supported_condition_ids`` membership (2+ curated arms for the PMID)
       -> ``"shared_multi_arm"`` with nullable scalar ``arm_id`` / ``condition_id`` = ``<NA>``,
       preserving all supported arm IDs in ``supported_condition_ids`` without duplicating rows
       or treating shared observations as a single simultaneous exposure (#1575).
    3. Direct ``(pmid, attributed_sample_label == sample_label)`` match -> ``"direct_label_match"``.
    4. Single-arm curated study fallback -> ``"single_arm_study"``.
    5. Homogeneous multi-arm study fallback -> ``"homogeneous_multi_arm"`` (scalar ``arm_id``
       remains ``<NA>``, unanimous arm perturbation metadata propagated).
    6. Statement-excluded (``sample_attribution == "elution_conditions_excluded"``)
       -> ``"statement_excluded"`` (never falls back to arm/study defaults).
    7. Heterogeneous unlinked multi-arm study -> ``"multi_arm_ambiguous"``.
    8. Null or unregistered PMID -> ``"unregistered_pmid"``.

    Comparator role (``is_control_arm`` / ``control_role``) is read strictly from the
    contrast table's explicit ``condition_control`` field, never from ``samples.parquet``'s
    derived ``condition_category == "unperturbed"`` flag. Unlinked or ambiguous rows never
    default to ``"unperturbed_control"``.
    """
    if obs.empty:
        return _empty_arm_linkage_frame(obs.index)

    contrasts_df = (
        contrasts
        if contrasts is not None
        else extract_structured_perturbation_contrasts(
            overrides_path=overrides_path,
            include_unprofiled=True,
        )
    )
    lookup = _build_contrast_lookup(contrasts_df)
    group_members_by_pmid = _resolved_elution_group_members(overrides_path)

    n_rows = len(obs)
    if "pmid" in obs.columns:
        pmid_num = pd.to_numeric(obs["pmid"], errors="coerce").astype("Int64")
        pmid_vals = pmid_num.fillna(-1).to_numpy(dtype=np.int64)
    else:
        pmid_vals = np.full(n_rows, -1, dtype=np.int64)

    cond_s = _clean_obs_str_series(obs, "condition_id")
    if "arm_id" in obs.columns:
        arm_s = _clean_obs_str_series(obs, "arm_id")
        cond_s = cond_s.where(cond_s.ne(""), arm_s)
    sup_s = _clean_obs_str_series(obs, "supported_condition_ids")
    attr_mode_s = _clean_obs_str_series(obs, "sample_attribution")
    attr_lbl_s = _clean_obs_str_series(obs, "attributed_sample_label")

    # Join sample_id -> samples.parquet first when obs does not already carry
    # condition_id / supported_condition_ids / sample_attribution (#1570).
    # Preserves original obs pmid and study references untouched.
    if (
        samples is not None
        and not samples.empty
        and "sample_id" in obs.columns
        and "sample_id" in samples.columns
    ):
        smp_cols = [
            c
            for c in ("condition_id", "supported_condition_ids", "sample_attribution")
            if c in samples.columns
        ]
        if smp_cols:
            smp_right = samples[["sample_id", *smp_cols]].drop_duplicates(
                subset=["sample_id"], keep="first"
            )
            smp_right = smp_right.copy()
            smp_right["sample_id"] = smp_right["sample_id"].astype("string").fillna("").str.strip()
            smp_right = smp_right[smp_right["sample_id"].ne("")]
            if not smp_right.empty:
                obs_sid = _clean_obs_str_series(obs, "sample_id")
                smp_idx = smp_right.set_index("sample_id")
                if "condition_id" in smp_idx.columns:
                    mapped_cid = (
                        obs_sid.map(smp_idx["condition_id"].astype("string").fillna("").str.strip())
                        .astype("string")
                        .fillna("")
                    )
                    cond_s = cond_s.where(cond_s.ne(""), mapped_cid)
                if "supported_condition_ids" in smp_idx.columns:
                    mapped_sup = (
                        obs_sid.map(
                            smp_idx["supported_condition_ids"]
                            .astype("string")
                            .fillna("")
                            .str.strip()
                        )
                        .astype("string")
                        .fillna("")
                    )
                    sup_s = sup_s.where(sup_s.ne(""), mapped_sup)
                if "sample_attribution" in smp_idx.columns:
                    mapped_mode = (
                        obs_sid.map(
                            smp_idx["sample_attribution"].astype("string").fillna("").str.strip()
                        )
                        .astype("string")
                        .fillna("")
                    )
                    attr_mode_s = attr_mode_s.where(attr_mode_s.ne(""), mapped_mode)

    # Deduplicate over the 5 resolution inputs so 6.8M-row tables resolve in <0.3s.
    key_df = pd.DataFrame(
        {
            "_pmid": pmid_vals,
            "_cid": cond_s.to_numpy(dtype=object),
            "_sup": sup_s.to_numpy(dtype=object),
            "_mode": attr_mode_s.to_numpy(dtype=object),
            "_lbl": attr_lbl_s.to_numpy(dtype=object),
        }
    )
    grp_codes = (
        key_df.groupby(["_pmid", "_cid", "_sup", "_mode", "_lbl"], sort=False, dropna=False)
        .ngroup()
        .to_numpy(dtype=np.int32)
    )
    _, first_pos = np.unique(grp_codes, return_index=True)
    uniq_keys = key_df.iloc[first_pos]
    n_uniq = len(uniq_keys)

    u_arm_id = np.full(n_uniq, None, dtype=object)
    u_cond_id = np.full(n_uniq, None, dtype=object)
    u_sup = np.full(n_uniq, "", dtype=object)
    u_linkage = np.full(n_uniq, "unregistered_pmid", dtype=object)
    u_itype = np.full(n_uniq, "", dtype=object)
    u_itypes = np.full(n_uniq, "", dtype=object)
    u_is_ctrl = np.zeros(n_uniq, dtype=bool)
    u_ctrl_role = np.full(n_uniq, "", dtype=object)
    u_cstatus = np.full(n_uniq, "", dtype=object)
    u_prof = np.full(n_uniq, "", dtype=object)

    for idx, (pmid_int, cid, sup, mode, lbl) in enumerate(
        uniq_keys.itertuples(index=False, name=None)
    ):
        if pmid_int < 0 or pmid_int not in lookup:
            continue
        arm_meta, unique_label_to_arm, sole_arm_id, homogeneous_meta = lookup[pmid_int]

        if mode == "elution_conditions_excluded":
            u_linkage[idx] = "statement_excluded"
            continue

        # 1. Direct (pmid, condition_id) match.
        if cid and cid in arm_meta:
            itype, itypes, is_ctrl, ctrl_role, cstatus, prof = arm_meta[cid]
            u_arm_id[idx] = cid
            u_cond_id[idx] = cid
            u_sup[idx] = cid
            u_linkage[idx] = (
                "single_arm_study" if mode == "single_sample_pmid" else "direct_sample_condition"
            )
            u_itype[idx] = itype
            u_itypes[idx] = itypes
            u_is_ctrl[idx] = is_ctrl
            u_ctrl_role[idx] = ctrl_role
            u_cstatus[idx] = cstatus
            u_prof[idx] = prof
            continue

        # 2. Multi-arm (or group-level / single-arm) supported_condition_ids membership.
        if sup:
            pmid_groups = group_members_by_pmid.get(pmid_int, {})
            raw_toks = [tok.strip() for tok in sup.split(";") if tok.strip()]
            valid_tokens: list[str] = []
            member_arm_ids: list[str] = []
            has_group_token = False
            for tok in sorted(set(raw_toks)):
                if tok in arm_meta:
                    valid_tokens.append(tok)
                    member_arm_ids.append(tok)
                elif tok in pmid_groups:
                    grp_arms = [aid for aid in pmid_groups[tok] if aid in arm_meta]
                    if grp_arms:
                        has_group_token = True
                        valid_tokens.append(tok)
                        member_arm_ids.extend(grp_arms)
            if len(valid_tokens) >= 2 or (has_group_token and len(valid_tokens) == 1):
                member_metas = [arm_meta[aid] for aid in dict.fromkeys(member_arm_ids)]
                u_sup[idx] = ";".join(valid_tokens)
                itypes_set = {m[0] for m in member_metas if m[0]}
                u_itype[idx] = next(iter(itypes_set)) if len(itypes_set) == 1 else ""
                u_linkage[idx] = (
                    "homogeneous_multi_arm"
                    if (has_group_token and len(valid_tokens) == 1 and len(itypes_set) == 1)
                    else "shared_multi_arm"
                )
                all_type_tokens: set[str] = set()
                for m in member_metas:
                    for tok in m[1].split(";"):
                        tok_clean = tok.strip()
                        if tok_clean:
                            all_type_tokens.add(tok_clean)
                u_itypes[idx] = ";".join(sorted(all_type_tokens))
                u_is_ctrl[idx] = all(m[2] for m in member_metas)
                roles = {m[3] for m in member_metas}
                u_ctrl_role[idx] = next(iter(roles)) if len(roles) == 1 else ""
                statuses = {m[4] for m in member_metas}
                u_cstatus[idx] = next(iter(statuses)) if len(statuses) == 1 else ""
                profs = {m[5] for m in member_metas}
                u_prof[idx] = next(iter(profs)) if len(profs) == 1 else ""
                continue
            if len(valid_tokens) == 1 and not has_group_token and ";" not in sup:
                aid = valid_tokens[0]
                itype, itypes, is_ctrl, ctrl_role, cstatus, prof = arm_meta[aid]
                u_arm_id[idx] = aid
                u_cond_id[idx] = aid
                u_sup[idx] = aid
                u_linkage[idx] = "direct_sample_condition"
                u_itype[idx] = itype
                u_itypes[idx] = itypes
                u_is_ctrl[idx] = is_ctrl
                u_ctrl_role[idx] = ctrl_role
                u_cstatus[idx] = cstatus
                u_prof[idx] = prof
                continue

        # 3. Direct (pmid, attributed_sample_label == sample_label) match.
        if lbl and lbl in unique_label_to_arm:
            aid = unique_label_to_arm[lbl]
            itype, itypes, is_ctrl, ctrl_role, cstatus, prof = arm_meta[aid]
            u_arm_id[idx] = aid
            u_cond_id[idx] = aid
            u_sup[idx] = aid
            u_linkage[idx] = "direct_label_match"
            u_itype[idx] = itype
            u_itypes[idx] = itypes
            u_is_ctrl[idx] = is_ctrl
            u_ctrl_role[idx] = ctrl_role
            u_cstatus[idx] = cstatus
            u_prof[idx] = prof
            continue

        # 4. Single-arm study fallback.
        if sole_arm_id is not None and sole_arm_id in arm_meta:
            itype, itypes, is_ctrl, ctrl_role, cstatus, prof = arm_meta[sole_arm_id]
            u_arm_id[idx] = sole_arm_id
            u_cond_id[idx] = sole_arm_id
            u_sup[idx] = sole_arm_id
            u_linkage[idx] = "single_arm_study"
            u_itype[idx] = itype
            u_itypes[idx] = itypes
            u_is_ctrl[idx] = is_ctrl
            u_ctrl_role[idx] = ctrl_role
            u_cstatus[idx] = cstatus
            u_prof[idx] = prof
            continue

        # 5. Homogeneous multi-arm study fallback (scalar arm_id stays <NA>).
        if homogeneous_meta is not None:
            itype, itypes, is_ctrl, ctrl_role, cstatus, prof = homogeneous_meta
            u_linkage[idx] = "homogeneous_multi_arm"
            u_itype[idx] = itype
            u_itypes[idx] = itypes
            u_is_ctrl[idx] = is_ctrl
            u_ctrl_role[idx] = ctrl_role
            u_cstatus[idx] = cstatus
            u_prof[idx] = prof
            continue

        # 6. Heterogeneous multi-arm study without sample/label linkage.
        u_linkage[idx] = "multi_arm_ambiguous"

    return pd.DataFrame(
        {
            "arm_id": pd.array(u_arm_id[grp_codes], dtype="string"),
            "condition_id": pd.array(u_cond_id[grp_codes], dtype="string"),
            "supported_condition_ids": pd.array(u_sup[grp_codes], dtype="string"),
            "arm_condition_linkage": pd.array(u_linkage[grp_codes], dtype="string"),
            "intervention_type": pd.array(u_itype[grp_codes], dtype="string"),
            "intervention_types": pd.array(u_itypes[grp_codes], dtype="string"),
            "is_control_arm": u_is_ctrl[grp_codes],
            "control_role": pd.array(u_ctrl_role[grp_codes], dtype="string"),
            "condition_status": pd.array(u_cstatus[grp_codes], dtype="string"),
            "profiled": pd.array(u_prof[grp_codes], dtype="string"),
        },
        index=obs.index,
    )


def attach_observation_arm_linkage_from_patterns(
    obs_out: pd.DataFrame,
    patterns_df: pd.DataFrame,
    pattern_codes: np.ndarray,
    *,
    contrasts: pd.DataFrame | None = None,
    overrides_path: Path | None = None,
) -> pd.DataFrame:
    """Scatter low-cardinality dictionary-encoded arm-linkage columns onto ``obs_out`` (#1570).

    Resolves arm linkage once on the compact ``patterns_df`` (~10K-30K rows) and
    scatters via ``pd.Categorical.from_codes`` so 6.8M-row builds stay fast and
    preserve Arrow nulls on unresolved scalar ``arm_id`` / ``condition_id``.
    """
    if obs_out.empty or patterns_df.empty or len(pattern_codes) != len(obs_out):
        empty = _empty_arm_linkage_frame(obs_out.index)
        for col in OBSERVATION_ARM_LINKAGE_COLUMNS:
            if col == "is_control_arm":
                obs_out[col] = empty[col].to_numpy(dtype=bool)
            else:
                obs_out[col] = pd.Categorical.from_codes(
                    np.full(len(obs_out), -1, dtype=np.int8)
                    if col in _NULLABLE_ARM_ID_COLUMNS
                    else np.zeros(len(obs_out), dtype=np.int8),
                    categories=(
                        pd.Index([], dtype="string")
                        if col in _NULLABLE_ARM_ID_COLUMNS
                        else pd.Index([""], dtype="string")
                    ),
                )
        return obs_out

    pat_linkage = resolve_observation_arm_linkage(
        patterns_df,
        contrasts=contrasts,
        overrides_path=overrides_path,
    )
    codes = np.asarray(pattern_codes, dtype=np.int32)
    for col in OBSERVATION_ARM_LINKAGE_COLUMNS:
        if col == "is_control_arm":
            obs_out[col] = pat_linkage[col].to_numpy(dtype=bool)[codes]
        elif col in _NULLABLE_ARM_ID_COLUMNS:
            u_codes, cats = pd.factorize(pat_linkage[col], sort=False, use_na_sentinel=True)
            cats_idx = pd.Index(cats, dtype="string")
            obs_out[col] = pd.Categorical.from_codes(u_codes[codes], categories=cats_idx)
        else:
            s = pat_linkage[col].astype("string").fillna("")
            u_codes, cats = pd.factorize(s, sort=False)
            cats_idx = pd.Index(cats, dtype="string")
            obs_out[col] = pd.Categorical.from_codes(u_codes[codes], categories=cats_idx)
    return obs_out


def tag_expression_provenance(df: pd.DataFrame) -> pd.DataFrame:
    """Attach canonical ``expression_provenance_tier`` to an expression or export frame (#945)."""
    out = df.copy()
    if out.empty:
        out["expression_provenance_tier"] = pd.Series(dtype="string")
        return out

    backends = (
        out["expression_backend"].astype("string").fillna("")
        if "expression_backend" in out.columns
        else pd.Series("", index=out.index, dtype="string")
    )
    tiers = (
        out["expression_match_tier"]
        if "expression_match_tier" in out.columns
        else pd.Series(pd.NA, index=out.index)
    )
    sources = (
        out["source_id"].astype("string").fillna("")
        if "source_id" in out.columns
        else pd.Series("", index=out.index, dtype="string")
    )

    resolved: list[str] = []
    for backend, tier, src in zip(backends.tolist(), tiers.tolist(), sources.tolist()):
        b_key = str(backend).strip().casefold()
        s_key = str(src).strip().casefold()
        tier_num = None
        if not pd.isna(tier):
            try:
                tier_num = int(tier)
            except (TypeError, ValueError):
                tier_num = None
        if tier_num == 2:
            resolved.append("parent_line_proxy")
        elif b_key in _BACKEND_TO_PROVENANCE:
            resolved.append(_BACKEND_TO_PROVENANCE[b_key])
        elif "depmap" in s_key or "ccle" in s_key:
            resolved.append("reference_cell_line_ccle_depmap")
        elif "encode" in s_key:
            resolved.append("reference_cell_line_encode")
        elif "gtex" in s_key or "hpa" in s_key:
            resolved.append("reference_tissue_gtex_hpa")
        elif "dice" in s_key or "monaco" in s_key:
            resolved.append("reference_primary_immune_dice_monaco")
        elif "study" in s_key or "measured" in s_key:
            resolved.append("study_matched_measured")
        else:
            resolved.append("unknown")

    out["expression_provenance_tier"] = pd.Series(resolved, index=out.index, dtype="string")
    return out


#: Unified cross-table perturbation/exposure query schema (#1220).
EXPOSURE_RECORD_COLUMNS: tuple[str, ...] = (
    "table_kind",
    "dataset_or_pmid",
    "arm_or_sample_id",
    "control_arm_id",
    "source_label",
    "exposure_status",
    "exposure_kind",
    "exposure_agent",
    "perturbation_target",
    "dose_value",
    "dose_unit",
    "evidence_scope",
)

_ACTIVE_PERTURBATION_MODES: frozenset[str] = frozenset(
    {
        "knockout",
        "knockdown",
        "overexpression",
        "transfection",
        "rescue",
        "inhibitor",
        "viral_inhibitor",
        "allotype_variant",
        "gain_of_function",
        "loss_of_function",
        "cytokine",
        "absent_vs_present",
        "drug",
        "other",
    }
)


def _split_exposure_tokens(value: object) -> list[str]:
    text = _active_assertion(value)
    if not text:
        return []
    return [tok.strip() for tok in text.split(";") if tok.strip()]


def _first_present_str(row: Mapping[Any, Any], candidates: tuple[str, ...]) -> str:
    for col in candidates:
        if col in row:
            val = _raw_assertion(row.get(col))
            if val:
                return val
    return ""


def extract_exposure_records(
    frame: pd.DataFrame,
    *,
    table_kind: str,
) -> pd.DataFrame:
    """Project perturbation/exposure evidence into a unified queryable table (#1220).

    Works identically across raw and exported ``quantitative_ms``,
    ``processing_assays``, and ``ms_samples`` (or ``samples``) frames:
    - Keeps ``exposed``, ``explicitly_untreated`` (``perturbation_mode == 'none'``
      or explicit untreated/control arm), and ``unreported`` (blank mode with no
      exposure assertion) strictly distinct.
    - Supports multiple exposures per arm (e.g. ``doxycycline;dTAG-13`` or
      simultaneous drug + cytokine + stimulation) with explicit ``evidence_scope``.
    - Strictly ignores assay readout columns (``cytokine_or_readout``,
      ``response_measured``, ``endpoint`` / ``measurement_kind``) so cytokine
      readouts (e.g. ``nk_degranulation_ifng``) are never conflated with
      cytokine exposures.
    """
    kind_norm = str(table_kind or "").strip().lower()
    if kind_norm in {"samples", "ms_sample", "ms_samples"}:
        kind_norm = "ms_samples"
    elif kind_norm not in {"quantitative_ms", "processing_assays"}:
        raise ValueError(
            f"Unknown table_kind {table_kind!r}; expected 'quantitative_ms', "
            "'processing_assays', or 'ms_samples'"
        )

    if frame.empty:
        return pd.DataFrame(
            {
                col: pd.Series(dtype="float64" if col == "dose_value" else "string")
                for col in EXPOSURE_RECORD_COLUMNS
            }
        )

    rows: list[dict[str, Any]] = []
    if kind_norm in {"quantitative_ms", "processing_assays"}:
        key_cols = [
            c
            for c in (
                "dataset_id",
                "pmid",
                "arm_id",
                "condition_id",
                "sample_id",
                "assay_record_id",
                "control_arm_id",
                "control_condition_id",
                "sample_label",
                "source_locator",
                "perturbation_mode",
                "perturbation_target",
                "inhibitor_compound",
                "inhibitor_concentration_um",
                "contrast_group_id",
            )
            if c in frame.columns
        ]
        dedup = frame[key_cols].drop_duplicates() if key_cols else frame.iloc[:0]
        for rec in dedup.to_dict("records"):
            ds = _first_present_str(rec, ("dataset_id", "pmid"))
            arm = _first_present_str(
                rec, ("arm_id", "condition_id", "sample_id", "assay_record_id")
            )
            ctrl = _first_present_str(rec, ("control_arm_id", "control_condition_id"))
            src_lbl = _first_present_str(rec, ("sample_label", "source_locator", "condition_id"))
            raw_mode = _raw_assertion(rec.get("perturbation_mode")).lower()
            target_raw = _active_assertion(rec.get("perturbation_target"))
            compounds = _split_exposure_tokens(rec.get("inhibitor_compound"))
            conc_raw = rec.get("inhibitor_concentration_um")
            conc_val = (
                float(conc_raw) if conc_raw is not None and not pd.isna(conc_raw) else float("nan")
            )
            conc_unit = "uM" if not np.isnan(conc_val) else ""
            scope = f"{kind_norm}:arm"

            if compounds:
                exp_kind = raw_mode if raw_mode in _ACTIVE_PERTURBATION_MODES else "inhibitor"
                for comp in compounds:
                    rows.append(
                        {
                            "table_kind": kind_norm,
                            "dataset_or_pmid": ds,
                            "arm_or_sample_id": arm,
                            "control_arm_id": ctrl,
                            "source_label": src_lbl,
                            "exposure_status": "exposed",
                            "exposure_kind": exp_kind,
                            "exposure_agent": comp,
                            "perturbation_target": target_raw,
                            "dose_value": conc_val,
                            "dose_unit": conc_unit,
                            "evidence_scope": scope,
                        }
                    )
            elif raw_mode in _ACTIVE_PERTURBATION_MODES or target_raw:
                exp_kind = raw_mode if raw_mode in _ACTIVE_PERTURBATION_MODES else "other"
                rows.append(
                    {
                        "table_kind": kind_norm,
                        "dataset_or_pmid": ds,
                        "arm_or_sample_id": arm,
                        "control_arm_id": ctrl,
                        "source_label": src_lbl,
                        "exposure_status": "exposed",
                        "exposure_kind": exp_kind,
                        "exposure_agent": target_raw if exp_kind == "cytokine" else "",
                        "perturbation_target": target_raw,
                        "dose_value": conc_val,
                        "dose_unit": conc_unit,
                        "evidence_scope": scope,
                    }
                )
            elif raw_mode == "none":
                rows.append(
                    {
                        "table_kind": kind_norm,
                        "dataset_or_pmid": ds,
                        "arm_or_sample_id": arm,
                        "control_arm_id": ctrl,
                        "source_label": src_lbl,
                        "exposure_status": "explicitly_untreated",
                        "exposure_kind": "none",
                        "exposure_agent": "",
                        "perturbation_target": "",
                        "dose_value": float("nan"),
                        "dose_unit": "",
                        "evidence_scope": scope,
                    }
                )
            else:
                rows.append(
                    {
                        "table_kind": kind_norm,
                        "dataset_or_pmid": ds,
                        "arm_or_sample_id": arm,
                        "control_arm_id": ctrl,
                        "source_label": src_lbl,
                        "exposure_status": "unreported",
                        "exposure_kind": "",
                        "exposure_agent": "",
                        "perturbation_target": "",
                        "dose_value": float("nan"),
                        "dose_unit": "",
                        "evidence_scope": scope,
                    }
                )
    else:
        # ms_samples / samples table: support multiple orthogonal exposure axes per arm
        axis_specs: tuple[tuple[str, tuple[str, ...], str], ...] = (
            ("drug", ("condition_drugs", "drugs"), "agent"),
            ("cytokine", ("condition_cytokines", "cytokines"), "agent"),
            ("stimulation", ("condition_stimulation", "stimulation"), "agent"),
            ("infection", ("condition_infection", "infection"), "agent"),
            ("knockout", ("condition_knockout_genes", "knockout_genes"), "target"),
            ("knockdown", ("condition_knockdown_genes", "knockdown_genes"), "target"),
            (
                "overexpression",
                ("condition_overexpression_genes", "overexpression_genes"),
                "target",
            ),
            ("antigen_exposure", ("condition_antigen_exposure", "antigen_exposure"), "agent"),
        )
        for rec in frame.to_dict("records"):
            ds = _first_present_str(rec, ("pmid", "study_id"))
            arm = _first_present_str(rec, ("arm_id", "condition_id", "sample_id"))
            ctrl = _first_present_str(rec, ("control_arm_id", "condition_control_for"))
            src_lbl = _first_present_str(rec, ("sample_label", "condition"))
            dose_raw = rec.get("condition_dose", rec.get("dose"))
            dose_val = (
                float(dose_raw) if dose_raw is not None and not pd.isna(dose_raw) else float("nan")
            )
            dose_unit = _first_present_str(rec, ("condition_dose_unit", "dose_unit"))
            scope = "ms_samples:arm"

            emitted = 0
            for exp_kind, col_names, role in axis_specs:
                raw_val = next(
                    (rec.get(c) for c in col_names if c in rec and rec.get(c) is not None), ""
                )
                tokens = _split_exposure_tokens(raw_val)
                for tok in tokens:
                    rows.append(
                        {
                            "table_kind": "ms_samples",
                            "dataset_or_pmid": ds,
                            "arm_or_sample_id": arm,
                            "control_arm_id": ctrl,
                            "source_label": src_lbl,
                            "exposure_status": "exposed",
                            "exposure_kind": exp_kind,
                            "exposure_agent": tok if role == "agent" else "",
                            "perturbation_target": tok if role == "target" else "",
                            "dose_value": dose_val if len(tokens) == 1 else float("nan"),
                            "dose_unit": dose_unit if len(tokens) == 1 else "",
                            "evidence_scope": f"{scope}:{exp_kind}",
                        }
                    )
                    emitted += 1
            if emitted == 0:
                ctrl_flag = _active_assertion(rec.get("condition_control", rec.get("control_role")))
                itype = _raw_assertion(rec.get("intervention_type")).lower()
                explicit_none = any(
                    _raw_assertion(rec.get(c)).lower() == "none"
                    for _, cols, _ in axis_specs
                    for c in cols
                    if c in rec
                )
                if ctrl_flag or itype == "unperturbed_control" or explicit_none:
                    status = "explicitly_untreated"
                    exp_kind = "none"
                else:
                    status = "unreported"
                    exp_kind = ""
                rows.append(
                    {
                        "table_kind": "ms_samples",
                        "dataset_or_pmid": ds,
                        "arm_or_sample_id": arm,
                        "control_arm_id": ctrl,
                        "source_label": src_lbl,
                        "exposure_status": status,
                        "exposure_kind": exp_kind,
                        "exposure_agent": "",
                        "perturbation_target": "",
                        "dose_value": float("nan"),
                        "dose_unit": "",
                        "evidence_scope": scope,
                    }
                )

    out = pd.DataFrame(rows, columns=list(EXPOSURE_RECORD_COLUMNS))
    for col in EXPOSURE_RECORD_COLUMNS:
        if col == "dose_value":
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
        else:
            out[col] = out[col].astype("string")
    return out


def query_exposure_evidence(
    *,
    quantitative_ms: pd.DataFrame | None = None,
    processing_assays: pd.DataFrame | None = None,
    ms_samples: pd.DataFrame | None = None,
    compound: str | None = None,
    target: str | None = None,
    exposure_kind: str | None = None,
    exposure_status: str | None = None,
) -> pd.DataFrame:
    """Query unified exposure/perturbation records across quantitative MS, processing, and MS samples (#1220)."""
    parts: list[pd.DataFrame] = []
    if quantitative_ms is not None:
        parts.append(extract_exposure_records(quantitative_ms, table_kind="quantitative_ms"))
    if processing_assays is not None:
        parts.append(extract_exposure_records(processing_assays, table_kind="processing_assays"))
    if ms_samples is not None:
        parts.append(extract_exposure_records(ms_samples, table_kind="ms_samples"))
    if not parts:
        return pd.DataFrame(
            {
                col: pd.Series(dtype="float64" if col == "dose_value" else "string")
                for col in EXPOSURE_RECORD_COLUMNS
            }
        )
    combined = pd.concat(parts, ignore_index=True)
    if compound is not None:
        needle = compound.strip().casefold()
        combined = combined[
            combined["exposure_agent"].str.casefold().str.contains(needle, regex=False, na=False)
        ]
    if target is not None:
        needle = target.strip().casefold()
        combined = combined[
            combined["perturbation_target"]
            .str.casefold()
            .str.contains(needle, regex=False, na=False)
        ]
    if exposure_kind is not None:
        combined = combined[
            combined["exposure_kind"].str.casefold().eq(exposure_kind.strip().casefold())
        ]
    if exposure_status is not None:
        combined = combined[
            combined["exposure_status"].str.casefold().eq(exposure_status.strip().casefold())
        ]
    return combined.reset_index(drop=True)
