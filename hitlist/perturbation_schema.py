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

from pathlib import Path

import pandas as pd

from .apm_orthologs import map_apm_genes_to_canonical
from .cell_lineage import classify_cell_lineage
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


def _non_empty(value) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value).strip()
    return "" if text.casefold() == "none" else text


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
    cond_status = _non_empty(arm.get("condition_status")).casefold()
    combo = _non_empty(arm.get("condition_combination")).casefold()
    if cond_status == "mixed":
        return "mixed", "", ("mixed",), combo in {"simultaneous", "sequential"}
    if cond_status == "unreported":
        return "unresolved", "", ("unresolved",), False

    ko = _non_empty(arm.get("condition_knockout_genes"))
    kd = _non_empty(arm.get("condition_knockdown_genes"))
    oe = _non_empty(arm.get("condition_overexpression_genes"))
    trans = _non_empty(arm.get("condition_transduction"))
    transf = _non_empty(arm.get("condition_transfection"))
    base_eng = _non_empty(arm.get("condition_baseline_engineering"))
    cyt = _non_empty(arm.get("condition_cytokines"))
    drugs = _non_empty(arm.get("condition_drugs"))
    inf = _non_empty(arm.get("condition_infection"))
    stim = _non_empty(arm.get("condition_stimulation"))
    ag_exp = _non_empty(arm.get("condition_antigen_exposure"))
    ctrl = _non_empty(arm.get("condition_control"))
    cond_text = _non_empty(arm.get("condition")).casefold()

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
        detected.append(("knockout", ";".join(map_apm_genes_to_canonical(ko))))
    if kd:
        detected.append(("knockdown", ";".join(map_apm_genes_to_canonical(kd))))
    if is_rescue:
        detected.append(("rescue", _construct_target_gene(trans)))
    if oe:
        detected.append(("overexpression", ";".join(map_apm_genes_to_canonical(oe))))
    if drugs:
        detected.append(("small_molecule_drug", ""))
    if inf:
        detected.append(("infection", ""))
    if is_maturation:
        detected.append(("maturation", ""))
    if cyt:
        detected.append(("cytokine", ";".join(map_apm_genes_to_canonical(cyt))))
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
    entries = load_curation_yaml(overrides_path or _OVERRIDES_PATH)
    target_pmids = {int(p) for p in pmids} if pmids is not None else None
    rows: list[dict] = []

    for study in entries:
        pmid = int(study["pmid"])
        if target_pmids is not None and pmid not in target_pmids:
            continue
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
                cell_name=_non_empty(arm.get("sample_label")) or _non_empty(arm.get("source")),
                condition=_non_empty(arm.get("condition")),
                condition_cytokines=_non_empty(arm.get("condition_cytokines")),
                condition_material=_non_empty(arm.get("condition_material")),
                src_cell_line=study.get("override") == "cell_line",
            )
            dose_val = arm.get("condition_dose")
            dur_val = arm.get("condition_duration_hours")
            control_role = _non_empty(arm.get("condition_control"))
            rows.append(
                {
                    "pmid": pmid,
                    "study_label": _non_empty(study.get("study_label")),
                    "arm_id": arm_id,
                    "sample_label": _non_empty(arm.get("sample_label")),
                    "profiled": prof,
                    "condition_status": _non_empty(arm.get("condition_status")),
                    "condition_combination": _non_empty(arm.get("condition_combination")),
                    "control_arm_id": ";".join(resolved_controls),
                    "is_control_arm": bool(control_role),
                    "control_role": control_role,
                    "intervention_type": intervention_type,
                    "intervention_types": ";".join(all_types),
                    "is_multi_factor": is_multi,
                    "target_gene": target_gene,
                    "variant_or_allele": _non_empty(arm.get("condition_genetic_variants")),
                    "cytokines": _non_empty(arm.get("condition_cytokines")),
                    "drugs": _non_empty(arm.get("condition_drugs")),
                    "infection": _non_empty(arm.get("condition_infection")),
                    "stimulation": _non_empty(arm.get("condition_stimulation")),
                    "transfection": _non_empty(arm.get("condition_transfection")),
                    "transduction": _non_empty(arm.get("condition_transduction")),
                    "antigen_exposure": _non_empty(arm.get("condition_antigen_exposure")),
                    "antigen_expression_mode": _non_empty(arm.get("antigen_expression_mode")),
                    "vehicle": _non_empty(arm.get("condition_vehicle")),
                    "baseline_engineering": _non_empty(arm.get("condition_baseline_engineering")),
                    "dose": float(dose_val) if dose_val is not None else float("nan"),
                    "dose_unit": _non_empty(arm.get("condition_dose_unit")),
                    "exposure_duration_hours": (
                        float(dur_val) if dur_val is not None else float("nan")
                    ),
                    "mhc_class": _non_empty(arm.get("mhc_class")),
                    "mhc": _non_empty(arm.get("mhc")),
                    "cell_lineage": lineage.cell_lineage,
                    "malignancy_status": lineage.malignancy_status,
                    "tumor_type": lineage.tumor_type,
                    "activation_state": lineage.activation_state,
                }
            )

    if not rows:
        return pd.DataFrame(columns=list(_CONTRAST_COLUMNS))
    return pd.DataFrame(rows)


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
