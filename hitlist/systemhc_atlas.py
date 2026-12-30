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

"""Source-qualified historical SysteMHC Atlas (180409_master_final) ligand ingestion (#1168).

Qualifies the archived 2019 SysteMHC Atlas ``180409_master_final`` distribution
(``data_systemhcatlas.20190506.tar.bz2`` -> ``data.csv.bz2``; 1,043,679 rows across 23
``SYSMHC00001``-``SYSMHC00023`` datasets, Shao et al., *Nucleic Acids Res* 2018, PMID 28985418):

- Pins archive SHA-256 (``3db7aaa297f03ff201f46d06e6a2702ce07038aef89593d15604feb315d4164a``)
  and source rights in ``hitlist/data/evidence_revisions/systemhc_atlas_180409.json``.
- Preserves raw SysteMHC Atlas evidence (``SysteMHC_ID``, cleaned ``SampleID``, ``dir0``,
  ``protein_id``, ``search_hit``, ``prob``, ``annotation_score``, ``numNeighbors``,
  ``spectral_counts``, ``top_allele``, ``MHCClass``, ``Organism``) and 1-based physical line
  locator without mutating or discarding source evidence.
- Keeps computationally inferred ``top_allele`` assignments strictly distinguishable from
  measured restrictions and sample genotypes: every single-allele ``top_allele`` row is tagged
  ``restriction_evidence="predicted"`` / ``is_predicted_restriction=True``; semicolon-joined
  multi-allele ties, ``unclassified``, and blank values remain honestly typed; and
  ``annotation_score`` (NetMHC/NetMHCpan predicted IC50) is **never** converted into a measured
  binding affinity (``is_binding_assay=False`` always).
- Exposes a reproducible view of MHCflurry's legacy filter (``prob >= 0.99``, single parseable
  ``top_allele``, deduplicated on ``(norm_allele, peptide)``) separately from raw evidence via
  :func:`extract_systemhc_legacy_view`.
- Traces each ``SysteMHC_ID`` to its verified original PMID, PRIDE accession, synthetic-library
  status (``SYSMHC00020``-``SYSMHC00022``), and shared specimen-lineage origin, and reconciles
  overlap with IEDB/CEDAR/direct supplements via :func:`reconcile_systemhc_against_observations`
  without duplicating positive observations or dropping contributor links.
"""

from __future__ import annotations

import bz2
import gzip
import io
import json
import re
import tarfile
from functools import lru_cache
from pathlib import Path
from typing import Any

import mhcgnomes
import numpy as np
import pandas as pd

from .curation_yaml import load_curation_yaml
from .provenance import file_digest

REVISION = "systemhc_atlas_180409_v3"
DATASET_NAME = "systemhc_atlas"
ATLAS_PMID = 28985418
CONTRACT_PATH = Path(__file__).parent / "data" / "evidence_revisions" / "systemhc_atlas_180409.json"
PROMOTED_COHORTS_PATH = Path(__file__).parent / "data" / "systemhc_promoted_cohorts.yaml"
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_PLAIN_AA_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")

SYSTEMHC_ASSIGNMENT_STATUSES: tuple[str, ...] = (
    "single_inferred",
    "ambiguous_tie",
    "unassigned",
    "unresolved",
)

SYSTEMHC_PROVENANCE_COLUMNS: tuple[str, ...] = (
    "source_url",
    "source_sha256",
    "pinned_source_verified",
    "source_line_number",
    "source_record_id",
    "systemhc_id",
    "systemhc_sample_id",
    "systemhc_dir0",
    "systemhc_protein_id",
    "systemhc_prob",
    "systemhc_annotation_score",
    "systemhc_num_neighbors",
    "systemhc_spectral_counts",
    "systemhc_top_allele_raw",
    "systemhc_top_allele_norm",
    "systemhc_allele_assignment_status",
    "systemhc_is_synthetic_library",
    "systemhc_original_pmid",
    "systemhc_fallback_pmid",
    "systemhc_pmid_role",
    "systemhc_atlas_v231201_pmid",
    "systemhc_original_accession",
    "systemhc_historical_v1_accession",
    "systemhc_shared_lineage_origin",
)

_ORGANISM_MAP: dict[str, tuple[str, str]] = {
    # raw Organism -> (mhc_species, source_organism)
    "human": ("Homo sapiens", "Homo sapiens"),
    "mouse": ("Mus musculus", "Mus musculus"),
    "mycobacterium tuberculosis": ("Homo sapiens", "Mycobacterium tuberculosis"),
    "epstein-barr virus and mycobacterium tuberculosis": (
        "Homo sapiens",
        "Epstein-Barr virus;Mycobacterium tuberculosis",
    ),
}


def load_systemhc_atlas_contract() -> dict[str, Any]:
    """Load the pinned SysteMHC Atlas 180409_master_final contract JSON."""
    return json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_systemhc_promoted_cohorts() -> dict[str, Any]:
    """Load curated non-IEDB SysteMHC Atlas cohorts promoted with verified full HLA haplotypes (#1827)."""
    if not PROMOTED_COHORTS_PATH.is_file():
        return {"samples": {}, "min_iprophet_prob": 0.99, "excluded_synthetic_sample_prefixes": []}
    raw = load_curation_yaml(PROMOTED_COHORTS_PATH) or {}
    return dict(raw) if isinstance(raw, dict) else {"samples": {}}


@lru_cache(maxsize=1)
def _deleted_or_unaccessioned_top_alleles() -> frozenset[str]:
    """Canonical deleted/unaccessioned HLA tokens declared in the SysteMHC contract (#1279)."""
    raw = load_systemhc_atlas_contract().get("deleted_or_unaccessioned_top_alleles") or {}
    return frozenset(str(k).strip() for k in raw if str(k).strip())


def clean_systemhc_sample_id(raw: Any) -> str:
    """Strip HTML anchor tags from SysteMHC Atlas ``SampleID`` values."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return ""
    return _HTML_TAG_RE.sub("", str(raw)).strip()


def parse_systemhc_top_allele(raw: Any) -> tuple[str, str]:
    """Normalize a SysteMHC Atlas ``top_allele`` string and classify its assignment basis.

    Returns ``(normalized_string, assignment_status)`` where ``assignment_status`` is one of:
    - ``"single_inferred"``: one canonical allele parsed by ``mhcgnomes``
    - ``"ambiguous_tie"``: semicolon-delimited multi-allele tie (all components canonicalized)
    - ``"unassigned"``: empty, ``NaN``, or literal ``"unclassified"``
    - ``"unresolved"``: non-empty string that could not be parsed by ``mhcgnomes`` or names
      a deleted/unaccessioned classical HLA allele declared in the contract (#1279)
    """
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return "", "unassigned"
    text = str(raw).strip()
    if not text or text.lower() in {"nan", "none", "unclassified"}:
        return "", "unassigned"

    blocked = _deleted_or_unaccessioned_top_alleles()

    if ";" in text:
        parts = [p.strip() for p in text.split(";") if p.strip()]
        resolved: list[str] = []
        for tok in parts:
            parsed = mhcgnomes.parse(tok, raise_on_error=False)
            if parsed is None or not isinstance(parsed, mhcgnomes.Allele):
                return "", "unresolved"
            canonical = parsed.to_string()
            if canonical in blocked:
                return "", "unresolved"
            resolved.append(canonical)
        uniq = sorted(set(resolved))
        if len(uniq) == 1:
            return uniq[0], "single_inferred"
        return ";".join(uniq), "ambiguous_tie"

    parsed = mhcgnomes.parse(text, raise_on_error=False)
    if parsed is not None and isinstance(parsed, mhcgnomes.Allele):
        canonical = parsed.to_string()
        if canonical in blocked:
            return "", "unresolved"
        return canonical, "single_inferred"
    return "", "unresolved"


def _read_systemhc_csv(path: Path) -> pd.DataFrame:
    """Read ``data.csv.bz2``, plain CSV, or nested ``data.csv.bz2`` inside ``.tar.bz2``.

    Detects archive/compression formats by file contents (not filename suffix) so
    extensionless files staged by ``datacache.materialize()`` read cleanly (#1188).
    """
    if tarfile.is_tarfile(path):
        with tarfile.open(path, "r:*") as tf:
            for member in tf.getmembers():
                if member.isfile() and member.name.endswith("data.csv.bz2"):
                    extracted = tf.extractfile(member)
                    if extracted is None:
                        continue
                    with bz2.open(io.BytesIO(extracted.read()), "rt", encoding="utf-8") as fh:
                        return pd.read_csv(fh, low_memory=False)
                if member.isfile() and member.name.endswith("data.csv"):
                    extracted = tf.extractfile(member)
                    if extracted is None:
                        continue
                    return pd.read_csv(extracted, low_memory=False)
        raise FileNotFoundError(f"No data.csv.bz2 or data.csv member found inside {path}")
    with path.open("rb") as raw_fh:
        magic = raw_fh.read(3)
    if magic == b"BZh":
        with bz2.open(path, "rt", encoding="utf-8") as fh:
            return pd.read_csv(fh, low_memory=False)
    if magic[:2] == b"\x1f\x8b":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return pd.read_csv(fh, low_memory=False)
    return pd.read_csv(path, low_memory=False)


def _fallback_class_restriction(mhc_species: str, mhc_class: str) -> str:
    if mhc_species == "Mus musculus":
        return "H2 class II" if mhc_class == "II" else "H2 class I"
    return "HLA class II" if mhc_class == "II" else "HLA class I"


def scan_systemhc_atlas(
    path: str | Path,
    *,
    min_probability: float | None = None,
    exclude_synthetic_libraries: bool = False,
    verify_pinned_digest: bool = True,
    provenance: Any | None = None,
) -> pd.DataFrame:
    """Scan SysteMHC Atlas ``180409_master_final`` into Hitlist's shared MS schema (#1168).

    Never converts ``annotation_score`` or historical qualitative labels into binding
    affinities (``is_binding_assay=False`` on every row). Every computationally inferred
    ``top_allele`` carries ``restriction_evidence="predicted"`` and
    ``is_predicted_restriction=True``.
    """
    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(f"SysteMHC Atlas source not found: {src}")

    contract = load_systemhc_atlas_contract()
    src_meta = contract["source"]
    datasets_meta: dict[str, dict[str, Any]] = contract["datasets"]

    digest_info = file_digest(src)
    actual_sha = str(digest_info["sha256"])
    actual_size = int(digest_info["size_bytes"])
    expected_sha = str(src_meta["sha256"])
    expected_size = int(src_meta["size_bytes"])
    pinned_ok = actual_sha == expected_sha and actual_size == expected_size
    if verify_pinned_digest and not pinned_ok:
        raise ValueError(
            f"SysteMHC Atlas digest mismatch for {src}: expected ({expected_sha}, {expected_size}B), "
            f"got ({actual_sha}, {actual_size}B)"
        )

    raw_df = _read_systemhc_csv(src)
    if raw_df.empty:
        return pd.DataFrame()

    required = {"SysteMHC_ID", "SampleID", "search_hit", "prob", "top_allele", "MHCClass"}
    missing = required - set(raw_df.columns)
    if missing:
        raise ValueError(f"SysteMHC Atlas input {src} missing columns: {sorted(missing)}")

    line_nums = np.arange(2, len(raw_df) + 2, dtype=np.int64)
    raw_df = raw_df.copy()
    raw_df["_line_num"] = line_nums

    peps = raw_df["search_hit"].astype("string").fillna("").str.strip().str.upper()
    valid_pep = peps.str.match(_PLAIN_AA_RE, na=False)
    probs = pd.to_numeric(raw_df["prob"], errors="coerce")

    keep = valid_pep.copy()
    if min_probability is not None:
        keep &= probs.notna() & probs.ge(float(min_probability))

    sys_ids = raw_df["SysteMHC_ID"].astype("string").fillna("").str.strip()
    is_synth = sys_ids.map(
        lambda sid: bool(datasets_meta.get(sid, {}).get("is_synthetic_library", False))
    )
    if exclude_synthetic_libraries:
        keep &= ~is_synth

    if not keep.any():
        return pd.DataFrame()

    sub = raw_df.loc[keep].reset_index(drop=True)
    sub_peps = peps.loc[keep].reset_index(drop=True)
    sub_probs = probs.loc[keep].reset_index(drop=True)
    sub_sys_ids = sys_ids.loc[keep].reset_index(drop=True)
    sub_is_synth = is_synth.loc[keep].reset_index(drop=True)

    # Deduplicated allele parsing across unique raw top_allele tokens
    raw_alleles = sub["top_allele"].astype("string").fillna("").str.strip()
    allele_cache = {tok: parse_systemhc_top_allele(tok) for tok in raw_alleles.unique().tolist()}
    norm_alleles = raw_alleles.map(lambda t: allele_cache[t][0])
    assign_status = raw_alleles.map(lambda t: allele_cache[t][1])

    # Organism & MHC class normalization
    raw_orgs = (
        sub["Organism"].astype("string").fillna("").str.strip()
        if "Organism" in sub.columns
        else pd.Series("", index=sub.index, dtype="string")
    )
    org_cache = {
        o: _ORGANISM_MAP.get(o.lower(), ("Homo sapiens", o or "Homo sapiens"))
        for o in raw_orgs.unique().tolist()
    }
    mhc_species = raw_orgs.map(lambda o: org_cache[o][0])
    source_org = raw_orgs.map(lambda o: org_cache[o][1])
    mhc_class = (
        sub["MHCClass"]
        .astype("string")
        .fillna("")
        .str.strip()
        .str.upper()
        .map(lambda c: "II" if c == "II" else "I")
    )

    # Override mhc_species from canonical single allele when unambiguous (e.g. H2-D*b -> Mus musculus)
    is_mouse_allele = norm_alleles.str.startswith("H2-")
    mhc_species = mhc_species.where(~is_mouse_allele, "Mus musculus")

    # Build mhc_restriction & restriction_evidence:
    # single_inferred -> inferred single allele, ALWAYS restriction_evidence="predicted"
    # ambiguous_tie -> inferred multi-allele tie, restriction_evidence="predicted"
    # unassigned / unresolved -> class-level fallback, restriction_evidence="unknown"
    fallback_rest = [
        _fallback_class_restriction(sp, cls)
        for sp, cls in zip(mhc_species.tolist(), mhc_class.tolist(), strict=True)
    ]
    mhc_restriction = [
        na if st in {"single_inferred", "ambiguous_tie"} and na else fb
        for na, st, fb in zip(
            norm_alleles.tolist(), assign_status.tolist(), fallback_rest, strict=True
        )
    ]
    restriction_evidence = [
        "predicted" if st in {"single_inferred", "ambiguous_tie"} else "unknown"
        for st in assign_status.tolist()
    ]
    is_predicted = [ev == "predicted" for ev in restriction_evidence]

    # Sample & study metadata
    raw_samples = sub["SampleID"].astype("string").fillna("")
    sample_cache = {s: clean_systemhc_sample_id(s) for s in raw_samples.unique().tolist()}
    clean_samples = raw_samples.map(sample_cache)

    orig_pmids = sub_sys_ids.map(lambda sid: datasets_meta.get(sid, {}).get("original_pmid"))
    fallback_pmids_raw = sub_sys_ids.map(
        lambda sid: datasets_meta.get(sid, {}).get(
            "fallback_pmid",
            ATLAS_PMID if datasets_meta.get(sid, {}).get("original_pmid") is None else None,
        )
    )
    pmid_roles = sub_sys_ids.map(
        lambda sid: str(
            datasets_meta.get(sid, {}).get("pmid_role")
            or (
                "atlas_fallback"
                if datasets_meta.get(sid, {}).get("original_pmid") is None
                else "verified_primary"
            )
        )
    )
    atlas_v231201_pmids = sub_sys_ids.map(
        lambda sid: (
            str((datasets_meta.get(sid, {}).get("atlas_v231201") or {}).get("pmid"))
            if (datasets_meta.get(sid, {}).get("atlas_v231201") or {}).get("pmid") is not None
            else str((datasets_meta.get(sid, {}).get("atlas_v231201") or {}).get("status") or "")
        )
    )
    effective_pmids = pd.Series(
        [
            int(op)
            if op is not None and not pd.isna(op)
            else (int(fp) if fp is not None and not pd.isna(fp) else ATLAS_PMID)
            for op, fp in zip(orig_pmids.tolist(), fallback_pmids_raw.tolist(), strict=True)
        ],
        dtype="Int64",
    )
    orig_accessions = sub_sys_ids.map(
        lambda sid: str(datasets_meta.get(sid, {}).get("original_accession") or "")
    )
    hist_v1_accessions = sub_sys_ids.map(
        lambda sid: str(
            datasets_meta.get(sid, {}).get("historical_v1_accession")
            or datasets_meta.get(sid, {}).get("original_accession")
            or ""
        )
    )
    shared_origins = sub_sys_ids.map(
        lambda sid: str(datasets_meta.get(sid, {}).get("shared_lineage_origin") or "")
    )

    ann_scores = (
        pd.to_numeric(sub["annotation_score"], errors="coerce")
        if "annotation_score" in sub.columns
        else pd.Series(np.nan, index=sub.index, dtype="float64")
    )
    num_neighbors = (
        pd.to_numeric(sub["numNeighbors"], errors="coerce").astype("Int64")
        if "numNeighbors" in sub.columns
        else pd.Series([pd.NA] * len(sub), index=sub.index, dtype="Int64")
    )
    spec_counts = (
        pd.to_numeric(sub["spectral_counts"], errors="coerce").astype("Int64")
        if "spectral_counts" in sub.columns
        else pd.Series([pd.NA] * len(sub), index=sub.index, dtype="Int64")
    )
    protein_ids = (
        sub["protein_id"].astype("string").fillna("").str.strip()
        if "protein_id" in sub.columns
        else pd.Series("", index=sub.index, dtype="string")
    )
    dir0_col = (
        sub["dir0"].astype("string").fillna("").str.strip()
        if "dir0" in sub.columns
        else pd.Series("", index=sub.index, dtype="string")
    )

    sub_lines = sub["_line_num"].tolist()
    assay_iris = [f"systemhc_atlas:180409:line:{ln}" for ln in sub_lines]
    ref_iris = [f"https://pubmed.ncbi.nlm.nih.gov/{int(p)}/" for p in effective_pmids.tolist()]

    out = pd.DataFrame(
        {
            "peptide": sub_peps,
            "peptide_length": sub_peps.str.len().astype("Int64"),
            "peptide_modifications": "",
            "has_ptm": False,
            "ptm_category": "unmodified",
            "mhc_restriction": mhc_restriction,
            "mhc_class": mhc_class,
            "mhc_class_reported": mhc_class,
            "mhc_species": mhc_species,
            "species": mhc_species,
            "source_organism": source_org,
            "source_molecule": protein_ids,
            "pmid": effective_pmids,
            "source": DATASET_NAME,
            "assay_iri": assay_iris,
            "reference_iri": ref_iris,
            "assay_method": "mass spectrometry (SysteMHC Atlas reanalysis)",
            "qualitative_measurement": pd.Series([pd.NA] * len(sub), dtype="string"),
            "is_binding_assay": False,
            "is_ms_elution": True,
            "is_monoallelic": False,
            "is_predicted_restriction": is_predicted,
            "restriction_evidence": restriction_evidence,
            "mhc_restriction_evidence_code": [
                "MHC binding prediction" if p else "" for p in is_predicted
            ],
            "attributed_sample_label": clean_samples,
            "quantitative_value": np.nan,
            "measurement_units": "",
            "measurement_inequality": "",
            "source_url": str(src_meta["source_url"]),
            "source_sha256": actual_sha,
            "pinned_source_verified": bool(pinned_ok),
            "source_line_number": sub["_line_num"].astype("Int64"),
            "source_record_id": [f"180409_master_final:line:{ln}" for ln in sub_lines],
            "systemhc_id": sub_sys_ids,
            "systemhc_sample_id": clean_samples,
            "systemhc_dir0": dir0_col,
            "systemhc_protein_id": protein_ids,
            "systemhc_prob": sub_probs.astype("float64"),
            "systemhc_annotation_score": ann_scores.astype("float64"),
            "systemhc_num_neighbors": num_neighbors,
            "systemhc_spectral_counts": spec_counts,
            "systemhc_top_allele_raw": raw_alleles,
            "systemhc_top_allele_norm": norm_alleles,
            "systemhc_allele_assignment_status": assign_status,
            "systemhc_is_synthetic_library": sub_is_synth.astype(bool),
            "systemhc_original_pmid": pd.Series(orig_pmids.tolist(), dtype="Int64"),
            "systemhc_fallback_pmid": pd.Series(fallback_pmids_raw.tolist(), dtype="Int64"),
            "systemhc_pmid_role": pmid_roles.astype("string"),
            "systemhc_atlas_v231201_pmid": atlas_v231201_pmids.astype("string"),
            "systemhc_original_accession": orig_accessions,
            "systemhc_historical_v1_accession": hist_v1_accessions.astype("string"),
            "systemhc_shared_lineage_origin": shared_origins,
        }
    )

    if provenance is not None and not out.empty:
        provenance.register_source(
            DATASET_NAME,
            src,
            description=f"{src_meta['atlas_citation']} ({src_meta['source_url']})",
        )
        prov_ids: list[str] = []
        for logical_row, (
            ln,
            sid,
            smp,
            pep,
            prob_v,
            ann_v,
            raw_a,
            cls_v,
            orig_pmid_v,
            fb_pmid_v,
            role_v,
            v23_pmid_v,
            acc_v,
            v1_acc_v,
        ) in enumerate(
            zip(
                sub_lines,
                sub_sys_ids.tolist(),
                clean_samples.tolist(),
                sub_peps.tolist(),
                sub_probs.tolist(),
                ann_scores.tolist(),
                raw_alleles.tolist(),
                mhc_class.tolist(),
                orig_pmids.tolist(),
                fallback_pmids_raw.tolist(),
                pmid_roles.tolist(),
                atlas_v231201_pmids.tolist(),
                orig_accessions.tolist(),
                hist_v1_accessions.tolist(),
                strict=True,
            ),
            start=1,
        ):
            # Keep contributor original_pmid strictly blank when original_pmid is
            # unreported (e.g. SYSMHC00001 multi-lab pilot), recording fallback_pmid
            # and Atlas v.231201 claim as distinct roles (#1217).
            orig_pmid_str = (
                "" if orig_pmid_v is None or pd.isna(orig_pmid_v) else str(int(orig_pmid_v))
            )
            fb_pmid_str = "" if fb_pmid_v is None or pd.isna(fb_pmid_v) else str(int(fb_pmid_v))
            rec_id = provenance.record(
                DATASET_NAME,
                logical_row,
                {
                    "line": str(ln),
                    "SysteMHC_ID": str(sid),
                    "SampleID": str(smp),
                    "search_hit": str(pep),
                    "prob": "" if pd.isna(prob_v) else f"{prob_v:.6g}",
                    "annotation_score": "" if pd.isna(ann_v) else f"{ann_v:.6g}",
                    "top_allele": str(raw_a),
                    "MHCClass": str(cls_v),
                    "pmid": orig_pmid_str,
                    "fallback_pmid": fb_pmid_str,
                    "pmid_role": str(role_v),
                    "atlas_v231201_pmid": str(v23_pmid_v),
                    "original_accession": str(acc_v),
                    "historical_v1_accession": str(v1_acc_v),
                },
                [str(sid), str(smp), str(pep), str(raw_a), str(cls_v)],
            )
            prov_ids.append(provenance.observe(rec_id))
        out["provenance_id"] = prov_ids
    return out


def extract_systemhc_legacy_view(
    df: pd.DataFrame,
    *,
    min_probability: float = 0.99,
) -> pd.DataFrame:
    """Reproduce MHCflurry's historical SysteMHC Atlas filter as a separate view (#1168).

    Filters to ``systemhc_prob >= min_probability`` and single canonical ``top_allele``
    (``systemhc_allele_assignment_status == "single_inferred"``), then deduplicates by
    ``(systemhc_top_allele_norm, peptide)`` keeping the highest-probability row first.
    Never mutates the input frame or converts ``annotation_score`` into binding affinity.
    """
    if df.empty:
        return df.copy()
    probs = pd.to_numeric(df["systemhc_prob"], errors="coerce")
    mask = (
        probs.notna()
        & probs.ge(float(min_probability))
        & df["systemhc_allele_assignment_status"].eq("single_inferred")
        & df["systemhc_top_allele_norm"].astype("string").fillna("").ne("")
    )
    sub = df.loc[mask].copy()
    if sub.empty:
        return sub
    sub = sub.sort_values(
        ["systemhc_prob", "source_line_number"], ascending=[False, True]
    ).drop_duplicates(subset=["systemhc_top_allele_norm", "peptide"], keep="first")
    return sub.reset_index(drop=True)


def reconcile_systemhc_against_observations(
    sysmhc_df: pd.DataFrame,
    obs_df: pd.DataFrame,
    *,
    min_probability: float = 0.99,
    exclude_synthetic_libraries: bool = True,
    min_mhc2_length: int | None = None,
    provenance: Any | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Reconcile SysteMHC Atlas observations against IEDB/CEDAR/direct supplements (#1168, #1217).

    - Excludes synthetic peptide libraries (``SYSMHC00020``-``SYSMHC00022``) when
      ``exclude_synthetic_libraries=True`` and rows below ``min_probability`` from the
      retained cellular MS presentation output while keeping full audit counts.
    - Deduplicates traced reanalyses where ``(pmid, peptide, mhc_class)`` already exists in
      ``obs_df`` and within-SysteMHC duplicates on ``(pmid, sample_id, peptide, mhc_class)``,
      redirecting contributor provenance onto the surviving observation so no positive
      observation is duplicated and no contributor link is dropped.
    - When ``min_mhc2_length`` is specified (e.g. ``12`` in ``builder.py``), accounts for
      short MHC-II peptides explicitly as ``excluded_short_mhc2`` so the conservation
      identity holds with ``n_unaccounted_residual == 0``.
    """
    if sysmhc_df.empty:
        return sysmhc_df.copy(), {
            "n_raw_rows": 0,
            "n_eligible_non_synthetic_rows": 0,
            "n_retained_rows": 0,
            "n_excluded_synthetic": 0,
            "n_excluded_below_prob": 0,
            "n_excluded_short_mhc2": 0,
            "n_matched_same_study": 0,
            "n_matched_cross_study": 0,
            "n_recovered_novel_peptide": 0,
            "n_within_systemhc_duplicate": 0,
            "n_unresolved_allele": 0,
            "n_provenance_redirects": 0,
            "n_provenance_redirects_same_study": 0,
            "n_provenance_redirects_within_systemhc": 0,
            "n_unaccounted_residual": 0,
            "by_dataset": {},
            "by_allele": {},
            "legacy_subset": {"n_distinct_allele_peptide_pairs": 0},
        }

    work = sysmhc_df.copy().reset_index(drop=True)
    probs = pd.to_numeric(work["systemhc_prob"], errors="coerce")
    is_synth = work["systemhc_is_synthetic_library"].astype(bool)
    below_prob = probs.isna() | probs.lt(float(min_probability))
    excluded_synth = is_synth if exclude_synthetic_libraries else pd.Series(False, index=work.index)
    excluded_prob = (~excluded_synth) & below_prob

    # Build lookup sets from existing observations (IEDB / CEDAR / direct supplements).
    # Pre-filter obs_df to peptides present in SysteMHC (and same_study_target to
    # SysteMHC PMIDs) so reconciliation does not materialize a multi-million-entry
    # Python dict across unrelated observations (#63).
    same_study_target: dict[tuple[int, str, str], str] = {}
    cross_pep_cls: set[tuple[str, str]] = set()
    cross_rest_pep: set[tuple[str, str]] = set()
    w_pmids = work["pmid"].tolist()
    w_peps = work["peptide"].astype(str).tolist()
    sys_peps = {p for p in w_peps if p}
    sys_pmids = {int(p) if p is not None and not pd.isna(p) else ATLAS_PMID for p in w_pmids}
    if obs_df is not None and not obs_df.empty and sys_peps:
        o_pep_all = obs_df["peptide"].astype("string").fillna("").str.strip().str.upper()
        pep_mask = o_pep_all.isin(sys_peps)
        if pep_mask.any():
            obs_sub = obs_df.loc[pep_mask]
            o_pep = o_pep_all.loc[pep_mask]
            del o_pep_all
            o_pmid = pd.to_numeric(obs_sub["pmid"], errors="coerce")
            o_cls = obs_sub["mhc_class"].astype("string").fillna("").str.strip().str.upper()
            o_rest = (
                obs_sub["mhc_restriction"].astype("string").fillna("").str.strip()
                if "mhc_restriction" in obs_sub.columns
                else pd.Series("", index=obs_sub.index, dtype="string")
            )
            o_pid = (
                obs_sub["provenance_id"].astype("string").fillna("")
                if "provenance_id" in obs_sub.columns
                else pd.Series("", index=obs_sub.index, dtype="string")
            )
            for p_val, pep, cls, rest, pid in zip(
                o_pmid.tolist(),
                o_pep.tolist(),
                o_cls.tolist(),
                o_rest.tolist(),
                o_pid.tolist(),
                strict=True,
            ):
                if not pep:
                    continue
                cross_pep_cls.add((pep, cls))
                if rest:
                    cross_rest_pep.add((rest, pep))
                if not pd.isna(p_val):
                    p_int_obs = int(p_val)
                    if p_int_obs in sys_pmids:
                        k = (p_int_obs, pep, cls)
                        if k not in same_study_target:
                            same_study_target[k] = pid

    statuses: list[str] = []
    n_same_study_redirects = 0
    n_within_redirects = 0
    has_prov = provenance is not None and "provenance_id" in work.columns
    w_cls = work["mhc_class"].astype(str).tolist()
    w_pids = work["provenance_id"].astype(str).tolist() if has_prov else [""] * len(work)

    # Track same-study duplicates & within-SysteMHC deduplication by (pmid, sample_id, peptide, mhc_class).
    # Store the surviving provenance_id so within-SysteMHC duplicates redirect rather than dropping links (#1217).
    seen_retained: dict[tuple[int, str, str, str], str] = {}
    w_samples = work["systemhc_sample_id"].astype(str).tolist()

    for ex_s, ex_p, p_val, pep, cls, smp, src_pid in zip(
        excluded_synth.tolist(),
        excluded_prob.tolist(),
        w_pmids,
        w_peps,
        w_cls,
        w_samples,
        w_pids,
        strict=True,
    ):
        if ex_s:
            statuses.append("excluded_synthetic")
            continue
        if ex_p:
            statuses.append("excluded_below_prob")
            continue
        p_int = int(p_val) if p_val is not None and not pd.isna(p_val) else ATLAS_PMID
        k_same = (p_int, pep, cls)
        if k_same in same_study_target:
            statuses.append("matched_same_study")
            tgt_pid = same_study_target[k_same]
            if has_prov and src_pid and tgt_pid:
                provenance.redirect(src_pid, tgt_pid, "supplementary_overlap")
                n_same_study_redirects += 1
            continue
        k_within = (p_int, smp, pep, cls)
        if k_within in seen_retained:
            statuses.append("within_systemhc_duplicate")
            kept_pid = seen_retained[k_within]
            if has_prov and src_pid and kept_pid:
                provenance.redirect(src_pid, kept_pid, "within_file_overlap")
                n_within_redirects += 1
            continue
        if min_mhc2_length is not None and cls == "II" and len(pep) < int(min_mhc2_length):
            statuses.append("excluded_short_mhc2")
            continue
        seen_retained[k_within] = src_pid
        if (pep, cls) in cross_pep_cls:
            statuses.append("recovered_cross_study_peptide_present")
        else:
            statuses.append("recovered_novel_peptide")

    work["_reconcile_status"] = statuses
    retained = (
        work[
            work["_reconcile_status"].isin(
                {"recovered_cross_study_peptide_present", "recovered_novel_peptide"}
            )
        ]
        .drop(columns=["_reconcile_status"])
        .reset_index(drop=True)
    )

    # Per-dataset breakdown
    by_dataset: dict[str, dict[str, int]] = {}
    for sid, grp in work.groupby("systemhc_id", sort=True):
        vc = grp["_reconcile_status"].value_counts().to_dict()
        by_dataset[str(sid)] = {
            "raw": len(grp),
            "matched_same_study": int(vc.get("matched_same_study", 0)),
            "matched_cross_study": int(vc.get("recovered_cross_study_peptide_present", 0)),
            "recovered_novel": int(vc.get("recovered_novel_peptide", 0)),
            "recovered_total": int(
                vc.get("recovered_cross_study_peptide_present", 0)
                + vc.get("recovered_novel_peptide", 0)
            ),
            "within_systemhc_duplicate": int(vc.get("within_systemhc_duplicate", 0)),
            "excluded_short_mhc2": int(vc.get("excluded_short_mhc2", 0)),
            "excluded_synthetic": int(vc.get("excluded_synthetic", 0)),
            "excluded_below_prob": int(vc.get("excluded_below_prob", 0)),
            "unresolved_allele": int(
                (grp["systemhc_allele_assignment_status"] == "unresolved").sum()
            ),
        }

    # Legacy 0.99 single-allele view reconciliation against obs_df
    legacy = extract_systemhc_legacy_view(work, min_probability=min_probability)
    by_allele: dict[str, dict[str, int]] = {}
    if not legacy.empty:
        leg_exact = [
            (a, p) in cross_rest_pep
            for a, p in zip(
                legacy["systemhc_top_allele_norm"].tolist(),
                legacy["peptide"].tolist(),
                strict=True,
            )
        ]
        leg_pep_only = [
            (p, c) in cross_pep_cls
            for p, c in zip(legacy["peptide"].tolist(), legacy["mhc_class"].tolist(), strict=True)
        ]
        legacy = legacy.assign(_exact_match=leg_exact, _pep_match=leg_pep_only)
        for allele, grp in legacy.groupby("systemhc_top_allele_norm", sort=True):
            by_allele[str(allele)] = {
                "legacy_pairs": len(grp),
                "matched_exact_restriction_peptide": int(grp["_exact_match"].sum()),
                "matched_peptide_any_restriction": int(grp["_pep_match"].sum()),
                "unmatched_exact": int((~grp["_exact_match"]).sum()),
                "unmatched_peptide": int((~grp["_pep_match"]).sum()),
            }

    vc_all = work["_reconcile_status"].value_counts().to_dict()
    n_excluded_synth = int(vc_all.get("excluded_synthetic", 0))
    n_excluded_prob = int(vc_all.get("excluded_below_prob", 0))
    n_excluded_short_mhc2 = int(vc_all.get("excluded_short_mhc2", 0))
    n_matched_same = int(vc_all.get("matched_same_study", 0))
    n_within_dup = int(vc_all.get("within_systemhc_duplicate", 0))
    n_eligible = len(work) - n_excluded_synth - n_excluded_prob
    n_unaccounted = len(work) - (
        n_excluded_synth
        + n_excluded_prob
        + n_excluded_short_mhc2
        + n_matched_same
        + n_within_dup
        + len(retained)
    )
    summary: dict[str, Any] = {
        "n_raw_rows": len(work),
        "n_eligible_non_synthetic_rows": n_eligible,
        "n_retained_rows": len(retained),
        "n_matched_same_study": n_matched_same,
        "n_matched_cross_study": int(vc_all.get("recovered_cross_study_peptide_present", 0)),
        "n_recovered_novel_peptide": int(vc_all.get("recovered_novel_peptide", 0)),
        "n_within_systemhc_duplicate": n_within_dup,
        "n_excluded_short_mhc2": n_excluded_short_mhc2,
        "n_excluded_synthetic": n_excluded_synth,
        "n_excluded_below_prob": n_excluded_prob,
        "n_unresolved_allele": int(
            (work["systemhc_allele_assignment_status"] == "unresolved").sum()
        ),
        "n_provenance_redirects": int(n_same_study_redirects + n_within_redirects),
        "n_provenance_redirects_same_study": int(n_same_study_redirects),
        "n_provenance_redirects_within_systemhc": int(n_within_redirects),
        "n_unaccounted_residual": int(n_unaccounted),
        "by_dataset": by_dataset,
        "by_allele": by_allele,
        "legacy_subset": {
            "min_probability": float(min_probability),
            "n_distinct_allele_peptide_pairs": len(legacy),
            "n_matched_exact_restriction_peptide": int(legacy["_exact_match"].sum())
            if not legacy.empty
            else 0,
            "n_unmatched_exact_restriction_peptide": int((~legacy["_exact_match"]).sum())
            if not legacy.empty
            else 0,
            "n_unmatched_peptide_any_restriction": int((~legacy["_pep_match"]).sum())
            if not legacy.empty
            else 0,
        },
    }
    return retained, summary
