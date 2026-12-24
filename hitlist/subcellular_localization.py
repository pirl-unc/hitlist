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

"""Source-protein subcellular localization annotations (UniProt Swiss-Prot + HPA) (#1617).

Maps curated UniProtKB/Swiss-Prot ``Subcellular location [CC]`` comments
(CC BY 4.0) and Human Protein Atlas ``subcellular_location.tsv.zip``
(CC BY-SA 3.0) onto a canonical antigen-presentation compartment vocabulary
and attaches them to ``host_protein_sequences.parquet`` keyed by
``(proteome_id, protein_id)``.

External reference files are optional and never bundled in the Apache-2.0
wheel; callers may register them locally via ``hitlist.downloads``
(``hpa_subcellular_location`` and ``uniprot_human_subcellular``) or pass
explicit file paths. Proteins without matched reference evidence receive
explicit ``"unknown"`` / ``"unreported"`` sentinel annotations.
"""

from __future__ import annotations

import gzip
import re
import zipfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

#: Canonical antigen-presentation subcellular compartment vocabulary (#1617).
#: Generic ``"er"`` is emitted only when a source reports ``Endoplasmic
#: reticulum`` without distinguishing lumen vs. membrane (e.g., HPA-only or
#: unqualified UniProt ER entries), and is automatically dropped whenever
#: ``"er_lumen"`` or ``"er_membrane"`` is present for the same protein.
SUBCELLULAR_LOCALIZATION_VALUES: tuple[str, ...] = (
    "cytosol",
    "nucleus",
    "er_lumen",
    "er_membrane",
    "er",
    "golgi",
    "plasma_membrane",
    "secreted",
    "endosome_lysosome",
    "mitochondria",
    "unknown",
)

SUBCELLULAR_LOCALIZATION_SET: frozenset[str] = frozenset(SUBCELLULAR_LOCALIZATION_VALUES)

SUBCELLULAR_LOCALIZATION_SOURCES: tuple[str, ...] = (
    "uniprot+hpa",
    "uniprot",
    "hpa",
    "unreported",
)

SUBCELLULAR_LOCALIZATION_SOURCE_SET: frozenset[str] = frozenset(SUBCELLULAR_LOCALIZATION_SOURCES)

SUBCELLULAR_LOCALIZATION_RELIABILITIES: tuple[str, ...] = (
    "curated_swissprot",
    "hpa_enhanced",
    "hpa_supported",
    "hpa_approved",
    "hpa_uncertain",
    "unreported",
)

SUBCELLULAR_LOCALIZATION_COLUMNS: tuple[str, ...] = (
    "subcellular_localization",
    "primary_subcellular_localization",
    "subcellular_localization_source",
    "subcellular_localization_reliability",
)

_UNIPROT_PIPE_RE = re.compile(r"^(?:sp|tr)\|([A-Z0-9]+)(?:-\d+)?\|", re.IGNORECASE)
_UNIPROT_BARE_RE = re.compile(
    r"^([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})(?:-\d+)?$"
)
_UNIPROT_NOTE_RE = re.compile(r"Note=.*?(?=;\s*SUBCELLULAR LOCATION:|$)", re.DOTALL)
_UNIPROT_PREFIX_RE = re.compile(r"SUBCELLULAR LOCATION:\s*", re.IGNORECASE)
_UNIPROT_ISOFORM_RE = re.compile(r"\[[^\]]+\]:\s*")
_UNIPROT_ECO_RE = re.compile(r"\{[^}]*\}")
_ENST_RE = re.compile(r"\b(ENST\d+)(?:\.\d+)?\b")
_ENSG_RE = re.compile(r"\b(ENSG\d+)(?:\.\d+)?\b")

_MEMBRANE_TOPOLOGY_TOKENS: tuple[str, ...] = (
    "membrane protein",
    "single-pass",
    "multi-pass",
    "peripheral membrane",
    "lipid-anchor",
    "gpi-anchor",
    "transmembrane",
)

#: Deterministic mapping from Human Protein Atlas subcellular location labels
#: (``Main location``, ``Additional location``, ``Extracellular location``) to
#: canonical :data:`SUBCELLULAR_LOCALIZATION_VALUES`.
HPA_TERM_TO_COMPARTMENT: Mapping[str, str] = {
    # Cytosol / cytoskeleton / cytoplasmic organelles accessed by cytosolic proteasome
    "cytosol": "cytosol",
    "actin filaments": "cytosol",
    "aggresome": "cytosol",
    "annulus": "cytosol",
    "basal body": "cytosol",
    "calyx": "cytosol",
    "centriolar satellite": "cytosol",
    "centrosome": "cytosol",
    "cleavage furrow": "cytosol",
    "connecting piece": "cytosol",
    "cytokinetic bridge": "cytosol",
    "cytoplasmic bodies": "cytosol",
    "end piece": "cytosol",
    "equatorial segment": "cytosol",
    "flagellar centriole": "cytosol",
    "intermediate filaments": "cytosol",
    "lipid droplets": "cytosol",
    "microtubule ends": "cytosol",
    "microtubules": "cytosol",
    "mid piece": "cytosol",
    "midbody": "cytosol",
    "midbody ring": "cytosol",
    "mitotic spindle": "cytosol",
    "perinuclear theca": "cytosol",
    "peroxisomes": "cytosol",
    "principal piece": "cytosol",
    "rods & rings": "cytosol",
    # Nucleus
    "kinetochore": "nucleus",
    "mitotic chromosome": "nucleus",
    "nuclear bodies": "nucleus",
    "nuclear membrane": "nucleus",
    "nuclear speckles": "nucleus",
    "nucleoli": "nucleus",
    "nucleoli fibrillar center": "nucleus",
    "nucleoli rim": "nucleus",
    "nucleoplasm": "nucleus",
    # ER (HPA IF does not distinguish ER lumen vs. ER membrane)
    "endoplasmic reticulum": "er",
    # Golgi
    "golgi apparatus": "golgi",
    # Plasma membrane & cell-surface projections / junctions
    "cell junctions": "plasma_membrane",
    "focal adhesion sites": "plasma_membrane",
    "plasma membrane": "plasma_membrane",
    "primary cilium": "plasma_membrane",
    "primary cilium tip": "plasma_membrane",
    "primary cilium transition zone": "plasma_membrane",
    # Secreted
    "predicted to be secreted": "secreted",
    # Endosomal / lysosomal / vesicular compartments
    "acrosome": "endosome_lysosome",
    "endosomes": "endosome_lysosome",
    "lysosomes": "endosome_lysosome",
    "vesicles": "endosome_lysosome",
    # Mitochondria
    "mitochondria": "mitochondria",
}

_HPA_RELIABILITY_MAP: Mapping[str, str] = {
    "enhanced": "hpa_enhanced",
    "supported": "hpa_supported",
    "approved": "hpa_approved",
    "uncertain": "hpa_uncertain",
}

_HPA_RELIABILITY_RANK: Mapping[str, int] = {
    "hpa_enhanced": 4,
    "hpa_supported": 3,
    "hpa_approved": 2,
    "hpa_uncertain": 1,
    "unreported": 0,
}


@dataclass(frozen=True)
class SubcellularAnnotation:
    """Normalized localization annotation from a single reference database."""

    compartments: tuple[str, ...]
    primary: str
    reliability: str


def extract_uniprot_accession(protein_id: object) -> str:
    """Extract an unversioned canonical UniProt accession from ``protein_id`` or return ``''``."""
    raw = str(protein_id or "").strip()
    if not raw or raw.casefold() in {"nan", "none", "<na>"}:
        return ""
    m = _UNIPROT_PIPE_RE.match(raw)
    if m:
        return m.group(1).upper()
    m = _UNIPROT_BARE_RE.match(raw)
    if m:
        return m.group(1).upper()
    return ""


def _strip_ensembl_version(value: object) -> str:
    raw = str(value or "").strip()
    if not raw or raw.casefold() in {"nan", "none", "<na>"}:
        return ""
    return raw.split(".", 1)[0]


def _normalize_compartment_set(
    ordered_compartments: Iterable[str],
) -> tuple[tuple[str, ...], str]:
    """Deduplicate compartments, drop generic ``'er'`` when lumen/membrane exists, pick primary."""
    ordered_unique: list[str] = []
    seen: set[str] = set()
    for comp in ordered_compartments:
        if comp and comp in SUBCELLULAR_LOCALIZATION_SET and comp != "unknown" and comp not in seen:
            seen.add(comp)
            ordered_unique.append(comp)
    if not ordered_unique:
        return ((), "unknown")
    if "er" in seen and ("er_lumen" in seen or "er_membrane" in seen):
        ordered_unique = [c for c in ordered_unique if c != "er"]
    primary = ordered_unique[0]
    return (tuple(sorted(ordered_unique)), primary)


def _classify_uniprot_clause(clause: str, *, has_membrane_topology: bool = False) -> list[str]:
    """Map one cleaned UniProt subcellular-location clause to canonical compartment(s)."""
    low = " ".join(clause.casefold().split())
    if not low:
        return []
    # Skip standalone topology/orientation modifiers without a compartment name.
    if low in {
        "membrane",
        "cytoplasmic side",
        "extracellular side",
        "lumenal side",
        "luminal side",
        "matrix side",
        "intermembrane side",
        "periplasmic side",
    } or any(low.startswith(tok) for tok in _MEMBRANE_TOPOLOGY_TOKENS):
        return []

    hits: list[str] = []
    # Check specific compartments before broad terms so e.g.
    # "Endoplasmic reticulum-Golgi intermediate compartment" or
    # "Cytoplasmic vesicle" map accurately rather than collapsing to cytosol.
    if "endoplasmic reticulum-golgi intermediate compartment" in low or "ergic" in low:
        hits.append("golgi")
        if "membrane" in low or has_membrane_topology:
            hits.append("er_membrane")
        return hits

    if (
        "endoplasmic reticulum" in low
        or "sarcoplasmic reticulum" in low
        or "microsome" in low
        or "microsomal" in low
    ):
        if "lumen" in low:
            hits.append("er_lumen")
        elif "membrane" in low or has_membrane_topology:
            hits.append("er_membrane")
        else:
            hits.append("er")
        return hits

    if "golgi" in low:
        hits.append("golgi")
        return hits

    if "mitochondri" in low:
        hits.append("mitochondria")
        return hits

    if any(
        tok in low
        for tok in (
            "endosome",
            "endosomal",
            "lysosom",
            "autophagosom",
            "phagosom",
            "melanosom",
            "multivesicular body",
            "cytoplasmic vesicle",
            "secretory vesicle",
            "synaptic vesicle",
            "clathrin-coated vesicle",
            "copi-coated vesicle",
            "copii-coated vesicle",
            "exosome",
            "acrosome",
            "vacuole",
            "granule",
        )
    ):
        # Stress granules / P-bodies / ribonucleoprotein granules are cytosolic.
        if "stress granule" in low or "ribonucleoprotein granule" in low:
            hits.append("cytosol")
        else:
            hits.append("endosome_lysosome")
        return hits

    if any(
        tok in low
        for tok in (
            "secreted",
            "extracellular space",
            "extracellular matrix",
            "extracellular region",
            "extracellular exosome",
        )
    ):
        hits.append("secreted")
        return hits

    if any(
        tok in low
        for tok in (
            "cell membrane",
            "plasma membrane",
            "cell junction",
            "tight junction",
            "adherens junction",
            "gap junction",
            "desmosome",
            "focal adhesion",
            "cell projection",
            "synapse",
            "postsynaptic",
            "presynaptic",
            "sarcolemma",
            "microvillus",
            "filopodium",
            "lamellipodium",
            "ruffle",
            "stereocilium",
            "caveola",
            "clathrin-coated pit",
            "cell surface",
            "cell cortex",
            "axon",
            "dendrite",
            "cilium",
            "flagellum",
        )
    ):
        # "Cytoplasm, cytoskeleton, cilium basal body" is cytosolic cytoskeleton.
        if low.startswith("cytoplasm, cytoskeleton") and "basal body" in low:
            hits.append("cytosol")
        else:
            hits.append("plasma_membrane")
        return hits

    if any(
        tok in low
        for tok in (
            "nucleus",
            "nuclear",
            "nucleolus",
            "nucleoplasm",
            "chromosome",
            "chromatin",
            "telomere",
            "centromere",
            "kinetochore",
            "pml body",
            "cajal body",
            "speckle",
        )
    ):
        hits.append("nucleus")
        return hits

    if any(
        tok in low
        for tok in (
            "cytoplasm",
            "cytosol",
            "cytoskeleton",
            "peroxisome",
            "lipid droplet",
            "centrosome",
            "spindle",
            "midbody",
            "sarcoplasm",
            "myofibril",
            "p-body",
            "aggresome",
            "proteasome",
            "ribosome",
        )
    ):
        hits.append("cytosol")
        return hits

    return hits


def parse_uniprot_subcellular_cc(comment: object) -> SubcellularAnnotation | None:
    """Parse a UniProt ``Subcellular location [CC]`` field into canonical compartments."""
    raw = str(comment or "").strip()
    if not raw or raw.casefold() in {"nan", "none", "<na>"}:
        return None
    # Strip Note=... prose before extracting compartments so negative or
    # conditional comments never produce false-positive localizations.
    cleaned = _UNIPROT_NOTE_RE.sub("", raw)
    cleaned = _UNIPROT_PREFIX_RE.sub("", cleaned)
    cleaned = _UNIPROT_ISOFORM_RE.sub("", cleaned)
    cleaned = _UNIPROT_ECO_RE.sub("", cleaned)

    ordered: list[str] = []
    for sentence in cleaned.split("."):
        clauses = [c.strip() for c in sentence.split(";") if c.strip()]
        if not clauses:
            continue
        has_mem_topo = any(
            any(tok in c.casefold() for tok in _MEMBRANE_TOPOLOGY_TOKENS) for c in clauses[1:]
        )
        for clause in clauses:
            ordered.extend(_classify_uniprot_clause(clause, has_membrane_topology=has_mem_topo))

    comps, primary = _normalize_compartment_set(ordered)
    if not comps:
        return None
    return SubcellularAnnotation(
        compartments=comps,
        primary=primary,
        reliability="curated_swissprot",
    )


def _open_tsv_table(path: Path) -> pd.DataFrame:
    """Read a plain ``.tsv``, ``.tsv.gz``, or ``.tsv.zip`` reference table as strings."""
    suffixes = [s.lower() for s in path.suffixes]
    if suffixes and suffixes[-1] == ".zip":
        with zipfile.ZipFile(path) as zf:
            members = [n for n in zf.namelist() if not n.endswith("/") and not n.startswith("__")]
            if not members:
                raise ValueError(f"Empty zip archive: {path}")
            with zf.open(members[0]) as fh:
                return pd.read_csv(fh, sep="\t", dtype=str, keep_default_na=False)
    if suffixes and suffixes[-1] == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return pd.read_csv(fh, sep="\t", dtype=str, keep_default_na=False)
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)


@dataclass(frozen=True)
class HpaSubcellularLookup:
    """Indexed Human Protein Atlas subcellular location lookup."""

    by_gene_id: dict[str, SubcellularAnnotation]
    by_gene_name: dict[str, SubcellularAnnotation]


@dataclass(frozen=True)
class UniProtSubcellularLookup:
    """Indexed UniProtKB/Swiss-Prot subcellular location lookup."""

    by_accession: dict[str, SubcellularAnnotation]
    by_transcript_id: dict[str, SubcellularAnnotation]
    by_gene_id: dict[str, SubcellularAnnotation]
    by_gene_name: dict[str, SubcellularAnnotation]


def _parse_hpa_terms(raw: str) -> list[str]:
    out: list[str] = []
    for tok in str(raw or "").split(";"):
        key = tok.strip().casefold()
        if not key:
            continue
        mapped = HPA_TERM_TO_COMPARTMENT.get(key)
        if mapped:
            out.append(mapped)
    return out


def load_hpa_subcellular_lookup(path: str | Path) -> HpaSubcellularLookup:
    """Load and index Human Protein Atlas ``subcellular_location.tsv[.zip]``."""
    df = _open_tsv_table(Path(path))
    by_gene_id: dict[str, SubcellularAnnotation] = {}
    gene_name_candidates: dict[str, list[SubcellularAnnotation]] = {}

    # Use column-index access directly so spaces in HPA headers work reliably.
    cols = {c.strip(): idx for idx, c in enumerate(df.columns)}
    gene_idx = cols.get("Gene")
    name_idx = cols.get("Gene name")
    rel_idx = cols.get("Reliability")
    main_idx = cols.get("Main location")
    add_idx = cols.get("Additional location")
    ext_idx = cols.get("Extracellular location")
    if gene_idx is None:
        raise ValueError(
            f"HPA subcellular table missing required 'Gene' column: {list(df.columns)}"
        )

    for tup in df.itertuples(index=False, name=None):
        gid = _strip_ensembl_version(tup[gene_idx])
        gname = str(tup[name_idx]).strip() if name_idx is not None else ""
        rel_raw = str(tup[rel_idx]).strip().casefold() if rel_idx is not None else ""
        rel = _HPA_RELIABILITY_MAP.get(rel_raw, "hpa_uncertain")

        ordered: list[str] = []
        if main_idx is not None:
            ordered.extend(_parse_hpa_terms(tup[main_idx]))
        if ext_idx is not None:
            ordered.extend(_parse_hpa_terms(tup[ext_idx]))
        if add_idx is not None:
            ordered.extend(_parse_hpa_terms(tup[add_idx]))

        comps, primary = _normalize_compartment_set(ordered)
        if not comps:
            continue
        ann = SubcellularAnnotation(compartments=comps, primary=primary, reliability=rel)
        if gid:
            prev = by_gene_id.get(gid)
            if prev is None or _HPA_RELIABILITY_RANK.get(rel, 0) > _HPA_RELIABILITY_RANK.get(
                prev.reliability, 0
            ):
                by_gene_id[gid] = ann
        if gname:
            gene_name_candidates.setdefault(gname.upper(), []).append(ann)

    # Keep only unambiguous 1:1 gene_name -> annotation fallback entries.
    by_gene_name = {sym: anns[0] for sym, anns in gene_name_candidates.items() if len(anns) == 1}
    return HpaSubcellularLookup(by_gene_id=by_gene_id, by_gene_name=by_gene_name)


def load_uniprot_subcellular_lookup(path: str | Path) -> UniProtSubcellularLookup:
    """Load and index a UniProtKB TSV/TSV.GZ subcellular location export.

    Accepts tables with ``Entry`` (or ``accession``), ``Subcellular location [CC]``
    (or ``cc_subcellular_location``), and optional ``Gene Names (primary)`` and
    ``Ensembl`` columns.
    """
    df = _open_tsv_table(Path(path))
    col_map = {c.strip().casefold(): idx for idx, c in enumerate(df.columns)}
    acc_idx = col_map.get("entry")
    if acc_idx is None:
        acc_idx = col_map.get("accession")
    cc_idx = col_map.get("subcellular location [cc]")
    if cc_idx is None:
        cc_idx = col_map.get("cc_subcellular_location")
    if acc_idx is None or cc_idx is None:
        raise ValueError(
            "UniProt subcellular table missing required Entry/Subcellular location [CC] columns: "
            f"{list(df.columns)}"
        )
    gene_idx = col_map.get("gene names (primary)")
    if gene_idx is None:
        gene_idx = col_map.get("gene_primary")
    ens_idx = col_map.get("ensembl")
    if ens_idx is None:
        ens_idx = col_map.get("xref_ensembl")

    by_accession: dict[str, SubcellularAnnotation] = {}
    tx_candidates: dict[str, set[SubcellularAnnotation]] = {}
    gene_id_candidates: dict[str, set[SubcellularAnnotation]] = {}
    gene_name_candidates: dict[str, set[SubcellularAnnotation]] = {}

    for tup in df.itertuples(index=False, name=None):
        acc = str(tup[acc_idx]).strip().upper()
        if not acc:
            continue
        ann = parse_uniprot_subcellular_cc(tup[cc_idx])
        if ann is None:
            continue
        by_accession[acc] = ann
        if ens_idx is not None:
            ens_raw = str(tup[ens_idx] or "")
            for tid in _ENST_RE.findall(ens_raw):
                tx_candidates.setdefault(tid, set()).add(ann)
            for gid in _ENSG_RE.findall(ens_raw):
                gene_id_candidates.setdefault(gid, set()).add(ann)
        if gene_idx is not None:
            sym = str(tup[gene_idx] or "").strip().split(";")[0].strip().upper()
            if sym:
                gene_name_candidates.setdefault(sym, set()).add(ann)

    by_transcript_id = {
        tid: next(iter(anns)) for tid, anns in tx_candidates.items() if len(anns) == 1
    }
    by_gene_id = {
        gid: next(iter(anns)) for gid, anns in gene_id_candidates.items() if len(anns) == 1
    }
    by_gene_name = {
        sym: next(iter(anns)) for sym, anns in gene_name_candidates.items() if len(anns) == 1
    }
    return UniProtSubcellularLookup(
        by_accession=by_accession,
        by_transcript_id=by_transcript_id,
        by_gene_id=by_gene_id,
        by_gene_name=by_gene_name,
    )


def _merge_annotations(
    uniprot_ann: SubcellularAnnotation | None,
    hpa_ann: SubcellularAnnotation | None,
) -> tuple[str, str, str, str]:
    """Combine UniProt and HPA annotations into canonical output columns."""
    if uniprot_ann is None and hpa_ann is None:
        return ("unknown", "unknown", "unreported", "unreported")
    if uniprot_ann is not None and hpa_ann is None:
        return (
            ";".join(uniprot_ann.compartments),
            uniprot_ann.primary,
            "uniprot",
            uniprot_ann.reliability,
        )
    if uniprot_ann is None and hpa_ann is not None:
        return (
            ";".join(hpa_ann.compartments),
            hpa_ann.primary,
            "hpa",
            hpa_ann.reliability,
        )
    assert uniprot_ann is not None and hpa_ann is not None
    # Preserve UniProt primary first, followed by UniProt secondary and HPA compartments;
    # drop generic "er" whenever UniProt resolved er_lumen or er_membrane.
    ordered = [
        uniprot_ann.primary,
        *uniprot_ann.compartments,
        hpa_ann.primary,
        *hpa_ann.compartments,
    ]
    comps, primary = _normalize_compartment_set(ordered)
    return (";".join(comps), primary, "uniprot+hpa", "curated_swissprot")


def _extract_protein_gene_context(
    peptide_mappings: pd.DataFrame | str | Path | None,
) -> dict[tuple[str, str], tuple[str, str, str]]:
    """Build ``(proteome_id, protein_id) -> (gene_id, gene_name, transcript_id)`` lookup."""
    if peptide_mappings is None:
        return {}
    if isinstance(peptide_mappings, (str, Path)):
        import pyarrow.parquet as pq

        mp_path = Path(peptide_mappings)
        if not mp_path.exists():
            return {}
        avail = set(pq.read_schema(mp_path).names)
        prot_col = (
            "proteome_id"
            if "proteome_id" in avail
            else ("proteome" if "proteome" in avail else None)
        )
        if prot_col is None or "protein_id" not in avail:
            return {}
        read_cols = [
            c
            for c in (prot_col, "protein_id", "gene_id", "gene_name", "transcript_id")
            if c in avail
        ]
        mp = pd.read_parquet(mp_path, columns=read_cols)
    else:
        mp = peptide_mappings
        prot_col = (
            "proteome_id"
            if "proteome_id" in mp.columns
            else ("proteome" if "proteome" in mp.columns else None)
        )
        if prot_col is None or "protein_id" not in mp.columns:
            return {}

    if mp.empty:
        return {}

    dedup = mp.drop_duplicates(subset=[prot_col, "protein_id"])
    prots = dedup[prot_col].astype("string").fillna("").str.strip().tolist()
    pids = dedup["protein_id"].astype("string").fillna("").str.strip().tolist()
    gids = (
        dedup["gene_id"].astype("string").fillna("").str.strip().tolist()
        if "gene_id" in dedup.columns
        else [""] * len(dedup)
    )
    gnames = (
        dedup["gene_name"].astype("string").fillna("").str.strip().tolist()
        if "gene_name" in dedup.columns
        else [""] * len(dedup)
    )
    tids = (
        dedup["transcript_id"].astype("string").fillna("").str.strip().tolist()
        if "transcript_id" in dedup.columns
        else [""] * len(dedup)
    )
    return {
        (p, pid): (_strip_ensembl_version(gid), gn, _strip_ensembl_version(tid))
        for p, pid, gid, gn, tid in zip(prots, pids, gids, gnames, tids, strict=False)
        if p and pid
    }


def annotate_host_protein_subcellular_localization(
    host_proteins_df: pd.DataFrame,
    *,
    peptide_mappings: pd.DataFrame | str | Path | None = None,
    hpa_path: str | Path | None = None,
    uniprot_path: str | Path | None = None,
    hpa_lookup: HpaSubcellularLookup | None = None,
    uniprot_lookup: UniProtSubcellularLookup | None = None,
) -> pd.DataFrame:
    """Attach canonical source-protein subcellular localization columns (#1617).

    Keys annotations onto ``host_protein_sequences.parquet`` by
    ``(proteome_id, protein_id)``, preserving ``gene_id`` and ``gene_name``
    from ``peptide_mappings`` when available.

    Matching rules (strictly avoiding cross-species symbol collisions):

    1. **UniProt**: exact UniProt accession parsed from ``protein_id``
       (``sp|ACC|...`` / ``tr|ACC|...`` / bare accession, any species), else
       for ``Homo sapiens`` exact unversioned ``transcript_id`` (``ENST``),
       exact unversioned ``gene_id`` (``ENSG``), or unambiguous 1:1 HGNC
       ``gene_name``.
    2. **HPA**: ``Homo sapiens`` only — exact unversioned ``gene_id``
       (``ENSG``), else unambiguous 1:1 HGNC ``gene_name``.

    Proteins with no match receive ``subcellular_localization="unknown"``,
    ``primary_subcellular_localization="unknown"``,
    ``subcellular_localization_source="unreported"``, and
    ``subcellular_localization_reliability="unreported"``.
    """
    out = host_proteins_df.copy()
    n_rows = len(out)
    if n_rows == 0:
        for col in ("gene_id", "gene_name", *SUBCELLULAR_LOCALIZATION_COLUMNS):
            if col not in out.columns:
                out[col] = pd.Series([], dtype="string")
        return out

    resolved_hpa = hpa_lookup
    if resolved_hpa is None and hpa_path is not None and Path(hpa_path).exists():
        resolved_hpa = load_hpa_subcellular_lookup(hpa_path)

    resolved_up = uniprot_lookup
    if resolved_up is None and uniprot_path is not None and Path(uniprot_path).exists():
        resolved_up = load_uniprot_subcellular_lookup(uniprot_path)

    ctx_map = _extract_protein_gene_context(peptide_mappings)

    prots = (
        out["proteome_id"].astype("string").fillna("").str.strip().tolist()
        if "proteome_id" in out.columns
        else [""] * n_rows
    )
    pids = (
        out["protein_id"].astype("string").fillna("").str.strip().tolist()
        if "protein_id" in out.columns
        else [""] * n_rows
    )
    existing_gids = (
        out["gene_id"].astype("string").fillna("").str.strip().tolist()
        if "gene_id" in out.columns
        else [""] * n_rows
    )
    existing_gnames = (
        out["gene_name"].astype("string").fillna("").str.strip().tolist()
        if "gene_name" in out.columns
        else [""] * n_rows
    )
    existing_tids = (
        out["transcript_id"].astype("string").fillna("").str.strip().tolist()
        if "transcript_id" in out.columns
        else [""] * n_rows
    )

    out_gids: list[str] = []
    out_gnames: list[str] = []
    out_loc: list[str] = []
    out_primary: list[str] = []
    out_source: list[str] = []
    out_rel: list[str] = []

    for prot, pid, egid, egname, etid in zip(
        prots, pids, existing_gids, existing_gnames, existing_tids, strict=False
    ):
        ctx = ctx_map.get((prot, pid))
        gid = _strip_ensembl_version(egid) or (ctx[0] if ctx else "")
        gname = egname or (ctx[1] if ctx else "")
        tid = _strip_ensembl_version(etid) or (ctx[2] if ctx else "")
        out_gids.append(gid)
        out_gnames.append(gname)

        is_human = prot.casefold() in {"homo sapiens", "human"}
        up_ann: SubcellularAnnotation | None = None
        if resolved_up is not None:
            acc = extract_uniprot_accession(pid)
            if acc:
                up_ann = resolved_up.by_accession.get(acc)
            if up_ann is None and is_human:
                if tid:
                    up_ann = resolved_up.by_transcript_id.get(tid)
                if up_ann is None and gid:
                    up_ann = resolved_up.by_gene_id.get(gid)
                if up_ann is None and gname:
                    up_ann = resolved_up.by_gene_name.get(gname.upper())

        hpa_ann: SubcellularAnnotation | None = None
        if resolved_hpa is not None and is_human:
            if gid:
                hpa_ann = resolved_hpa.by_gene_id.get(gid)
            if hpa_ann is None and gname:
                hpa_ann = resolved_hpa.by_gene_name.get(gname.upper())

        loc, primary, source, rel = _merge_annotations(up_ann, hpa_ann)
        out_loc.append(loc)
        out_primary.append(primary)
        out_source.append(source)
        out_rel.append(rel)

    out["gene_id"] = pd.Series(out_gids, index=out.index, dtype="string")
    out["gene_name"] = pd.Series(out_gnames, index=out.index, dtype="string")
    out["subcellular_localization"] = pd.Series(out_loc, index=out.index, dtype="string")
    out["primary_subcellular_localization"] = pd.Series(
        out_primary, index=out.index, dtype="string"
    )
    out["subcellular_localization_source"] = pd.Series(out_source, index=out.index, dtype="string")
    out["subcellular_localization_reliability"] = pd.Series(
        out_rel, index=out.index, dtype="string"
    )
    return out


__all__ = [
    "HPA_TERM_TO_COMPARTMENT",
    "SUBCELLULAR_LOCALIZATION_COLUMNS",
    "SUBCELLULAR_LOCALIZATION_RELIABILITIES",
    "SUBCELLULAR_LOCALIZATION_SET",
    "SUBCELLULAR_LOCALIZATION_SOURCES",
    "SUBCELLULAR_LOCALIZATION_SOURCE_SET",
    "SUBCELLULAR_LOCALIZATION_VALUES",
    "HpaSubcellularLookup",
    "SubcellularAnnotation",
    "UniProtSubcellularLookup",
    "annotate_host_protein_subcellular_localization",
    "extract_uniprot_accession",
    "load_hpa_subcellular_lookup",
    "load_uniprot_subcellular_lookup",
    "parse_uniprot_subcellular_cc",
]
