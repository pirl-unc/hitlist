"""Curated reference MHC genotype registry and condition-level resolver (#943, #944, #947).

Resolves mono- and multi-allele condition-level ``mhc_allele_set`` bags from:
1. Reported exact single-allele restriction (respecting experimental vs predicted evidence),
2. ``host_mhc_types`` / ``Host | MHC Present``,
3. Curated cell-line genotypes (:file:`hitlist/data/reference_mhc_genotypes.yaml`),
4. Curated inbred and HLA-transgenic animal strain haplotypes.

Experimental single-allele restriction is always kept separate from predicted
restriction (e.g. ``MHC binding prediction``) and from condition-level multi-allele
host genotypes.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import mhcgnomes
import numpy as np
import pandas as pd
from mhcgnomes import Allele, Class2Locus, Gene, MhcClass, Pair, Serotype

from .cell_name_parser import parse_cell_name
from .curation_yaml import load_curation_yaml

REGISTRY_PATH = Path(__file__).resolve().parent / "data" / "reference_mhc_genotypes.yaml"

EXPERIMENTAL_RESTRICTION_EVIDENCE_CODES = frozenset(
    {
        "Single allele present",
        "T cell assay -Mismatched MHC molecules",
        "T cell assay -Single MHC type present",
        "MHC binding assay",
        "X-ray crystallography",
        "3D structure",
        "T cell assay -MHC mutant",
        "T cell assay -Blocking antibody",
    }
)

PREDICTED_RESTRICTION_EVIDENCE_CODES = frozenset(
    {
        "MHC binding prediction",
        "MHC binding prediction -NetMHC",
        "MHC binding prediction -NetMHCpan",
        "MHC binding prediction -IEDB",
        "Statistically inferred by motif or alleles present",
    }
)

_HOST_SPECIES_PREFIXES: tuple[tuple[str, str], ...] = (
    ("homo sapiens", "Homo sapiens"),
    ("human", "Homo sapiens"),
    ("mus musculus", "Mus musculus"),
    ("mouse", "Mus musculus"),
    ("rattus norvegicus", "Rattus norvegicus"),
    ("rattus", "Rattus sp."),
    ("rat", "Rattus norvegicus"),
    ("macaca mulatta", "Macaca mulatta"),
    ("rhesus", "Macaca mulatta"),
    ("macaca fascicularis", "Macaca fascicularis"),
    ("pan troglodytes", "Pan troglodytes"),
    ("chimpanzee", "Pan troglodytes"),
    ("bos taurus", "Bos taurus"),
    ("bos ", "Bos sp."),
    ("bovine", "Bos taurus"),
    ("cattle", "Bos taurus"),
    ("sus scrofa", "Sus scrofa"),
    ("sus ", "Sus sp."),
    ("pig", "Sus scrofa"),
    ("canis lupus", "Canis lupus familiaris"),
    ("canis ", "Canis sp."),
    ("dog", "Canis lupus familiaris"),
    ("equus caballus", "Equus caballus"),
    ("horse", "Equus caballus"),
    ("gallus gallus", "Gallus gallus"),
    ("chicken", "Gallus gallus"),
    ("sarcophilus harrisii", "Sarcophilus harrisii"),
    ("tasmanian devil", "Sarcophilus harrisii"),
    ("oryctolagus cuniculus", "Oryctolagus cuniculus"),
    ("rabbit", "Oryctolagus cuniculus"),
    ("cavia porcellus", "Cavia porcellus"),
    ("guinea pig", "Cavia porcellus"),
)

_CLASS_SPLIT_RE = re.compile(r"[;,|\n]+")
_WHITESPACE_RE = re.compile(r"\s+")
_HLA_TG_RE = re.compile(r"(HLA-[A-Z0-9]+\*\d{2,3}:\d{2,3}|HLA-[A-Z0-9]+\d+)", re.IGNORECASE)


@dataclass(frozen=True)
class NormalizedMhcToken:
    """Canonical ``mhcgnomes`` normalization of a single MHC token."""

    raw: str
    canonical: str | None
    is_exact_molecule: bool
    mhc_species: str | None
    mhc_class: str | None


@dataclass(frozen=True)
class ClassIIPairingGap:
    """A reported beta chain whose specific alpha partner is not established.

    The alpha calls are line- and locus-specific evidence only. They are
    unphased, even if a single chain is listed.
    """

    beta_chain: str
    required_alpha_locus: str
    unphased_alpha_chains: tuple[str, ...]
    evidence_reference: str


@dataclass(frozen=True)
class GenotypeMatch:
    """Curated genotype match for a canonical cell line or animal strain."""

    name: str
    kind: str  # "cell_line" | "inbred_strain" | "transgenic_strain"
    alleles: tuple[str, ...]
    mhc_species: str
    host_species: str
    evidence_reference: str
    mhc_null_class_i: bool = False
    mhc_null_class_ii: bool = False
    low_endogenous_class_i: bool = False
    endogenous_mhc_ko: bool = False
    cvcl: str = ""
    typing_method: str = ""
    typing_confidence: str = ""
    unpaired_class_ii_alleles: tuple[str, ...] = ()
    monoallelic_host_classes: tuple[str, ...] = ()
    monoallelic_panel_alleles: tuple[str, ...] = ()
    unresolved_alleles: tuple[str, ...] = ()
    class_ii_pairing_gaps: tuple[ClassIIPairingGap, ...] = ()

    @property
    def paired_alleles(self) -> tuple[str, ...]:
        """Selected molecules excluding DP and DQ chains without a confirmed partner."""
        return tuple(a for a in self.alleles if a not in self.unpaired_class_ii_alleles)

    @property
    def reported_alleles(self) -> tuple[str, ...]:
        """Return the selected alleles including disputed calls for evidence review."""
        if not self.unresolved_alleles:
            return self.alleles
        return tuple(sorted((*self.alleles, *self.unresolved_alleles)))


@dataclass(frozen=True)
class EngineeredCellLineMatch:
    """Structured parse of a native or allele-engineered cell-line label (#1859).

    Distinguishes the underlying host cell line (including MHC-null or
    low-endogenous hosts such as ``C1R``, ``721.221``, ``K562``, and
    ``Expi293F``) from transduced/introduced alleles (e.g. ``C1R.A*02:01``).
    """

    raw_name: str
    host_name: str
    host_match: GenotypeMatch
    introduced_alleles: tuple[str, ...]
    endogenous_alleles: tuple[str, ...]
    effective_alleles: tuple[str, ...]
    is_engineered: bool


@dataclass(frozen=True)
class ResolvedMhcGenotype:
    """Unified condition-level MHC genotype and restriction provenance."""

    mhc_allele_set: str
    mhc_allele_set_size: int
    mhc_typing_resolution: str
    mhc_allele_set_provenance: str
    mhc_species: str
    host_species: str
    is_chimeric_mhc_host: bool
    experimental_mhc_allele: str | None
    is_predicted_restriction: bool

    @property
    def mhc_allele_cardinality(self) -> str:
        """Backward-compatible alias for :attr:`mhc_typing_resolution` (#1055)."""
        return self.mhc_typing_resolution


def _normalize_class_hint(mhc_class: str | None) -> str | None:
    if not mhc_class:
        return None
    text = str(mhc_class).strip().upper()
    if text in {"I", "CLASS I", "MHC I", "MHC CLASS I", "HLA CLASS I", "1"}:
        return "I"
    if text in {"II", "CLASS II", "MHC II", "MHC CLASS II", "HLA CLASS II", "2"}:
        return "II"
    if text in {"I+II", "I/II", "BOTH"}:
        return "I+II"
    if "NON-CLASS" in text or "NONCLASS" in text:
        return "non-classical"
    return None


def _mhc_class_from_parsed(parsed) -> str | None:
    mhc_class = getattr(parsed, "mhc_class", None)
    if not mhc_class:
        return None
    text = str(mhc_class).strip()
    if text in {"I", "Ia"}:
        return "I"
    if text in {"II", "IIa"}:
        return "II"
    if text in {"Ib", "Ic", "Id", "non-classical"}:
        return "non-classical"
    return text


def _allele_is_exact_molecule(allele: Allele) -> bool:
    """Return True when ``allele`` names a single sequence-resolved MHC molecule.

    Uses ``mhcgnomes``' species haplotype roster and ``get_known_allele`` table
    (matching :func:`hitlist.curation._names_one_molecule`), so typos such as
    ``H2-K*nonsense`` are rejected while canonical two-field alleles
    (``HLA-A*02:01``, ``Mamu-A1*001:01``, ``DLA-88*501:01``, ``BoLA-2*026:01``)
    and single-field haplotype-designated rodent alleles (``H2-Kb``, ``H2-Db``,
    ``H2-IAb``, ``RT1-Al``) resolve as exact molecules.
    """
    fields = getattr(allele, "allele_fields", ()) or ()
    if len(fields) != 1:
        return len(fields) >= 2
    field = str(fields[0])
    species = getattr(allele, "species", None)
    if species is None:
        return False
    if field in getattr(species, "haplotypes", ()):
        return True
    gene = getattr(allele, "gene", None)
    gene_name = getattr(gene, "name", "") if gene is not None else ""
    return bool(
        not field.isdigit() and gene_name and species.get_known_allele(gene_name, field) is not None
    )


def _canonical_allele_string(parsed) -> str:
    """Return canonical ``mhcgnomes`` representation (preferring ``H2-Kb`` over ``H2-K*b``)."""
    if isinstance(parsed, Allele):
        species_prefix = getattr(getattr(parsed, "species", None), "mhc_prefix", "") or ""
        fields = getattr(parsed, "allele_fields", ()) or ()
        if (
            species_prefix in {"H2", "RT1"}
            and len(fields) == 1
            and any(c.isalpha() for c in fields[0])
        ):
            return f"{species_prefix}-{parsed.gene_name}{fields[0]}"
        return parsed.to_string()
    if isinstance(parsed, Pair):
        species_prefix = getattr(getattr(parsed, "species", None), "mhc_prefix", "") or ""
        if species_prefix == "H2":
            alpha_fields = getattr(parsed.alpha, "allele_fields", ()) or ()
            beta_fields = getattr(parsed.beta, "allele_fields", ()) or ()
            if len(alpha_fields) == 1 and len(beta_fields) == 1:
                if (
                    parsed.alpha.gene_name == "AA"
                    and parsed.beta.gene_name == "AB"
                    and alpha_fields[0] == "d"
                    and beta_fields[0] == "g7"
                ):
                    return "H2-IAg7"
                if alpha_fields[0] == beta_fields[0]:
                    if parsed.alpha.gene_name == "AA" and parsed.beta.gene_name == "AB":
                        return f"H2-IA{alpha_fields[0]}"
                    if parsed.alpha.gene_name == "EA" and parsed.beta.gene_name == "EB":
                        return f"H2-IE{alpha_fields[0]}"
        return parsed.to_string()
    return parsed.to_string()


@cache
def normalize_mhc_token(raw: str) -> NormalizedMhcToken:
    """Parse and canonicalize a single MHC string via ``mhcgnomes``."""
    text = (raw or "").strip()
    if not text:
        return NormalizedMhcToken(
            raw=text, canonical=None, is_exact_molecule=False, mhc_species=None, mhc_class=None
        )
    parsed = mhcgnomes.parse(text, raise_on_error=False)
    if parsed is None:
        return NormalizedMhcToken(
            raw=text, canonical=None, is_exact_molecule=False, mhc_species=None, mhc_class=None
        )
    species_obj = getattr(parsed, "species", None)
    species_name = getattr(species_obj, "name", None) if species_obj is not None else None
    mhc_class = _mhc_class_from_parsed(parsed)
    if isinstance(parsed, Allele):
        exact = _allele_is_exact_molecule(parsed)
        return NormalizedMhcToken(
            raw=text,
            canonical=_canonical_allele_string(parsed) if exact else parsed.to_string(),
            is_exact_molecule=exact,
            mhc_species=species_name,
            mhc_class=mhc_class,
        )
    if isinstance(parsed, Pair):
        alpha_ok = isinstance(parsed.alpha, Allele) and _allele_is_exact_molecule(parsed.alpha)
        beta_ok = isinstance(parsed.beta, Allele) and _allele_is_exact_molecule(parsed.beta)
        exact = alpha_ok and beta_ok
        return NormalizedMhcToken(
            raw=text,
            canonical=_canonical_allele_string(parsed) if exact else parsed.to_string(),
            is_exact_molecule=exact,
            mhc_species=species_name,
            mhc_class=mhc_class,
        )
    if isinstance(parsed, MhcClass):
        return NormalizedMhcToken(
            raw=text,
            canonical=None,
            is_exact_molecule=False,
            mhc_species=species_name,
            mhc_class=mhc_class,
        )
    return NormalizedMhcToken(
        raw=text,
        canonical=None,
        is_exact_molecule=False,
        mhc_species=species_name,
        mhc_class=mhc_class,
    )


def infer_host_species(host_name: str | None) -> str:
    """Normalize a free-text IEDB/CEDAR host string into a canonical species name."""
    if not host_name:
        return ""
    lowered = str(host_name).strip().casefold()
    if not lowered:
        return ""
    for prefix, canonical in _HOST_SPECIES_PREFIXES:
        if prefix in lowered:
            return canonical
    return ""


def parse_mhc_allele_list(
    raw: str | None,
    *,
    mhc_class_hint: str | None = None,
) -> tuple[str, ...]:
    """Parse a delimited MHC list (e.g. ``host_mhc_types`` or ``Host | MHC Present``).

    Returns sorted, deduplicated canonical exact alleles, optionally filtered to
    ``mhc_class_hint`` (``"I"`` or ``"II"``).
    """
    if not raw:
        return ()
    text = str(raw).strip()
    if not text:
        return ()
    hint = _normalize_class_hint(mhc_class_hint)
    # Split on delimiters first; if a chunk has multiple space-separated alleles
    # like "HLA-A*02:01 HLA-B*07:02", split those too while keeping pairs intact.
    raw_tokens: list[str] = []
    for chunk in _CLASS_SPLIT_RE.split(text):
        chunk = chunk.strip()
        if not chunk:
            continue
        if normalize_mhc_token(chunk).is_exact_molecule:
            raw_tokens.append(chunk)
            continue
        for sub in _WHITESPACE_RE.split(chunk):
            sub = sub.strip()
            if sub:
                raw_tokens.append(sub)

    alleles: set[str] = set()
    for token in raw_tokens:
        norm = normalize_mhc_token(token)
        if not norm.is_exact_molecule or not norm.canonical:
            continue
        if hint in {"I", "II"} and norm.mhc_class in {"I", "II"} and norm.mhc_class != hint:
            continue
        alleles.add(norm.canonical)
    return tuple(sorted(alleles))


def _unphased_typing(name: str, entry: dict) -> dict[str, ClassIIPairingGap]:
    """Index unphased locus evidence by an existing standalone beta call."""
    evidence: dict[str, ClassIIPairingGap] = {}
    reviews = entry.get("unphased_class_ii_typing", [])
    if not isinstance(reviews, list) or not all(isinstance(r, dict) for r in reviews):
        raise ValueError(f"{name}: expected a list of unphased typing records")
    for review in reviews:
        betas = review.get("beta_chains")
        alphas = review.get("alpha_chains")
        ref = review.get("evidence_reference")
        if not (
            isinstance(betas, list)
            and betas
            and isinstance(alphas, list)
            and alphas
            and all(isinstance(a, str) for a in alphas)
            and len(set(alphas)) == len(alphas)
            and isinstance(ref, str)
            and ref.strip()
        ):
            raise ValueError(f"{name}: incomplete unphased Class II typing")
        for beta in betas:
            if (
                not isinstance(beta, str)
                or beta not in entry.get("class_ii_alleles", ())
                or beta in evidence
                or not re.fullmatch(r"HLA-D[PQ]B1\*\d+:\d+", beta)
            ):
                raise ValueError(f"{name}: invalid or duplicate unpaired beta chain {beta}")
            locus = beta.split("*")[0].replace("B1", "A1")
            if any(not re.fullmatch(rf"{locus}\*\d+:\d+", a) for a in alphas):
                raise ValueError(f"{name}: expected standalone {locus} calls for {beta}")
            evidence[beta] = ClassIIPairingGap(beta, locus, tuple(alphas), ref)
    return evidence


def _pairing_gaps(
    name: str, entry: dict, unpaired: tuple[str, ...]
) -> tuple[ClassIIPairingGap, ...]:
    evidence = _unphased_typing(name, entry)
    return tuple(
        evidence.get(beta)
        or ClassIIPairingGap(
            beta,
            beta.split("*")[0].replace("B1", "A1"),
            (),
            str(entry.get("evidence_reference", "")),
        )
        for beta in unpaired
    )


@cache
def load_reference_mhc_genotypes(registry_path: Path | None = None) -> dict:
    """Load and validate :file:`hitlist/data/reference_mhc_genotypes.yaml`."""
    data = load_curation_yaml(registry_path or REGISTRY_PATH)
    if not isinstance(data, dict) or "cell_lines" not in data or "strains" not in data:
        raise ValueError("reference_mhc_genotypes.yaml must define 'cell_lines' and 'strains'")
    for name, entry in data["cell_lines"].items():
        _unphased_typing(name, entry)
        if "unresolved_alleles" not in entry:
            continue
        disputed = entry["unresolved_alleles"]
        reported = [*(entry.get("class_i_alleles") or ()), *(entry.get("class_ii_alleles") or ())]
        if (
            not isinstance(disputed, list)
            or any(not isinstance(a, str) or a not in reported for a in disputed)
            or len(disputed) != len(set(disputed))
        ):
            raise ValueError(
                f"{name}: unresolved_alleles must be a list of unique reported alleles"
            )
    return data


@cache
def _cell_line_index(
    registry_path: Path | None = None,
) -> tuple[dict[str, tuple[str, dict]], dict[str, tuple[str, dict]]]:
    data = load_reference_mhc_genotypes(registry_path)
    exact_index: dict[str, tuple[str, dict]] = {}
    compact_hits: dict[str, list[tuple[str, dict]]] = {}
    for raw_canonical, entry in data["cell_lines"].items():
        canonical = str(raw_canonical)
        keys = [canonical, *(entry.get("synonyms") or ())]
        seen_compact: set[str] = set()
        for alias in keys:
            key = str(alias).strip().casefold()
            if not key:
                continue
            exact_index[key] = (canonical, entry)
            compact = re.sub(r"[^a-z0-9]+", "", key)
            if len(compact) >= 3 and compact not in seen_compact:
                seen_compact.add(compact)
                compact_hits.setdefault(compact, []).append((canonical, entry))
    compact_unique = {k: v[0] for k, v in compact_hits.items() if len(v) == 1}
    return exact_index, compact_unique


@cache
def _strain_index(registry_path: Path | None = None) -> tuple[tuple[str, str, dict], ...]:
    data = load_reference_mhc_genotypes(registry_path)
    pairs: list[tuple[str, str, dict]] = []
    for canonical, entry in data["strains"].items():
        for alias in (canonical, *(entry.get("synonyms") or ())):
            key = str(alias).strip().casefold()
            if key:
                pairs.append((key, canonical, entry))
    # Match longest/most-specific strain synonym first (e.g. HHD before C57BL/6).
    pairs.sort(key=lambda item: len(item[0]), reverse=True)
    return tuple(pairs)


def is_unpaired_class_ii_beta(allele: str) -> bool:
    """Return True when ``allele`` is a polymorphic-alpha Class II beta chain without its alpha partner.

    Human ``HLA-DQ`` and ``HLA-DP`` heterodimers are polymorphic on both alpha
    (``DQA1``/``DPA1``) and beta (``DQB1``/``DPB1``) chains, so downstream Class II
    predictors require paired ``DQA1/DQB1`` and ``DPA1/DPB1`` strings. Human
    ``HLA-DRB*`` alleles pair with monomorphic ``HLA-DRA*01:01`` and are already
    complete (#1859).
    """
    text = str(allele or "").strip()
    if not text or "/" in text:
        return False
    parsed = mhcgnomes.parse(text, raise_on_error=False)
    if isinstance(parsed, Allele):
        species_prefix = getattr(getattr(parsed, "species", None), "mhc_prefix", "") or ""
        return species_prefix == "HLA" and parsed.gene_name in {"DQB1", "DPB1"}
    return bool(re.match(r"^(?:HLA-)?(?:DQB1|DPB1)\*", text, re.IGNORECASE))


def split_paired_and_unpaired_alleles(
    alleles: tuple[str, ...] | list[str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Split canonical alleles into ``(complete_alleles, unpaired_class_ii_beta_alleles)`` (#1859)."""
    complete: list[str] = []
    unpaired: list[str] = []
    for allele in alleles:
        if is_unpaired_class_ii_beta(allele):
            unpaired.append(allele)
        else:
            complete.append(allele)
    return tuple(complete), tuple(unpaired)


def _select_panel_alleles(entry: dict, mhc_class: str | None) -> tuple[str, ...]:
    hint = _normalize_class_hint(mhc_class)
    raw = entry.get("monoallelic_panel_alleles") or ()
    out: list[str] = []
    for a in raw:
        norm = normalize_mhc_token(str(a))
        canon = norm.canonical or str(a).strip()
        if not canon:
            continue
        if hint in {"I", "II"} and norm.mhc_class in {"I", "II"} and norm.mhc_class != hint:
            continue
        out.append(canon)
    return tuple(sorted(dict.fromkeys(out)))


def _select_alleles(entry: dict, mhc_class: str | None) -> tuple[str, ...]:
    hint = _normalize_class_hint(mhc_class)
    class_i = [normalize_mhc_token(a).canonical or a for a in (entry.get("class_i_alleles") or ())]
    class_ii = [
        normalize_mhc_token(a).canonical or a for a in (entry.get("class_ii_alleles") or ())
    ]
    if hint == "I":
        selected = class_i
    elif hint == "II":
        selected = class_ii
    else:
        selected = [*class_i, *class_ii]
    return tuple(sorted(dict.fromkeys(selected)))


def lookup_cell_line_genotype(
    cell_name: str | None,
    *,
    mhc_class: str | None = None,
    allow_low_endogenous: bool = False,
    include_null_hosts: bool = False,
    require_paired_class_ii: bool = False,
    registry_path: Path | None = None,
) -> GenotypeMatch | None:
    """Look up a curated cell-line MHC genotype by raw or canonical cell name.

    By default (``include_null_hosts=False``, ``allow_low_endogenous=False``),
    returns ``None`` for Class-I null host lines (``K562``, ``721.221``) when
    Class I is requested, for Class-II null hosts (``Expi293F``, ``K562``) when
    Class II is requested, and for ``low_endogenous_class_i`` hosts (``C1R``)
    so engineered mono-allelic hosts are never mis-attributed to endogenous
    trace alleles.

    Set ``include_null_hosts=True`` to inspect known host records directly
    (returning a :class:`GenotypeMatch` with ``mhc_null_class_i`` /
    ``mhc_null_class_ii`` / ``low_endogenous_class_i`` and
    ``monoallelic_panel_alleles`` populated instead of ``None``). Set
    ``require_paired_class_ii=True`` to exclude beta-only ``HLA-DQB1*`` /
    ``HLA-DPB1*`` alleles lacking a typed ``DQA1``/``DPA1`` alpha chain from
    ``match.alleles`` while still exposing them on
    ``match.unpaired_class_ii_alleles`` (#1859).

    ``match.alleles`` excludes disputed calls and can be incomplete.
    Check ``match.unresolved_alleles`` before inferring a complete genotype.
    ``match.reported_alleles`` includes those calls for evidence review,
    subject to the same class, host and pairing filters.
    """
    if not cell_name:
        return None
    exact_index, compact_index = _cell_line_index(registry_path)
    raw = str(cell_name).strip()
    candidates = [raw]
    parsed = parse_cell_name(raw)
    if parsed.cell_line_name:
        candidates.insert(0, parsed.cell_line_name)
    # Strip trailing parenthetical cell-type qualifiers (e.g. "A-549 cell (epithelial cell)"),
    # " cells" / " cell", and "-<lineage>" suffixes for lines not in cell_lines.yaml.
    for base in (raw, re.sub(r"\s*\([^)]*\)\s*$", "", raw).strip()):
        cleaned = re.sub(r"\s*-\s*[A-Za-z ]+$", "", base).strip()
        cleaned = re.sub(r"\s+cells?$", "", cleaned, flags=re.IGNORECASE).strip()
        if cleaned and cleaned not in candidates:
            candidates.append(cleaned)

    hit: tuple[str, dict] | None = None
    for candidate in candidates:
        found = exact_index.get(candidate.casefold())
        if found is not None:
            hit = found
            break
    if hit is None:
        for candidate in candidates:
            compact = re.sub(r"[^a-z0-9]+", "", candidate.casefold())
            found = compact_index.get(compact) if compact else None
            if found is not None:
                hit = found
                break
    if hit is None:
        return None

    canonical, entry = hit
    hint = _normalize_class_hint(mhc_class)
    is_null_c1 = bool(entry.get("mhc_null_class_i", False))
    is_null_c2 = bool(entry.get("mhc_null_class_ii", False))
    is_low_c1 = bool(entry.get("low_endogenous_class_i", False))

    if not include_null_hosts:
        if (
            is_null_c1
            and hint in {None, "I"}
            and (hint == "I" or not entry.get("class_ii_alleles"))
        ):
            # K562 / 721.221 / B2M-null hosts: never impute endogenous Class I; allow Class II if explicitly requested.
            return None
        if is_null_c2 and hint == "II":
            return None
        if is_low_c1 and hint in {None, "I"} and not allow_low_endogenous:
            return None

    if is_low_c1 and not allow_low_endogenous:
        # When inspecting a low-endogenous Class I host (e.g. C1R with include_null_hosts=True),
        # keep Class I trace alleles out of `alleles` unless allow_low_endogenous=True.
        raw_alleles = _select_alleles(entry, "II") if hint in {None, "II"} else ()
    else:
        raw_alleles = _select_alleles(entry, mhc_class)

    complete_alleles, unpaired_c2 = split_paired_and_unpaired_alleles(raw_alleles)
    alleles = complete_alleles if require_paired_class_ii else raw_alleles

    if not alleles and not include_null_hosts:
        return None

    species = str(entry.get("species", ""))
    host_classes = tuple(
        str(c).strip() for c in (entry.get("monoallelic_host_classes") or ()) if str(c).strip()
    )
    panel_alleles = _select_panel_alleles(entry, mhc_class)
    unresolved = {
        normalize_mhc_token(a).canonical or a for a in entry.get("unresolved_alleles", ())
    }
    return GenotypeMatch(
        name=canonical,
        kind="cell_line",
        alleles=tuple(a for a in alleles if a not in unresolved),
        mhc_species=species,
        host_species=species,
        evidence_reference=str(entry.get("evidence_reference", "")),
        mhc_null_class_i=is_null_c1,
        mhc_null_class_ii=is_null_c2,
        low_endogenous_class_i=is_low_c1,
        cvcl=str(entry.get("cvcl", "") or ""),
        typing_method=str(entry.get("typing_method", "") or ""),
        typing_confidence=str(entry.get("typing_confidence", "") or ""),
        unpaired_class_ii_alleles=unpaired_c2,
        class_ii_pairing_gaps=_pairing_gaps(canonical, entry, unpaired_c2),
        monoallelic_host_classes=host_classes,
        monoallelic_panel_alleles=panel_alleles,
        unresolved_alleles=tuple(a for a in alleles if a in unresolved),
    )


def list_host_monoallelic_panel(
    cell_name: str | None,
    *,
    mhc_class: str | None = None,
    registry_path: Path | None = None,
) -> tuple[str, ...]:
    """Return the curated published monoallelic panel alleles for a host cell line (#1859).

    Kept strictly separate from the host's endogenous haplotype (e.g. returns
    the Sarkizova/Abelin Class I panel for ``721.221``, Strazar Class II panel
    for ``Expi293F``, Lannan DRB1 panel for ``Raji``, Meurer DP panel for
    ``K562``, or Purcell/IEDB Class I panel for ``C1R``).
    """
    match = lookup_cell_line_genotype(
        cell_name,
        mhc_class=mhc_class,
        include_null_hosts=True,
        registry_path=registry_path,
    )
    if match is None:
        return ()
    return match.monoallelic_panel_alleles


def _parse_introduced_allele_suffix(
    suffix: str,
    *,
    mhc_class_hint: str | None = None,
) -> tuple[str, ...]:
    """Parse an engineered allele suffix (e.g. ``A*02:01``, ``DPA1*01:03/DPB1*04:01``)."""
    text = suffix.strip().lstrip("._- /:")
    if not text:
        return ()
    hint = _normalize_class_hint(mhc_class_hint)
    # Try whole-string exact parse first (keeps Class II alpha/beta pairs intact).
    whole = normalize_mhc_token(text)
    if whole.is_exact_molecule and whole.canonical:
        if hint in {"I", "II"} and whole.mhc_class in {"I", "II"} and whole.mhc_class != hint:
            return ()
        return (whole.canonical,)

    # Support shorthand without HLA- prefix (e.g. "A*02:01", "DPA1*01:03/DPB1*04:01").
    if not text.upper().startswith(
        ("HLA-", "H2-", "H-2", "MAMU-", "BOLA-", "SLA-", "RT1-", "DLA-")
    ):
        prefixed = normalize_mhc_token(f"HLA-{text}")
        if prefixed.is_exact_molecule and prefixed.canonical:
            if (
                hint in {"I", "II"}
                and prefixed.mhc_class in {"I", "II"}
                and prefixed.mhc_class != hint
            ):
                return ()
            return (prefixed.canonical,)

    # Split multi-allele suffixes on semicolons, commas, pluses, or whitespace.
    chunks = [c.strip() for c in re.split(r"[;,+\s]+", text) if c.strip()]
    if len(chunks) <= 1:
        return ()
    parsed_alleles: list[str] = []
    for chunk in chunks:
        norm = normalize_mhc_token(chunk)
        if not (norm.is_exact_molecule and norm.canonical) and not chunk.upper().startswith(
            ("HLA-", "H2-", "H-2", "MAMU-", "BOLA-", "SLA-", "RT1-", "DLA-")
        ):
            norm = normalize_mhc_token(f"HLA-{chunk}")
        if not (norm.is_exact_molecule and norm.canonical):
            return ()
        if hint in {"I", "II"} and norm.mhc_class in {"I", "II"} and norm.mhc_class != hint:
            continue
        parsed_alleles.append(norm.canonical)
    return tuple(sorted(dict.fromkeys(parsed_alleles)))


def parse_engineered_cell_line(
    cell_name: str | None,
    *,
    mhc_class: str | None = None,
    include_endogenous_low: bool = False,
    require_paired_class_ii: bool = False,
    registry_path: Path | None = None,
) -> EngineeredCellLineMatch | None:
    """Parse a native or allele-engineered cell-line label into host + introduced alleles (#1859).

    Handles both native/host lines (``"GR"``, ``"C1R"``, ``"K562"``,
    ``"721.221"``, ``"Expi293F"``) and engineered single- or multi-allele
    transfectants (``"C1R.A*02:01"``, ``"C1R-HLA-B*57:01"``,
    ``"721.221.B*27:05"``, ``"K562-HLA-A*02:01"``,
    ``"Expi293F.DPA1*01:03/DPB1*04:01"``, ``"Raji-DRB1*01:01"``).

    Returns ``None`` only when neither the full string nor any host prefix
    matches a known cell line in :file:`reference_mhc_genotypes.yaml`.
    """
    if not cell_name:
        return None
    raw = str(cell_name).strip()
    if not raw:
        return None

    # 1. Check longest-prefix host match followed by delimiter + valid MHC allele suffix FIRST
    #    so parse_cell_name() stripping an allele suffix (e.g. "C1R.A*02:01" -> "C1R") does not
    #    hide the engineered allele behind a direct host lookup.
    exact_index, _ = _cell_line_index(registry_path)
    raw_cf = raw.casefold()
    if raw_cf not in exact_index:
        # Sort registered aliases longest-first so "721.221" matches before any shorter prefix.
        host_candidates = sorted(exact_index.keys(), key=len, reverse=True)
        for alias in host_candidates:
            if len(alias) >= len(raw_cf) or not raw_cf.startswith(alias):
                continue
            sep_char = raw[len(alias)]
            if sep_char not in {".", "-", "_", " ", ":", "/"}:
                continue
            suffix = raw[len(alias) + 1 :].strip()
            if not suffix:
                continue
            introduced_any = _parse_introduced_allele_suffix(suffix, mhc_class_hint=None)
            if not introduced_any:
                continue
            introduced = _parse_introduced_allele_suffix(suffix, mhc_class_hint=mhc_class)
            canonical_host = exact_index[alias][0]
            host_match = lookup_cell_line_genotype(
                canonical_host,
                mhc_class=mhc_class,
                allow_low_endogenous=include_endogenous_low,
                include_null_hosts=True,
                require_paired_class_ii=require_paired_class_ii,
                registry_path=registry_path,
            )
            if host_match is None:
                continue
            endogenous = host_match.alleles
            effective = tuple(sorted(dict.fromkeys([*endogenous, *introduced])))
            return EngineeredCellLineMatch(
                raw_name=raw,
                host_name=host_match.name,
                host_match=host_match,
                introduced_alleles=introduced,
                endogenous_alleles=endogenous,
                effective_alleles=effective,
                is_engineered=True,
            )

    # 2. Native / unengineered host lookup (handles canonical names containing dots like "721.221").
    direct = lookup_cell_line_genotype(
        raw,
        mhc_class=mhc_class,
        allow_low_endogenous=include_endogenous_low,
        include_null_hosts=True,
        require_paired_class_ii=require_paired_class_ii,
        registry_path=registry_path,
    )
    if direct is not None:
        return EngineeredCellLineMatch(
            raw_name=raw,
            host_name=direct.name,
            host_match=direct,
            introduced_alleles=(),
            endogenous_alleles=direct.alleles,
            effective_alleles=direct.alleles,
            is_engineered=False,
        )
    return None


def lookup_strain_genotype(
    host_name: str | None,
    *,
    mhc_class: str | None = None,
    registry_path: Path | None = None,
) -> GenotypeMatch | None:
    """Look up a curated inbred or HLA-transgenic animal strain genotype."""
    if not host_name:
        return None
    text = str(host_name).strip()
    if not text:
        return None
    lowered = text.casefold()
    hint = _normalize_class_hint(mhc_class)

    for alias, canonical, entry in _strain_index(registry_path):
        # Require token boundaries so short aliases like "b6" or "nod" don't match
        # unrelated substrings inside longer words.
        pattern = r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])"
        if re.search(pattern, lowered):
            alleles = _select_alleles(entry, hint)
            if not alleles:
                return None
            tg = tuple(entry.get("transgenic_alleles") or ())
            host_species = str(entry.get("host_species", ""))
            # Determine MHC groove species from selected alleles (e.g. HLA-A*02:01 -> Homo sapiens).
            allele_species: set[str] = {
                sp for a in alleles if (sp := normalize_mhc_token(a).mhc_species)
            }
            if len(allele_species) == 1:
                mhc_species = next(iter(allele_species))
            elif tg and "Homo sapiens" in allele_species and hint in {None, "I", "II"}:
                mhc_species = "Homo sapiens" if entry.get("endogenous_mhc_ko") else host_species
            else:
                mhc_species = host_species
            return GenotypeMatch(
                name=canonical,
                kind="transgenic_strain" if tg else "inbred_strain",
                alleles=alleles,
                mhc_species=mhc_species,
                host_species=host_species,
                evidence_reference=str(entry.get("evidence_reference", "")),
                endogenous_mhc_ko=bool(entry.get("endogenous_mhc_ko", False)),
            )

    # Dynamic fallback for HLA-transgenic mouse descriptions naming an explicit
    # 4-digit HLA allele + Tg/transgenic (e.g. "Mus musculus HLA-A*11:01 Tg").
    if ("tg" in lowered or "transgenic" in lowered) and ("mus" in lowered or "mouse" in lowered):
        match = _HLA_TG_RE.search(text)
        if match:
            norm = normalize_mhc_token(match.group(1))
            if (
                norm.is_exact_molecule
                and norm.canonical
                and (hint in {None, "I+II"} or norm.mhc_class == hint)
            ):
                return GenotypeMatch(
                    name=f"{norm.canonical}_Tg",
                    kind="transgenic_strain",
                    alleles=(norm.canonical,),
                    mhc_species=norm.mhc_species or "Homo sapiens",
                    host_species="Mus musculus",
                    evidence_reference="Parsed HLA-transgenic mouse construct from host_name.",
                    endogenous_mhc_ko=False,
                )
    return None


def resolve_condition_mhc_genotype(
    *,
    reported_mhc_name: str | None = None,
    restriction_evidence_code: str | None = None,
    reported_mhc_class: str | None = None,
    host_mhc_types: str | None = None,
    cell_name: str | None = None,
    apc_name: str | None = None,
    host_name: str | None = None,
    registry_path: Path | None = None,
) -> ResolvedMhcGenotype:
    """Resolve unified condition-level ``mhc_allele_set`` and provenance.

    Priority order:
    1. Exact single-allele ``reported_mhc_name`` (when NOT prediction-only).
    2. Explicit multi-allele list in ``reported_mhc_name`` (e.g. semicolon-joined).
    3. ``host_mhc_types`` / ``Host | MHC Present`` (filtered by ``reported_mhc_class``).
    4. Curated cell-line genotype from ``apc_name`` or ``cell_name``.
    5. Curated inbred or HLA-transgenic strain genotype from ``host_name``.
    6. Fallback: ``serotype_only`` / ``locus_only`` / ``class_only`` / ``unknown``.

    ``experimental_mhc_allele`` is ONLY populated when ``reported_mhc_name`` is
    a single exact molecule AND ``restriction_evidence_code`` is in
    :data:`EXPERIMENTAL_RESTRICTION_EVIDENCE_CODES`. Prediction-derived
    restrictions (``MHC binding prediction``) set ``is_predicted_restriction=True``
    and NEVER populate ``experimental_mhc_allele`` or override donor/host typing.
    """
    evidence = (restriction_evidence_code or "").strip()
    ev_cf = evidence.casefold()
    is_predicted = (
        evidence in PREDICTED_RESTRICTION_EVIDENCE_CODES
        or "prediction" in ev_cf
        or "statistically inferred" in ev_cf
    )
    class_hint = _normalize_class_hint(reported_mhc_class)
    host_species = infer_host_species(host_name)

    reported = (reported_mhc_name or "").strip()
    reported_norm = normalize_mhc_token(reported) if reported else None
    if class_hint is None and reported_norm is not None:
        class_hint = _normalize_class_hint(reported_norm.mhc_class)

    experimental_allele: str | None = None
    if (
        reported_norm is not None
        and reported_norm.is_exact_molecule
        and reported_norm.canonical
        and not is_predicted
        and evidence in EXPERIMENTAL_RESTRICTION_EVIDENCE_CODES
    ):
        experimental_allele = reported_norm.canonical

    # 1. Exact single-allele reported restriction (non-predicted).
    if (
        reported_norm is not None
        and reported_norm.is_exact_molecule
        and reported_norm.canonical
        and not is_predicted
    ):
        mhc_species = reported_norm.mhc_species or host_species
        if not host_species:
            host_species = mhc_species
        return ResolvedMhcGenotype(
            mhc_allele_set=reported_norm.canonical,
            mhc_allele_set_size=1,
            mhc_typing_resolution="single_allele",
            mhc_allele_set_provenance="reported_single_allele",
            mhc_species=mhc_species or "",
            host_species=host_species or "",
            is_chimeric_mhc_host=bool(mhc_species and host_species and mhc_species != host_species),
            experimental_mhc_allele=experimental_allele,
            is_predicted_restriction=is_predicted,
        )

    # 2. Multi-allele reported string (e.g. semicolon-joined donor set in MS exports).
    if reported and (";" in reported or "," in reported) and not is_predicted:
        parsed_reported = parse_mhc_allele_list(reported, mhc_class_hint=class_hint)
        if parsed_reported:
            species_set = {
                normalize_mhc_token(a).mhc_species
                for a in parsed_reported
                if normalize_mhc_token(a).mhc_species
            }
            mhc_species = next(iter(species_set)) if len(species_set) == 1 else host_species
            if not host_species:
                host_species = mhc_species or ""
            return ResolvedMhcGenotype(
                mhc_allele_set=";".join(parsed_reported),
                mhc_allele_set_size=len(parsed_reported),
                mhc_typing_resolution=(
                    "single_allele" if len(parsed_reported) == 1 else "multi_allele"
                ),
                mhc_allele_set_provenance=(
                    "reported_single_allele" if len(parsed_reported) == 1 else "paper_donor_table"
                ),
                mhc_species=mhc_species or "",
                host_species=host_species or "",
                is_chimeric_mhc_host=bool(
                    mhc_species and host_species and mhc_species != host_species
                ),
                experimental_mhc_allele=None,
                is_predicted_restriction=is_predicted,
            )

    # 3. Host | MHC Present / host_mhc_types.
    host_alleles = parse_mhc_allele_list(host_mhc_types, mhc_class_hint=class_hint)
    if host_alleles:
        species_set = {
            normalize_mhc_token(a).mhc_species
            for a in host_alleles
            if normalize_mhc_token(a).mhc_species
        }
        mhc_species = next(iter(species_set)) if len(species_set) == 1 else host_species
        if not host_species:
            host_species = mhc_species or ""
        return ResolvedMhcGenotype(
            mhc_allele_set=";".join(host_alleles),
            mhc_allele_set_size=len(host_alleles),
            mhc_typing_resolution=("single_allele" if len(host_alleles) == 1 else "multi_allele"),
            mhc_allele_set_provenance="host_mhc_types",
            mhc_species=mhc_species or "",
            host_species=host_species or "",
            is_chimeric_mhc_host=bool(mhc_species and host_species and mhc_species != host_species),
            experimental_mhc_allele=experimental_allele,
            is_predicted_restriction=is_predicted,
        )

    # 4. Curated cell-line genotype (APC preferred over generic cell_name).
    for candidate_cell in (apc_name, cell_name):
        match = lookup_cell_line_genotype(
            candidate_cell, mhc_class=class_hint, registry_path=registry_path
        )
        if match is not None:
            if match.unresolved_alleles:
                # A known APC takes precedence over the generic cell name.
                break
            resolved_host = host_species or match.host_species
            return ResolvedMhcGenotype(
                mhc_allele_set=";".join(match.alleles),
                mhc_allele_set_size=len(match.alleles),
                mhc_typing_resolution=(
                    "single_allele" if len(match.alleles) == 1 else "multi_allele"
                ),
                mhc_allele_set_provenance="curated_cell_line_hla",
                mhc_species=match.mhc_species,
                host_species=resolved_host,
                is_chimeric_mhc_host=bool(
                    match.mhc_species and resolved_host and match.mhc_species != resolved_host
                ),
                experimental_mhc_allele=experimental_allele,
                is_predicted_restriction=is_predicted,
            )

    # 5. Curated inbred or HLA-transgenic strain genotype from host_name.
    strain_match = lookup_strain_genotype(
        host_name, mhc_class=class_hint, registry_path=registry_path
    )
    if strain_match is not None:
        provenance = (
            "transgenic_mhc_construct"
            if strain_match.kind == "transgenic_strain"
            else "inbred_strain_haplotype"
        )
        return ResolvedMhcGenotype(
            mhc_allele_set=";".join(strain_match.alleles),
            mhc_allele_set_size=len(strain_match.alleles),
            mhc_typing_resolution=(
                "single_allele" if len(strain_match.alleles) == 1 else "multi_allele"
            ),
            mhc_allele_set_provenance=provenance,
            mhc_species=strain_match.mhc_species,
            host_species=strain_match.host_species,
            is_chimeric_mhc_host=bool(
                strain_match.mhc_species
                and strain_match.host_species
                and strain_match.mhc_species != strain_match.host_species
            ),
            experimental_mhc_allele=experimental_allele,
            is_predicted_restriction=is_predicted,
        )

    # 6. Fallback: classify serotype_only / locus_only / class_only / unknown.
    mhc_species = (reported_norm.mhc_species if reported_norm else None) or host_species or ""
    if not host_species:
        host_species = mhc_species
    fallback_res = _untyped_typing_resolution(
        mhc_restriction=reported,
        mhc_class=class_hint or "",
        locus_set=extract_locus_set(reported, host_mhc_types or "", mhc_class=class_hint or ""),
    )
    return ResolvedMhcGenotype(
        mhc_allele_set="",
        mhc_allele_set_size=0,
        mhc_typing_resolution=fallback_res,
        mhc_allele_set_provenance="unknown",
        mhc_species=mhc_species,
        host_species=host_species,
        is_chimeric_mhc_host=bool(mhc_species and host_species and mhc_species != host_species),
        experimental_mhc_allele=experimental_allele,
        is_predicted_restriction=is_predicted,
    )


_PRESERVED_PROVENANCE_MAP: dict[str, str] = {
    "exact": "reported_single_allele",
    "reported_single_allele": "reported_single_allele",
    "sample_allele_match": "host_mhc_types",
    "sample_locus_match": "host_mhc_types",
    "sample_serotype_match": "host_mhc_types",
    "host_mhc_types": "host_mhc_types",
    "peptide_attribution": "paper_donor_table",
    "peptide_locus_match": "paper_donor_table",
    "peptide_serotype_match": "paper_donor_table",
    "paper_donor_table": "paper_donor_table",
    "haplotype_roster": "inbred_strain_haplotype",
    "inbred_strain_haplotype": "inbred_strain_haplotype",
    "curated_cell_line_hla": "curated_cell_line_hla",
    "transgenic_mhc_construct": "transgenic_mhc_construct",
}


def _first_present_series(df: pd.DataFrame, candidates: tuple[str, ...]) -> pd.Series:
    for col in candidates:
        if col in df.columns:
            return df[col].astype("string").fillna("")
    return pd.Series("", index=df.index, dtype="string")


def recover_mhc_genotypes_for_frame(
    df: pd.DataFrame,
    *,
    overwrite_resolved: bool = False,
    registry_path: Path | None = None,
) -> pd.DataFrame:
    """Enrich an MS, perturbed MS, binding, or T-cell frame with condition-level MHC bags (#943).

    Deduplicates unique metadata tuples before resolving so multi-million-row
    DataFrames process quickly. Emits canonical columns:
    - ``mhc_allele_set`` (semicolon-joined canonical alleles)
    - ``mhc_allele_set_size`` (``int64``)
    - ``mhc_typing_resolution`` (``single_allele`` / ``multi_allele`` / ``serotype_only`` /
      ``locus_only`` / ``class_only`` / ``unknown``)
    - ``mhc_allele_set_provenance`` (``reported_single_allele`` / ``host_mhc_types`` /
      ``curated_cell_line_hla`` / ``inbred_strain_haplotype`` / ``transgenic_mhc_construct`` /
      ``paper_donor_table`` / ``unknown``)
    - ``mhc_species`` (MHC groove species)
    - ``host_species`` (host/APC processing species)
    - ``is_chimeric_mhc_host`` (``bool``)

    Already-resolved primary rows (non-empty ``mhc_allele_set`` with non-pool provenance
    such as ``exact``, ``sample_allele_match``, ``peptide_attribution``) are preserved
    verbatim unless ``overwrite_resolved=True``.
    """
    out = df.copy()
    if out.empty:
        out["mhc_allele_set"] = pd.Series(dtype="string")
        out["mhc_allele_set_size"] = pd.Series(dtype="int64")
        out["mhc_typing_resolution"] = pd.Series(dtype="string")
        out["mhc_allele_set_provenance"] = pd.Series(dtype="string")
        out["mhc_species"] = pd.Series(dtype="string")
        out["host_species"] = pd.Series(dtype="string")
        out["is_chimeric_mhc_host"] = pd.Series(dtype="bool")
        return out

    reported_s = _first_present_series(out, ("mhc_restriction", "reported_mhc_name"))
    ev_s = _first_present_series(out, ("restriction_evidence", "restriction_evidence_code"))
    cls_s = _first_present_series(out, ("mhc_class", "reported_mhc_class"))
    existing_set_s = _first_present_series(out, ("mhc_allele_set",))
    existing_prov_s = _first_present_series(
        out, ("mhc_allele_set_provenance", "mhc_allele_provenance")
    )
    host_mhc_s = _first_present_series(out, ("host_mhc_types", "Host | MHC Present"))
    cell_line_s = _first_present_series(out, ("cell_line_name",))
    cell_name_s = _first_present_series(out, ("cell_name",))
    apc_s = _first_present_series(out, ("apc_name",))
    host_s = _first_present_series(out, ("host", "host_name", "species"))
    existing_mhc_sp_s = _first_present_series(out, ("mhc_species",))

    keys = list(
        zip(
            reported_s.tolist(),
            ev_s.tolist(),
            cls_s.tolist(),
            existing_set_s.tolist(),
            existing_prov_s.tolist(),
            host_mhc_s.tolist(),
            cell_line_s.tolist(),
            cell_name_s.tolist(),
            apc_s.tolist(),
            host_s.tolist(),
            existing_mhc_sp_s.tolist(),
        )
    )
    unique_cache: dict[tuple, tuple[str, int, str, str, str, str, bool]] = {}
    for key in set(keys):
        (
            reported,
            ev,
            mhc_cls,
            existing_set,
            existing_prov,
            host_mhc,
            cell_line,
            cell_name,
            apc_name,
            host_raw,
            existing_mhc_sp,
        ) = key
        mapped_prov = _PRESERVED_PROVENANCE_MAP.get(existing_prov.strip(), "")
        if not overwrite_resolved and existing_set.strip() and mapped_prov:
            tokens = [t.strip() for t in existing_set.split(";") if t.strip()]
            norm_tokens = sorted({normalize_mhc_token(t).canonical or t for t in tokens if t})
            allele_set_str = ";".join(norm_tokens)
            size = len(norm_tokens)
            typing_res = (
                "single_allele"
                if size == 1
                else "multi_allele"
                if size > 1
                else _untyped_typing_resolution(
                    mhc_restriction=reported,
                    mhc_class=mhc_cls,
                    locus_set=extract_locus_set(reported, host_mhc, mhc_class=mhc_cls),
                )
            )
            species_set: set[str] = {
                sp for t in norm_tokens if (sp := normalize_mhc_token(t).mhc_species)
            }
            mhc_sp = (
                next(iter(species_set))
                if len(species_set) == 1
                else (existing_mhc_sp.strip() or infer_host_species(host_raw) or "")
            )
            host_sp = infer_host_species(host_raw) or mhc_sp or ""
            unique_cache[key] = (
                allele_set_str,
                size,
                typing_res,
                mapped_prov,
                mhc_sp,
                host_sp,
                bool(mhc_sp and host_sp and mhc_sp != host_sp),
            )
            continue

        resolved = resolve_condition_mhc_genotype(
            reported_mhc_name=reported,
            restriction_evidence_code=ev,
            reported_mhc_class=mhc_cls,
            host_mhc_types=host_mhc,
            cell_name=cell_line or cell_name,
            apc_name=apc_name or cell_line,
            host_name=host_raw,
            registry_path=registry_path,
        )
        mhc_sp = resolved.mhc_species or existing_mhc_sp.strip()
        host_sp = resolved.host_species or infer_host_species(host_raw) or mhc_sp
        unique_cache[key] = (
            resolved.mhc_allele_set,
            resolved.mhc_allele_set_size,
            resolved.mhc_typing_resolution,
            resolved.mhc_allele_set_provenance,
            mhc_sp,
            host_sp,
            bool(mhc_sp and host_sp and mhc_sp != host_sp),
        )

    rows = [unique_cache[k] for k in keys]
    out["mhc_allele_set"] = pd.Series([r[0] for r in rows], index=out.index, dtype="string")
    out["mhc_allele_set_size"] = pd.Series([r[1] for r in rows], index=out.index, dtype="int64")
    out["mhc_typing_resolution"] = pd.Series([r[2] for r in rows], index=out.index, dtype="string")
    out["mhc_allele_set_provenance"] = pd.Series(
        [r[3] for r in rows], index=out.index, dtype="string"
    )
    out["mhc_species"] = pd.Series([r[4] for r in rows], index=out.index, dtype="string")
    out["host_species"] = pd.Series([r[5] for r in rows], index=out.index, dtype="string")
    out["is_chimeric_mhc_host"] = pd.Series([r[6] for r in rows], index=out.index, dtype="bool")
    return out


def summarize_mhc_genotype_recovery(df: pd.DataFrame) -> dict:
    """Summarize condition-level MHC genotype recovery coverage on an enriched frame."""
    if df.empty:
        return {
            "n_rows": 0,
            "n_resolved_rows": 0,
            "n_single_allele_rows": 0,
            "n_multi_allele_rows": 0,
            "n_monoallelic_rows": 0,
            "n_multi_allelic_rows": 0,
            "n_multi_allelic_bag_rows": 0,
            "n_serotype_only_rows": 0,
            "n_locus_only_rows": 0,
            "n_class_only_rows": 0,
            "n_unknown_rows": 0,
            "n_class_only_unknown_rows": 0,
            "n_chimeric_mhc_host_rows": 0,
            "by_provenance": {},
            "by_typing_resolution": {},
            "by_cardinality": {},
            "by_mhc_species": {},
            "by_host_species": {},
        }
    res_col = (
        "mhc_typing_resolution"
        if "mhc_typing_resolution" in df.columns
        else "mhc_allele_cardinality"
    )
    resolution = df[res_col].astype("string").fillna("unknown")
    provenance = df["mhc_allele_set_provenance"].astype("string").fillna("unknown")
    mhc_sp = df["mhc_species"].astype("string").fillna("")
    host_sp = df["host_species"].astype("string").fillna("")
    chimeric = df["is_chimeric_mhc_host"].astype("bool")
    res_counts = Counter(resolution.tolist())
    n_single = int(res_counts.get("single_allele", 0) + res_counts.get("monoallelic", 0))
    n_multi = int(
        res_counts.get("multi_allele", 0)
        + res_counts.get("multi_allelic", 0)
        + res_counts.get("multi_allelic_bag", 0)
    )
    n_sero = int(res_counts.get("serotype_only", 0))
    n_locus = int(res_counts.get("locus_only", 0))
    n_class_only = int(res_counts.get("class_only", 0))
    n_unknown = int(res_counts.get("unknown", 0))
    n_class_or_unknown = int(n_class_only + n_unknown + res_counts.get("class_only_unknown", 0))
    by_res = dict(sorted(res_counts.items()))
    return {
        "n_rows": len(df),
        "n_resolved_rows": int(n_single + n_multi),
        "n_single_allele_rows": n_single,
        "n_multi_allele_rows": n_multi,
        "n_monoallelic_rows": n_single,
        "n_multi_allelic_rows": n_multi,
        "n_multi_allelic_bag_rows": n_multi,
        "n_serotype_only_rows": n_sero,
        "n_locus_only_rows": n_locus,
        "n_class_only_rows": n_class_only,
        "n_unknown_rows": n_unknown,
        "n_class_only_unknown_rows": n_class_or_unknown,
        "n_chimeric_mhc_host_rows": int(chimeric.sum()),
        "by_provenance": dict(sorted(Counter(provenance.tolist()).items())),
        "by_typing_resolution": by_res,
        "by_cardinality": by_res,
        "by_mhc_species": dict(sorted(Counter(s or "unknown" for s in mhc_sp.tolist()).items())),
        "by_host_species": dict(sorted(Counter(s or "unknown" for s in host_sp.tolist()).items())),
    }


#: Controlled vocabulary for per-row/sample MHC typing resolution (#1055).
MHC_TYPING_RESOLUTION_VALUES: tuple[str, ...] = (
    "single_allele",
    "multi_allele",
    "serotype_only",
    "locus_only",
    "class_only",
    "unknown",
)
#: Backward-compatible alias for :data:`MHC_TYPING_RESOLUTION_VALUES`.
MHC_ALLELE_CARDINALITY_VALUES: tuple[str, ...] = MHC_TYPING_RESOLUTION_VALUES

#: Controlled vocabulary for candidate allele-set completeness (#1053, #1055).
MHC_ALLELE_SET_COMPLETENESS_VALUES: tuple[str, ...] = (
    "complete",
    "partial_subset",
    "partial_unresolved_tokens",
    "pooled_or_over_diploid",
    "untyped",
)
#: Backward-compatible alias for :data:`MHC_ALLELE_SET_COMPLETENESS_VALUES`.
MHC_BAG_COMPLETENESS_VALUES: tuple[str, ...] = MHC_ALLELE_SET_COMPLETENESS_VALUES

#: Controlled vocabulary for MHC chain pairing status of ``mhc_allele_set``.
ALLELE_PAIRING_STATUS_VALUES: tuple[str, ...] = (
    "single_chain_class_i",
    "paired_alpha_beta",
    "beta_only_inferred_monomorphic_alpha",
    "beta_only_ambiguous_alpha",
    "alpha_only_ambiguous_beta",
    "unpaired_alpha_beta",
    "mixed_pairing",
    "untyped",
)

#: Allele-set quality, locus-tier, and predicted-restriction provenance columns on MS bundles.
ALLELE_SET_QUALITY_COLUMNS: tuple[str, ...] = (
    "mhc_locus_set",
    "mhc_typing_resolution",
    "mhc_allele_set_completeness",
    "allele_pairing_status",
    "is_predicted_restriction",
)
#: Backward-compatible alias for :data:`ALLELE_SET_QUALITY_COLUMNS`.
ALLELE_BAG_QUALITY_COLUMNS: tuple[str, ...] = ALLELE_SET_QUALITY_COLUMNS

_CLASS_I_ABLATORS: frozenset[str] = frozenset({"B2M"})
_CLASS_II_ABLATORS: frozenset[str] = frozenset({"CIITA", "RFX5", "RFXAP", "RFXANK"})
_B2M_LABEL_RE = re.compile(r"(?<![a-z0-9])b2m(?![a-z0-9])", re.IGNORECASE)
_ENGINEERED_MHC_CONTEXT_RE = re.compile(
    r"transfect|transgenic|soluble|monoallelic|engineered",
    re.IGNORECASE,
)
_STUDY_POOL_PROVENANCES: frozenset[str] = frozenset(
    {"pmid_class_pool", "pmid_locus_pool", "pmid_serotype_pool"}
)
_MONOMORPHIC_ALPHA_GENES: frozenset[tuple[str, str]] = frozenset(
    {
        ("Homo sapiens", "DRB1"),
        ("Homo sapiens", "DRB3"),
        ("Homo sapiens", "DRB4"),
        ("Homo sapiens", "DRB5"),
    }
)
_SINGLE_COPY_DIPLOID_GENES: frozenset[tuple[str, str]] = frozenset(
    {
        ("Homo sapiens", g)
        for g in ("A", "B", "C", "E", "F", "G", "DRB1", "DQA1", "DQB1", "DPA1", "DPB1")
    }
    | {("Mus musculus", g) for g in ("K", "D", "L", "AA", "AB", "EA", "EB")}
)


def _has_over_diploid_single_copy_gene(tokens: tuple[str, ...]) -> bool:
    """True when >2 distinct alleles occur at any single-copy diploid MHC gene (#37).

    For ``Pair`` heterodimers (e.g. HLA-DQA1/DQB1), distinct alpha and beta chain
    alleles are counted separately so a diploid heterozygote expressing up to 4
    trans-paired heterodimers (2 alpha x 2 beta) remains diploid (count <= 2).
    Multi-copy MHC families (e.g. Mamu, BoLA, SLA) are intentionally excluded.
    """
    alleles_by_gene: dict[tuple[str, str], set[str]] = {}
    for tok in tokens:
        parsed = mhcgnomes.parse(tok, raise_on_error=False)
        if parsed is None:
            continue
        if isinstance(parsed, Pair):
            for chain in (parsed.alpha, parsed.beta):
                if chain is None:
                    continue
                sp = getattr(getattr(chain, "species", None), "name", "")
                gn = str(getattr(chain, "gene_name", "") or "")
                if (sp, gn) in _SINGLE_COPY_DIPLOID_GENES:
                    alleles_by_gene.setdefault((sp, gn), set()).add(chain.to_string())
        else:
            sp = getattr(getattr(parsed, "species", None), "name", "")
            gn = str(getattr(parsed, "gene_name", "") or "")
            if (sp, gn) in _SINGLE_COPY_DIPLOID_GENES:
                alleles_by_gene.setdefault((sp, gn), set()).add(parsed.to_string())
    return any(len(vals) > 2 for vals in alleles_by_gene.values())


def _str_col(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series("", index=df.index, dtype="string")
    s = df[col]
    if isinstance(s.dtype, pd.CategoricalDtype):
        cats = s.cat.categories
        if len(cats) == 0:
            return pd.Series("", index=df.index, dtype="string")
        clean_cats = cats.astype("string").fillna("").str.strip().to_numpy(dtype=object)
        raw_codes = s.cat.codes.to_numpy()
        vals = np.where(raw_codes >= 0, clean_cats[np.maximum(raw_codes, 0)], "")
        return pd.Series(vals, index=df.index, dtype="string")
    return s.astype("string").fillna("").str.strip()


def _encode_str_series(
    s: pd.Series | None,
    n_rows: int,
    *,
    pos: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode a string/categorical/bool Series into compact int32 codes + unique lookup (#63).

    Avoids materializing millions of Python/Arrow strings for Categorical columns by
    normalizing only ``s.cat.categories`` and indexing via ``s.cat.codes``. When ``pos``
    is supplied, slices only the requested positions without copying the full DataFrame.
    """
    if s is None:
        return np.zeros(n_rows, dtype=np.int32), np.array([""], dtype=object)
    if isinstance(s.dtype, pd.CategoricalDtype):
        raw_cats = s.cat.categories
        if len(raw_cats) == 0:
            return np.zeros(n_rows if pos is not None else len(s), dtype=np.int32), np.array(
                [""], dtype=object
            )
        clean_cats = raw_cats.astype("string").fillna("").str.strip().to_numpy(dtype=object)
        cat_codes, uniq = pd.factorize(pd.Index(clean_cats, dtype=object), sort=False)
        uniq_arr = np.asarray(uniq, dtype=object)
        raw_codes = s.cat.codes.to_numpy()
        if pos is not None:
            raw_codes = raw_codes[pos]
        has_missing = bool((raw_codes < 0).any())
        if has_missing:
            empty_matches = np.flatnonzero(uniq_arr == "")
            if empty_matches.size > 0:
                empty_code = int(empty_matches[0])
            else:
                empty_code = len(uniq_arr)
                uniq_arr = np.append(uniq_arr, "")
            codes = np.where(
                raw_codes >= 0,
                cat_codes[np.maximum(raw_codes, 0)],
                empty_code,
            ).astype(np.int32, copy=False)
        else:
            codes = cat_codes[raw_codes].astype(np.int32, copy=False)
        return codes, uniq_arr
    if pos is not None:
        s = s.iloc[pos]
    if pd.api.types.is_bool_dtype(s.dtype) or isinstance(s.dtype, pd.BooleanDtype):
        b = s.astype("boolean").fillna(False).to_numpy(dtype=np.int32)
        return b, np.array([False, True], dtype=object)
    cleaned = s.astype("string").fillna("").str.strip()
    codes, uniq = pd.factorize(cleaned, sort=False)
    return codes.astype(np.int32, copy=False), np.asarray(uniq, dtype=object)


def _encode_pattern_col(
    patterns_df: pd.DataFrame | None,
    pattern_codes: np.ndarray | None,
    col: str,
    n_rows: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode a pattern-table column into int32 codes without expanding to ``n_rows`` strings."""
    if (
        patterns_df is None
        or patterns_df.empty
        or pattern_codes is None
        or col not in patterns_df.columns
    ):
        return np.zeros(n_rows, dtype=np.int32), np.array([""], dtype=object)
    pat_codes_u, uniq = _encode_str_series(patterns_df[col], len(patterns_df))
    return pat_codes_u[pattern_codes].astype(np.int32, copy=False), uniq


def _factorize_encoded_columns(
    encoded: dict[str, tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, pd.DataFrame]:
    """Group pre-encoded int32 key columns via contiguous ``np.void`` view (#63).

    Packing K int32 code arrays into one fixed-width byte view and running a
    single ``pd.factorize`` is ~10x faster than pandas MultiIndex/groupby on
    K separate columns and allocates far less transient memory.
    """
    keys = list(encoded.keys())
    code_arrays = [encoded[k][0].astype(np.int32, copy=False) for k in keys]
    n_rows = len(code_arrays[0]) if code_arrays else 0
    if n_rows == 0:
        return np.empty(0, dtype=np.int32), pd.DataFrame({k: [] for k in keys})
    if len(code_arrays) == 1:
        grp_codes_raw, uniq_single = pd.factorize(code_arrays[0], sort=False)
        grp_codes = grp_codes_raw.astype(np.int32, copy=False)
        n_groups = len(uniq_single)
    else:
        mat = np.ascontiguousarray(np.column_stack(code_arrays))
        view = mat.view(np.dtype((np.void, mat.shape[1] * 4))).ravel()
        grp_codes_raw, uniq_void = pd.factorize(view, sort=False)
        grp_codes = grp_codes_raw.astype(np.int32, copy=False)
        n_groups = len(uniq_void)
    first_pos = np.empty(n_groups, dtype=np.int64)
    first_pos[grp_codes[::-1]] = np.arange(n_rows - 1, -1, -1, dtype=np.int64)
    unique_df = pd.DataFrame(
        {k: encoded[k][1][code_arrays[i][first_pos]] for i, k in enumerate(keys)},
    )
    return grp_codes, unique_df


def _cat_from_group_values(values: list[str], grp_codes: np.ndarray) -> pd.Categorical:
    """Build a Categorical over ``grp_codes`` without expanding to an object array."""
    u_codes, cats = pd.factorize(pd.Index(values, dtype=object), sort=True)
    return pd.Categorical.from_codes(u_codes[grp_codes], categories=cats)


def _series_str_lower_contains_mask(
    df: pd.DataFrame,
    col: str,
    *,
    exact: tuple[str, ...] = (),
    substrings: tuple[str, ...] = (),
) -> np.ndarray:
    """Evaluate lowercased exact/substring predicates on categories when Categorical (#63)."""
    n = len(df)
    if col not in df.columns or n == 0:
        return np.zeros(n, dtype=bool)
    s = df[col]
    if isinstance(s.dtype, pd.CategoricalDtype):
        cats = s.cat.categories
        if len(cats) == 0:
            return np.zeros(n, dtype=bool)
        cat_lower = cats.astype("string").fillna("").str.strip().str.lower()
        cat_hit = np.zeros(len(cats), dtype=bool)
        if exact:
            cat_hit |= np.asarray(cat_lower.isin(exact), dtype=bool)
        for sub in substrings:
            cat_hit |= np.asarray(cat_lower.str.contains(sub, regex=False, na=False), dtype=bool)
        raw_codes = s.cat.codes.to_numpy()
        missing_hit = "" in exact
        return np.where(raw_codes >= 0, cat_hit[np.maximum(raw_codes, 0)], missing_hit)
    lowered = s.astype("string").fillna("").str.strip().str.lower()
    hit = np.zeros(n, dtype=bool)
    if exact:
        hit |= lowered.isin(exact).to_numpy(dtype=bool)
    for sub in substrings:
        hit |= lowered.str.contains(sub, regex=False, na=False).to_numpy(dtype=bool)
    return hit


def _is_class_ablated(
    mhc_class: str,
    ko_genes: str,
    sample_label: str = "",
    attributed_sample_label: str = "",
) -> bool:
    """True when curated knockouts or sample labels indicate MHC presentation ablation."""
    hint = _normalize_class_hint(mhc_class)
    tokens = {
        tok.strip().upper() for tok in _CLASS_SPLIT_RE.split(str(ko_genes or "")) if tok.strip()
    }
    if hint == "I":
        if tokens & _CLASS_I_ABLATORS:
            return True
        if _B2M_LABEL_RE.search(sample_label or "") or _B2M_LABEL_RE.search(
            attributed_sample_label or ""
        ):
            return True
    elif hint == "II" and (tokens & _CLASS_II_ABLATORS):
        return True
    return False


def _is_engineered_mhc_context(condition_mhc_context: str) -> bool:
    """True when curated condition_mhc_context marks exogenous/engineered MHC expression."""
    return bool(condition_mhc_context and _ENGINEERED_MHC_CONTEXT_RE.search(condition_mhc_context))


def _filter_candidates_by_class_species_restriction(
    candidates: tuple[str, ...] | set[str] | frozenset[str],
    *,
    mhc_class: str,
    mhc_species: str,
    mhc_restriction: str,
) -> tuple[str, ...]:
    """Filter recovered exact alleles by class, species compatibility, and reported restriction."""
    from .curation import (
        _candidate_matches_restriction,
        _filter_alleles_by_class,
        _is_exact_allele_candidate,
        classify_allele_resolution,
        resolve_allele_identity,
        species_compatible,
    )

    if not candidates:
        return ()

    exact = {resolve_allele_identity(a) for a in candidates if a and _is_exact_allele_candidate(a)}
    exact.discard("")
    if not exact:
        return ()

    if mhc_class:
        exact = _filter_alleles_by_class(exact, mhc_class)
    if not exact:
        return ()

    if mhc_species:
        filtered_sp = set()
        for tok in exact:
            parsed = mhcgnomes.parse(tok, raise_on_error=False)
            sp = getattr(getattr(parsed, "species", None), "name", "") if parsed is not None else ""
            if not sp or species_compatible(sp, mhc_species):
                filtered_sp.add(tok)
        exact = filtered_sp
    if not exact:
        return ()

    # If the observation reported a specific locus or serotype (not blank or class_only),
    # intersect recovered alleles with it so an endogenous genotype never contradicts it.
    rest = str(mhc_restriction or "").strip()
    if rest and classify_allele_resolution(rest) not in {"class_only", "unknown"}:
        parsed_rest = mhcgnomes.parse(rest, raise_on_error=False)
        if isinstance(parsed_rest, (Gene, Class2Locus, Serotype)):
            rest_sp = (
                getattr(getattr(parsed_rest, "species", None), "name", "")
                if getattr(parsed_rest, "species_source", "") != "default"
                else ""
            )
            exact = {a for a in exact if _candidate_matches_restriction(a, parsed_rest, rest_sp)}
    return tuple(sorted(exact))


@cache
def extract_locus_set(
    *raw_sources: str,
    mhc_class: str = "",
) -> str:
    """Extract sorted ``;``-joined canonical locus-level tokens (``Gene`` / ``Class2Locus``).

    Preserves locus-tier MHC typing (e.g. ``Saha-UA;Saha-UB;Saha-UC;Saha-UD``,
    ``HLA-DR``, ``Gaga-BLB1;Gaga-BLB2``) separately from exact allele sets.
    Class-only tokens (``HLA class I``) and exact alleles are excluded.
    """
    hint = _normalize_class_hint(mhc_class)
    loci: set[str] = set()
    for raw in raw_sources:
        text = str(raw or "").strip()
        if not text:
            continue
        chunks = [c.strip() for c in _CLASS_SPLIT_RE.split(text) if c.strip()]
        tokens: list[str] = []
        for chunk in chunks:
            parsed_chunk = mhcgnomes.parse(chunk, raise_on_error=False)
            if isinstance(parsed_chunk, (Gene, Class2Locus)):
                tokens.append(chunk)
            elif " " in chunk:
                tokens.extend(part for part in _WHITESPACE_RE.split(chunk) if part)
            else:
                tokens.append(chunk)
        for tok in tokens:
            parsed = mhcgnomes.parse(tok, raise_on_error=False)
            if not isinstance(parsed, (Gene, Class2Locus)):
                continue
            tok_cls = _mhc_class_from_parsed(parsed)
            if hint in {"I", "II"} and tok_cls in {"I", "II"} and tok_cls != hint:
                continue
            loci.add(parsed.to_string())
    return ";".join(sorted(loci))


def _tighten_pool_allele_sets(
    out: pd.DataFrame,
    *,
    patterns_df: pd.DataFrame | None,
    pattern_codes: np.ndarray | None,
) -> pd.DataFrame:
    """Tighten study-pool or over-diploid typing-ambiguity bags via curated sample typing (#37).

    Never fabricates or contradicts existing typing: narrows a bag ONLY when:
    - the row currently carries a study-pool provenance (``pmid_class_pool`` /
      ``pmid_locus_pool`` / ``pmid_serotype_pool``) OR an over-diploid
      ``sample_allele_match`` (>2 alleles at a single-copy diploid gene), AND
    - ``patterns_df`` attributed the row to a curated sample arm with exact
      alleles that form a **strict subset** of the existing ``mhc_allele_set``
      (and are themselves diploid and compatible with class/species/restriction).
    """
    if (
        out.empty
        or patterns_df is None
        or patterns_df.empty
        or pattern_codes is None
        or len(pattern_codes) != len(out)
        or "mhc" not in patterns_df.columns
    ):
        return out

    from .bundle_tables import parse_allele_set
    from .curation import sample_mhc_candidates

    n_rows = len(out)
    aset_codes, aset_uniq = _encode_str_series(
        out["mhc_allele_set"] if "mhc_allele_set" in out.columns else None, n_rows
    )
    prov_codes, prov_uniq = _encode_str_series(
        out["mhc_allele_provenance"] if "mhc_allele_provenance" in out.columns else None, n_rows
    )
    pat_mhc_codes, pat_mhc_uniq = _encode_pattern_col(patterns_df, pattern_codes, "mhc", n_rows)

    aset_nonempty_u = np.array([v != "" for v in aset_uniq], dtype=bool)
    pat_nonempty_u = np.array([v != "" for v in pat_mhc_uniq], dtype=bool)
    eligible_prov_set = set(_STUDY_POOL_PROVENANCES) | {"sample_allele_match"}
    prov_eligible_u = np.array([v in eligible_prov_set for v in prov_uniq], dtype=bool)

    candidate_mask_arr = (
        aset_nonempty_u[aset_codes] & pat_nonempty_u[pat_mhc_codes] & prov_eligible_u[prov_codes]
    )
    if not candidate_mask_arr.any():
        return out

    pos = np.flatnonzero(candidate_mask_arr)
    sub_codes = pattern_codes[pos]
    n_sub = len(pos)

    encoded: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "existing_aset": (aset_codes[pos], aset_uniq),
        "existing_prov": (prov_codes[pos], prov_uniq),
        "mhc_class": _encode_str_series(
            out["mhc_class"] if "mhc_class" in out.columns else None, n_sub, pos=pos
        ),
        "mhc_species": _encode_str_series(
            out["mhc_species"] if "mhc_species" in out.columns else None, n_sub, pos=pos
        ),
        "mhc_restriction": _encode_str_series(
            out["mhc_restriction"] if "mhc_restriction" in out.columns else None, n_sub, pos=pos
        ),
        "attributed_sample_label": _encode_str_series(
            out["attributed_sample_label"] if "attributed_sample_label" in out.columns else None,
            n_sub,
            pos=pos,
        ),
        "pat_mhc": (pat_mhc_codes[pos], pat_mhc_uniq),
        "pat_ko": _encode_pattern_col(patterns_df, sub_codes, "condition_knockout_genes", n_sub),
        "pat_lbl": _encode_pattern_col(patterns_df, sub_codes, "sample_label", n_sub),
    }
    grp_codes, unique_df = _factorize_encoded_columns(encoded)

    tight_sets: list[str] = []
    tight_sizes: list[int] = []
    for row in unique_df.itertuples(index=False):
        cur_tokens = parse_allele_set(str(row.existing_aset))
        cur_prov = str(row.existing_prov)
        if len(cur_tokens) <= 1:
            tight_sets.append("")
            tight_sizes.append(0)
            continue
        if cur_prov == "sample_allele_match" and not _has_over_diploid_single_copy_gene(cur_tokens):
            tight_sets.append("")
            tight_sizes.append(0)
            continue
        if _is_class_ablated(
            str(row.mhc_class),
            str(row.pat_ko),
            sample_label=str(row.pat_lbl),
            attributed_sample_label=str(row.attributed_sample_label),
        ):
            tight_sets.append("")
            tight_sizes.append(0)
            continue
        cand = sample_mhc_candidates(str(row.pat_mhc))
        if not cand.exact:
            tight_sets.append("")
            tight_sizes.append(0)
            continue
        filtered = _filter_candidates_by_class_species_restriction(
            cand.exact,
            mhc_class=str(row.mhc_class),
            mhc_species=str(row.mhc_species),
            mhc_restriction=str(row.mhc_restriction),
        )
        if (
            filtered
            and len(filtered) < len(cur_tokens)
            and set(filtered) < set(cur_tokens)
            and not _has_over_diploid_single_copy_gene(filtered)
        ):
            tight_sets.append(";".join(filtered))
            tight_sizes.append(len(filtered))
        else:
            tight_sets.append("")
            tight_sizes.append(0)

    sizes_arr = np.asarray(tight_sizes, dtype=np.int64)[grp_codes]
    hit_mask = sizes_arr > 0
    if not hit_mask.any():
        return out

    sets_arr = np.asarray(tight_sets, dtype=object)[grp_codes]
    hit_pos = pos[hit_mask]
    aset_arr = aset_uniq[aset_codes]
    aset_arr[hit_pos] = sets_arr[hit_mask]
    out["mhc_allele_set"] = pd.Series(aset_arr, index=out.index, dtype="string")

    prov_arr = prov_uniq[prov_codes]
    prov_arr[hit_pos] = "curated_sample_typing"
    out["mhc_allele_provenance"] = pd.Series(prov_arr, index=out.index, dtype="string")

    if "mhc_allele_set_size" in out.columns:
        size_arr = (
            pd.to_numeric(out["mhc_allele_set_size"], errors="coerce")
            .fillna(0)
            .to_numpy(dtype=np.int64, copy=True)
        )
    else:
        size_arr = np.zeros(n_rows, dtype=np.int64)
    size_arr[hit_pos] = sizes_arr[hit_mask]
    out["mhc_allele_set_size"] = pd.Series(size_arr, index=out.index, dtype="int64")
    return out


def _predicted_restriction_mask(frame: pd.DataFrame) -> pd.Series:
    """Return boolean Series identifying non-monoallelic predicted-restriction rows (#1064, #1067).

    Shared by :func:`recover_bundle_allele_sets` and :func:`annotate_allele_set_quality`
    so predicted-restriction detection never drifts between bundle recovery and quality
    annotation. Curated monoallelic rows (``is_monoallelic=True``) are never flagged.
    """
    n = len(frame)
    if "is_monoallelic" in frame.columns:
        is_mono_arr = frame["is_monoallelic"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    else:
        is_mono_arr = np.zeros(n, dtype=bool)

    ev_pred = _series_str_lower_contains_mask(
        frame,
        "restriction_evidence",
        exact=("predicted",),
        substrings=("prediction", "statistically inferred"),
    )
    ev_blank_or_unknown = _series_str_lower_contains_mask(
        frame,
        "restriction_evidence",
        exact=("", "unknown"),
    )
    raw_ev_inferred = _series_str_lower_contains_mask(
        frame,
        "mhc_restriction_evidence_code",
        substrings=("statistically inferred", "prediction"),
    )
    if "is_predicted_restriction" in frame.columns:
        is_pred_col = (
            frame["is_predicted_restriction"].astype("boolean").fillna(False).to_numpy(dtype=bool)
        )
    else:
        is_pred_col = np.zeros(n, dtype=bool)

    mask = (~is_mono_arr) & (is_pred_col | ev_pred | (ev_blank_or_unknown & raw_ev_inferred))
    return pd.Series(mask, index=frame.index, dtype=bool)


def recover_bundle_allele_sets(
    obs: pd.DataFrame,
    *,
    patterns_df: pd.DataFrame | None = None,
    pattern_codes: np.ndarray | None = None,
    registry_path: Path | None = None,
) -> pd.DataFrame:
    """Non-destructively recover missing ``mhc_allele_set`` bags on MS observations.

    Operates strictly on rows where ``mhc_allele_set`` is currently empty and
    never overwrites ``mhc_restriction`` or ``allele_resolution``.

    Recovery priority (all guarded against MHC-ablating knockouts, HLA-null/low-
    endogenous hosts, engineered-MHC arms, and reported-restriction conflicts):
    1. ``host_mhc_types`` on blank-restriction rows with known ``mhc_class``
       (``sample_allele_match``).
    2. Attributed curated ``ms_samples.mhc`` from ``patterns_df``
       (``curated_sample_typing``).
    3. Curated reference cell-line genotypes from ``reference_mhc_genotypes.yaml``
       (``reference_cell_line_genotype``).
    4. Curated reference inbred/transgenic strain genotypes from
       ``reference_mhc_genotypes.yaml`` (``reference_strain_genotype``).
    """
    if obs.empty:
        return obs.copy()

    from .curation import sample_mhc_candidates

    # Shallow copy avoids duplicating 110 unchanged columns across 6M+ rows (#63);
    # every modified column below is replaced with a newly allocated Series.
    out = obs.copy(deep=False)
    n_rows = len(out)
    aset_codes, aset_uniq = _encode_str_series(
        out["mhc_allele_set"] if "mhc_allele_set" in out.columns else None, n_rows
    )
    prov_codes, prov_uniq = _encode_str_series(
        out["mhc_allele_provenance"] if "mhc_allele_provenance" in out.columns else None, n_rows
    )
    if "mhc_allele_set_size" in out.columns:
        existing_size = (
            pd.to_numeric(out["mhc_allele_set_size"], errors="coerce").fillna(0).astype("int64")
        )
        size_eq_1 = existing_size.to_numpy(dtype=np.int64) == 1
    else:
        existing_size = pd.Series(0, index=out.index, dtype="int64")
        size_eq_1 = np.zeros(n_rows, dtype=bool)

    is_pred_s = _predicted_restriction_mask(out)
    is_pred_arr = is_pred_s.to_numpy(dtype=bool)

    aset_empty_u = np.array([v == "" for v in aset_uniq], dtype=bool)
    prov_exact_u = np.array([v == "exact" for v in prov_uniq], dtype=bool)

    # #1067: Also recover/uncollapse predicted non-monoallelic rows that were
    # previously collapsed to (mhc_restriction, provenance="exact", size=1).
    collapsed_pred_arr = is_pred_arr & prov_exact_u[prov_codes] & size_eq_1
    unmatched_arr = aset_empty_u[aset_codes] | collapsed_pred_arr
    if not unmatched_arr.any():
        return _tighten_pool_allele_sets(out, patterns_df=patterns_df, pattern_codes=pattern_codes)

    pos = np.flatnonzero(unmatched_arr)
    n_sub = len(pos)

    has_patterns = (
        patterns_df is not None
        and not patterns_df.empty
        and pattern_codes is not None
        and len(pattern_codes) == n_rows
    )
    sub_codes = pattern_codes[pos] if has_patterns else None

    encoded: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "mhc_class": _encode_str_series(
            out["mhc_class"] if "mhc_class" in out.columns else None, n_sub, pos=pos
        ),
        "mhc_species": _encode_str_series(
            out["mhc_species"] if "mhc_species" in out.columns else None, n_sub, pos=pos
        ),
        "mhc_restriction": _encode_str_series(
            out["mhc_restriction"] if "mhc_restriction" in out.columns else None, n_sub, pos=pos
        ),
        "host_mhc_types": _encode_str_series(
            out["host_mhc_types"] if "host_mhc_types" in out.columns else None, n_sub, pos=pos
        ),
        "cell_line_name": _encode_str_series(
            out["cell_line_name"] if "cell_line_name" in out.columns else None, n_sub, pos=pos
        ),
        "cell_name": _encode_str_series(
            out["cell_name"] if "cell_name" in out.columns else None, n_sub, pos=pos
        ),
        "host": _encode_str_series(out["host"] if "host" in out.columns else None, n_sub, pos=pos),
        "attributed_sample_label": _encode_str_series(
            out["attributed_sample_label"] if "attributed_sample_label" in out.columns else None,
            n_sub,
            pos=pos,
        ),
        "pat_mhc": _encode_pattern_col(patterns_df, sub_codes, "mhc", n_sub),
        "pat_ko": _encode_pattern_col(patterns_df, sub_codes, "condition_knockout_genes", n_sub),
        "pat_ctx": _encode_pattern_col(patterns_df, sub_codes, "condition_mhc_context", n_sub),
        "pat_lbl": _encode_pattern_col(patterns_df, sub_codes, "sample_label", n_sub),
        "is_pred": (is_pred_arr[pos].astype(np.int32), np.array([False, True], dtype=object)),
    }
    grp_codes, unique_df = _factorize_encoded_columns(encoded)

    recovered_sets: list[str] = []
    recovered_provs: list[str] = []
    recovered_sizes: list[int] = []

    for row in unique_df.itertuples(index=False):
        m_cls = str(row.mhc_class)
        m_sp = str(row.mhc_species)
        m_rest = str(row.mhc_restriction)
        h_mhc = str(row.host_mhc_types)
        c_line = str(row.cell_line_name)
        c_name = str(row.cell_name)
        host_val = str(row.host)
        a_lbl = str(row.attributed_sample_label)
        p_mhc = str(row.pat_mhc)
        p_ko = str(row.pat_ko)
        p_ctx = str(row.pat_ctx)
        p_lbl = str(row.pat_lbl)
        is_pred_row = bool(row.is_pred)

        if _is_class_ablated(m_cls, p_ko, sample_label=p_lbl, attributed_sample_label=a_lbl):
            recovered_sets.append("")
            recovered_provs.append("")
            recovered_sizes.append(0)
            continue

        chosen_alleles: tuple[str, ...] = ()
        chosen_prov = ""

        # Tier 1: blank or predicted restriction with explicit host_mhc_types + known mhc_class.
        if (not m_rest or is_pred_row) and h_mhc and _normalize_class_hint(m_cls) in {"I", "II"}:
            parsed_h = parse_mhc_allele_list(h_mhc, mhc_class_hint=m_cls)
            filtered = _filter_candidates_by_class_species_restriction(
                parsed_h,
                mhc_class=m_cls,
                mhc_species=m_sp,
                mhc_restriction="",
            )
            if filtered:
                chosen_alleles = filtered
                chosen_prov = "sample_allele_match"

        # Do not let a predicted serotype/gene restriction narrow a real recovered
        # donor, cell-line, or strain genotype (#1068 review).
        filter_rest = "" if is_pred_row else m_rest

        # Tier 2: curated ms_samples.mhc from attributed study/arm.
        if not chosen_alleles and p_mhc:
            cand = sample_mhc_candidates(p_mhc)
            if cand.exact:
                filtered = _filter_candidates_by_class_species_restriction(
                    cand.exact,
                    mhc_class=m_cls,
                    mhc_species=m_sp,
                    mhc_restriction=filter_rest,
                )
                if filtered:
                    chosen_alleles = filtered
                    chosen_prov = "curated_sample_typing"

        # Tiers 3 & 4: reference genotypes — blocked on engineered/transfectant MHC contexts.
        if (
            not chosen_alleles
            and _normalize_class_hint(m_cls) in {"I", "II"}
            and not _is_engineered_mhc_context(p_ctx)
        ):
            for cell_candidate in (c_line, c_name):
                if not cell_candidate:
                    continue
                match = lookup_cell_line_genotype(
                    cell_candidate,
                    mhc_class=m_cls,
                    registry_path=registry_path,
                )
                if match is not None:
                    filtered = _filter_candidates_by_class_species_restriction(
                        match.reported_alleles,
                        mhc_class=m_cls,
                        mhc_species=m_sp,
                        mhc_restriction=filter_rest,
                    )
                    if not set(match.unresolved_alleles).isdisjoint(filtered):
                        break
                    if filtered:
                        chosen_alleles = filtered
                        chosen_prov = "reference_cell_line_genotype"
                        break

        if (
            not chosen_alleles
            and host_val
            and _normalize_class_hint(m_cls) in {"I", "II"}
            and not _is_engineered_mhc_context(p_ctx)
        ):
            strain_match = lookup_strain_genotype(
                host_val,
                mhc_class=m_cls,
                registry_path=registry_path,
            )
            if strain_match is not None:
                filtered = _filter_candidates_by_class_species_restriction(
                    strain_match.alleles,
                    mhc_class=m_cls,
                    mhc_species=m_sp,
                    mhc_restriction=filter_rest,
                )
                if filtered:
                    chosen_alleles = filtered
                    chosen_prov = "reference_strain_genotype"

        if chosen_alleles:
            recovered_sets.append(";".join(chosen_alleles))
            recovered_provs.append(chosen_prov)
            recovered_sizes.append(len(chosen_alleles))
        else:
            recovered_sets.append("")
            recovered_provs.append("")
            recovered_sizes.append(0)

    sizes_arr = np.asarray(recovered_sizes, dtype=np.int64)[grp_codes]
    hit_mask = sizes_arr > 0
    clear_pred_mask = collapsed_pred_arr[pos] & (~hit_mask)
    if not hit_mask.any() and not clear_pred_mask.any():
        return _tighten_pool_allele_sets(out, patterns_df=patterns_df, pattern_codes=pattern_codes)

    sets_arr = np.asarray(recovered_sets, dtype=object)[grp_codes]
    provs_arr = np.asarray(recovered_provs, dtype=object)[grp_codes]

    aset_arr = aset_uniq[aset_codes]
    prov_uniq_filled = np.where(prov_uniq == "", "unmatched", prov_uniq)
    prov_arr = prov_uniq_filled[prov_codes]
    size_arr = existing_size.to_numpy(dtype=np.int64, copy=True)

    if hit_mask.any():
        hit_pos = pos[hit_mask]
        aset_arr[hit_pos] = sets_arr[hit_mask]
        prov_arr[hit_pos] = provs_arr[hit_mask]
        size_arr[hit_pos] = sizes_arr[hit_mask]

    if clear_pred_mask.any():
        clear_pos = pos[clear_pred_mask]
        aset_arr[clear_pos] = ""
        prov_arr[clear_pos] = "unmatched"
        size_arr[clear_pos] = 0

    out["mhc_allele_set"] = pd.Series(aset_arr, index=out.index, dtype="string")
    out["mhc_allele_provenance"] = pd.Series(prov_arr, index=out.index, dtype="string")
    out["mhc_allele_set_size"] = pd.Series(size_arr, index=out.index, dtype="int64")
    return _tighten_pool_allele_sets(out, patterns_df=patterns_df, pattern_codes=pattern_codes)


_SINGLE_ALLELE_ATTRIBUTED_PROVENANCES: frozenset[str] = frozenset(
    {
        "exact",
        "reported_single_allele",
        "sample_serotype_match",
        "sample_locus_match",
        "pmid_locus_pool",
        "pmid_serotype_pool",
    }
)

_HOST_MHC_DERIVED_PROVENANCES: frozenset[str] = frozenset(
    {
        "sample_allele_match",
        "host_mhc_types",
        "",
    }
)

_REFERENCE_COMPLETE_PROVENANCES: frozenset[str] = frozenset(
    {
        "reference_cell_line_genotype",
        "inbred_strain_haplotype",
        "transgenic_mhc_construct",
    }
)


@cache
def _untyped_typing_resolution(
    *,
    mhc_restriction: str = "",
    mhc_class: str = "",
    locus_set: str = "",
    serotypes: str = "",
    host_mhc_types: str = "",
) -> str:
    """Classify typing resolution when no exact alleles are present in ``mhc_allele_set`` (#1055)."""
    rest = str(mhc_restriction or "").strip()
    parsed_rest = mhcgnomes.parse(rest, raise_on_error=False) if rest else None
    if str(serotypes or "").strip() or isinstance(parsed_rest, Serotype):
        return "serotype_only"
    class_hint = _normalize_class_hint(mhc_class)
    if str(host_mhc_types or "").strip():
        for chunk in _CLASS_SPLIT_RE.split(str(host_mhc_types)):
            c = chunk.strip()
            if not c:
                continue
            p = mhcgnomes.parse(c, raise_on_error=False)
            if isinstance(p, Serotype):
                tok_cls = _mhc_class_from_parsed(p)
                if class_hint in {"I", "II"} and tok_cls in {"I", "II"} and tok_cls != class_hint:
                    continue
                return "serotype_only"
    if str(locus_set or "").strip() or isinstance(parsed_rest, (Gene, Class2Locus)):
        return "locus_only"
    if isinstance(parsed_rest, MhcClass) or class_hint:
        return "class_only"
    return "unknown"


@cache
def _classify_allele_set_quality(
    allele_set: str,
    provenance: str,
    host_mhc_types: str,
    locus_set: str,
    mhc_class: str = "",
    mhc_restriction: str = "",
    serotypes: str = "",
    mhc_basis: str = "",
) -> tuple[str, str, str]:
    """Classify ``(mhc_typing_resolution, mhc_allele_set_completeness, allele_pairing_status)``."""
    from .bundle_tables import parse_allele_set

    tokens = parse_allele_set(allele_set)
    if not tokens:
        resolution = _untyped_typing_resolution(
            mhc_restriction=mhc_restriction,
            mhc_class=mhc_class,
            locus_set=locus_set,
            serotypes=serotypes,
            host_mhc_types=host_mhc_types,
        )
        return resolution, "untyped", "untyped"

    resolution = "single_allele" if len(tokens) == 1 else "multi_allele"
    class_hint = _normalize_class_hint(mhc_class)

    # Check pairing status, exact parsed validity, and per-gene diploid multiplicity.
    pairing_tags: set[str] = set()
    gene_counts: Counter[str] = Counter()
    all_parsed_exact = True
    for tok in tokens:
        parsed = mhcgnomes.parse(tok, raise_on_error=False)
        if not isinstance(parsed, (Allele, Pair)):
            all_parsed_exact = False
        if isinstance(parsed, Pair):
            pairing_tags.add("paired")
            gene_key = (
                f"{getattr(parsed.alpha, 'gene_name', '')}/{getattr(parsed.beta, 'gene_name', '')}"
            )
            gene_counts[gene_key] += 1
        elif parsed is not None and getattr(parsed, "is_class1", False):
            pairing_tags.add("class1")
            gene_name = str(getattr(parsed, "gene_name", "") or "")
            if gene_name:
                gene_counts[gene_name] += 1
        elif parsed is not None and getattr(parsed, "is_class2", False):
            sp_name = getattr(getattr(parsed, "species", None), "name", "")
            gene_name = str(getattr(parsed, "gene_name", "") or "")
            if (sp_name, gene_name) in _MONOMORPHIC_ALPHA_GENES:
                pairing_tags.add("monomorphic_alpha")
            else:
                # Chain presence cannot establish pairing, even for a
                # single alpha and beta. Locus labels have no chain type.
                pairing_tags.add(getattr(parsed, "class2_chain_type", None) or "other")
            if gene_name:
                gene_counts[gene_name] += 1
        else:
            pairing_tags.add("other")

    if pairing_tags == {"class1"}:
        pairing = "single_chain_class_i"
    elif pairing_tags == {"paired"}:
        pairing = "paired_alpha_beta"
    elif pairing_tags == {"monomorphic_alpha"}:
        pairing = "beta_only_inferred_monomorphic_alpha"
    elif pairing_tags == {"beta"}:
        pairing = "beta_only_ambiguous_alpha"
    elif pairing_tags == {"alpha"}:
        pairing = "alpha_only_ambiguous_beta"
    elif pairing_tags == {"alpha", "beta"}:
        pairing = "unpaired_alpha_beta"
    else:
        pairing = "mixed_pairing"

    # Completeness (#37, #1055):
    # 1. Over-diploid / study or cohort pool (>12 alleles, >2 alleles at any
    #    single-copy diploid classical MHC gene, or >2-per-locus study pool).
    # 2. Explicit partial_subset (e.g. A2+ screened donor or single-locus typing
    #    under a pan-class IP, declared via mhc_basis="partial_subset").
    # 3. Unresolved token in mhc_allele_set or same-class dropped token in
    #    host_mhc_types (never triggered on single-allele-attributed rows or
    #    valid non-IPD-accessioned mouse/chicken/mutant alleles).
    # 4. Otherwise complete.
    over_diploid = (
        len(tokens) > 12
        or _has_over_diploid_single_copy_gene(tokens)
        or (provenance in _STUDY_POOL_PROVENANCES and any(cnt > 2 for cnt in gene_counts.values()))
    )
    single_attributed = len(tokens) == 1 and provenance in _SINGLE_ALLELE_ATTRIBUTED_PROVENANCES
    if over_diploid:
        completeness = "pooled_or_over_diploid"
    elif (
        mhc_basis == "partial_subset"
        and not single_attributed
        and provenance not in _REFERENCE_COMPLETE_PROVENANCES
    ):
        completeness = "partial_subset"
    elif not all_parsed_exact:
        completeness = "partial_unresolved_tokens"
    else:
        has_dropped_host_token = False
        if host_mhc_types and provenance in _HOST_MHC_DERIVED_PROVENANCES and not single_attributed:
            for chunk in _CLASS_SPLIT_RE.split(host_mhc_types):
                c = chunk.strip()
                if not c:
                    continue
                p = mhcgnomes.parse(c, raise_on_error=False)
                if p is None:
                    has_dropped_host_token = True
                    break
                if isinstance(p, (Gene, Class2Locus, Serotype)):
                    tok_cls = _mhc_class_from_parsed(p)
                    if (
                        class_hint in {"I", "II"}
                        and tok_cls in {"I", "II"}
                        and tok_cls != class_hint
                    ):
                        continue
                    has_dropped_host_token = True
                    break
        completeness = "partial_unresolved_tokens" if has_dropped_host_token else "complete"

    return resolution, completeness, pairing


#: Backward-compatible alias for :func:`_classify_allele_set_quality`.
_classify_bag_quality = _classify_allele_set_quality


def refresh_allele_pairing_status(frame: pd.DataFrame) -> None:
    """Repair the former class II catch-all on a freshly loaded table (#1533).

    Limit parsing to distinct affected sets. Other quality dimensions can
    depend on host or condition evidence absent from a projected table.
    """
    field = "allele_pairing_status"
    if field not in frame or "mhc_allele_set" not in frame:
        return
    old = "beta_only_ambiguous_alpha"
    mask = frame[field].eq(old).fillna(False) & frame["mhc_allele_set"].notna()
    if not mask.any():
        return
    sets = frame.loc[mask, "mhc_allele_set"].astype("string")
    statuses = {s: _classify_allele_set_quality(s, "", "", "")[2] for s in sets.unique() if s}
    if set(statuses.values()) <= {old}:
        return
    if isinstance(frame[field].dtype, pd.CategoricalDtype):
        extra = sorted(set(statuses.values()).difference(frame[field].cat.categories))
        frame[field] = frame[field].cat.add_categories(extra)
    frame.loc[mask, field] = sets.map(statuses).fillna(old).to_numpy()


def annotate_allele_set_quality(
    obs: pd.DataFrame,
    *,
    patterns_df: pd.DataFrame | None = None,
    pattern_codes: np.ndarray | None = None,
) -> pd.DataFrame:
    """Attach typing-resolution, allele-set completeness, locus-tier, and restriction columns.

    Adds :data:`ALLELE_SET_QUALITY_COLUMNS`:
    - ``mhc_locus_set`` (sorted ``;``-joined locus tokens preserved separately from alleles)
    - ``mhc_typing_resolution`` (``single_allele`` / ``multi_allele`` / ``serotype_only`` /
      ``locus_only`` / ``class_only`` / ``unknown``)
    - ``mhc_allele_set_completeness`` (``complete`` / ``partial_subset`` /
      ``partial_unresolved_tokens`` / ``pooled_or_over_diploid`` / ``untyped``)
    - ``allele_pairing_status``
    - ``is_predicted_restriction`` (bool)
    """
    # Shallow copy avoids duplicating 110 unchanged columns across 6M+ rows (#63).
    out = obs.copy(deep=False)
    if out.empty:
        out["mhc_locus_set"] = pd.Series(dtype="string", index=out.index)
        out["mhc_typing_resolution"] = pd.Series(dtype="string", index=out.index)
        out["mhc_allele_set_completeness"] = pd.Series(dtype="string", index=out.index)
        out["allele_pairing_status"] = pd.Series(dtype="string", index=out.index)
        out["is_predicted_restriction"] = pd.Series(dtype=bool, index=out.index)
        return out

    n_rows = len(out)
    is_pred_series = _predicted_restriction_mask(out)
    is_pred_arr = is_pred_series.to_numpy(dtype=bool)

    # On untyped predicted-restriction rows (#1067), ignore the serotype merely
    # derived from the predicted allele so typing resolution stays class_only
    # unless host_mhc_types itself provides a serotype.
    sero_codes, sero_uniq = _encode_str_series(
        out["serotypes"] if "serotypes" in out.columns else None, n_rows
    )
    if is_pred_arr.any():
        empty_matches = np.flatnonzero(sero_uniq == "")
        if empty_matches.size > 0:
            empty_sero_code = int(empty_matches[0])
        else:
            empty_sero_code = len(sero_uniq)
            sero_uniq = np.append(sero_uniq, "")
        sero_codes = np.where(is_pred_arr, empty_sero_code, sero_codes).astype(np.int32, copy=False)

    has_patterns = (
        patterns_df is not None
        and not patterns_df.empty
        and pattern_codes is not None
        and len(pattern_codes) == n_rows
    )
    curated_mhc_enc = (
        _encode_pattern_col(patterns_df, pattern_codes, "mhc", n_rows)
        if has_patterns and "mhc" in patterns_df.columns
        else (np.zeros(n_rows, dtype=np.int32), np.array([""], dtype=object))
    )
    mhc_basis_enc = (
        _encode_pattern_col(patterns_df, pattern_codes, "mhc_basis", n_rows)
        if has_patterns and "mhc_basis" in patterns_df.columns
        else _encode_str_series(out["mhc_basis"] if "mhc_basis" in out.columns else None, n_rows)
    )

    encoded: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "aset": _encode_str_series(
            out["mhc_allele_set"] if "mhc_allele_set" in out.columns else None, n_rows
        ),
        "prov": _encode_str_series(
            out["mhc_allele_provenance"] if "mhc_allele_provenance" in out.columns else None, n_rows
        ),
        "rest": _encode_str_series(
            out["mhc_restriction"] if "mhc_restriction" in out.columns else None, n_rows
        ),
        "host_mhc": _encode_str_series(
            out["host_mhc_types"] if "host_mhc_types" in out.columns else None, n_rows
        ),
        "cls": _encode_str_series(out["mhc_class"] if "mhc_class" in out.columns else None, n_rows),
        "sero": (sero_codes, sero_uniq),
        "curated_mhc": curated_mhc_enc,
        "mhc_basis": mhc_basis_enc,
    }
    grp_codes, unique_df = _factorize_encoded_columns(encoded)

    loci_u: list[str] = []
    res_u: list[str] = []
    comp_u: list[str] = []
    pair_u: list[str] = []
    for row in unique_df.itertuples(index=False):
        locus = extract_locus_set(
            str(row.rest),
            str(row.host_mhc),
            str(row.curated_mhc),
            mhc_class=str(row.cls),
        )
        res, comp, pair = _classify_allele_set_quality(
            str(row.aset),
            str(row.prov),
            str(row.host_mhc),
            locus,
            mhc_class=str(row.cls),
            mhc_restriction=str(row.rest),
            serotypes=str(row.sero),
            mhc_basis=str(row.mhc_basis),
        )
        loci_u.append(locus)
        res_u.append(res)
        comp_u.append(comp)
        pair_u.append(pair)

    out["mhc_locus_set"] = _cat_from_group_values(loci_u, grp_codes)
    out["mhc_typing_resolution"] = _cat_from_group_values(res_u, grp_codes)
    out["mhc_allele_set_completeness"] = _cat_from_group_values(comp_u, grp_codes)
    out["allele_pairing_status"] = _cat_from_group_values(pair_u, grp_codes)
    out["is_predicted_restriction"] = is_pred_series
    return out


#: Backward-compatible alias for :func:`annotate_allele_set_quality`.
annotate_allele_bag_quality = annotate_allele_set_quality
