"""Find observed cancer ligands with a single substitution from a host reference."""

import hashlib
import json
import re
from pathlib import Path

import pandas as pd

from .aggregate import attribute_peptides
from .curation import normalize_species
from .dataset import dataset_path
from .downloads import data_dir, lookup_proteome
from .host_flanks import build_primary_flanks_table, load_proteomes
from .mappings import mappings_meta_path
from .observations import _index_snapshot, load_observations
from .proteome import DEFAULT_FLANK, ProteomeIndex

_AA = "ACDEFGHIKLMNPQRSTVWY"
_ISOBARIC_IL = frozenset({"I", "L"})
_MUTATION = re.compile(rf"([^:,\s]+):([{_AA}])([1-9][0-9]*)([{_AA}])")
_COLUMNS = [
    "peptide",
    "wt_peptide",
    "gene",
    "gene_id",
    "protein_id",
    "proteome_id",
    "mutation",
    "protein_position",
    "ref_aa",
    "alt_aa",
    "is_isobaric_il",
    "mutation_offset",
    "n_flank",
    "c_flank",
    "n_rows",
    "n_pmids",
    "n_ex_vivo_observations",
    "n_cell_line_observations",
    "n_healthy_observations",
    "n_healthy_pmids",
    "n_healthy_vital_organ_observations",
    "ms_vital_organs",
    "n_monoallelic_observations",
    "n_endogenous_observations",
    "n_engineered_antigen_observations",
    "alleles",
    "is_cedar_mutant",
    "cedar_mutation_raw",
    "wt_n_rows",
    "wt_n_healthy_observations",
    "wt_n_healthy_vital_organ_observations",
    "wt_ms_vital_organs",
    "wt_alleles",
]
_REQUESTED_ALLELE_COLUMNS = [
    "ms_attribution_tier",
    "n_exact_mhc_observations",
    "ms_exact_mhc_alleles",
    "n_donor_set_observations",
    "ms_donor_set_alleles",
]
_FLAGS = [
    "src_ex_vivo",
    "src_cell_line",
    "src_healthy_tissue",
    "src_healthy_thymus",
    "src_healthy_reproductive",
    "src_healthy_reproductive_female",
    "src_healthy_reproductive_male",
]
_EVIDENCE = [
    "peptide",
    "pmid",
    "mhc_restriction",
    "mhc_allele_provenance",
    "mhc_allele_set",
    "is_monoallelic",
    "is_ms_observation",
    "mhc_species",
    "source_tissue",
    "src_cancer",
    "antigen_expression_mode",
    "epitope_mutation_raw",
    *_FLAGS,
]


def _reference(species, proteome_id):
    registry = load_proteomes(compute_if_missing=True)
    ref = registry.loc[registry.proteome_id.eq(proteome_id)]
    if len(ref) != 1 or normalize_species(ref.iloc[0].species).removesuffix(
        " familiaris"
    ) != species.removesuffix(" familiaris"):
        raise ValueError(f"No unique {species} reference for {proteome_id!r}")
    row = ref.iloc[0]
    if row.fasta_path:
        snap_candidate = dataset_path(str(row.fasta_path), root=data_dir())
        path = snap_candidate if snap_candidate.is_file() else data_dir() / Path(row.fasta_path)
        if row.sha256:
            with path.open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != row.sha256:
                    raise ValueError(f"Reference FASTA digest mismatch: {path}")
        return ProteomeIndex.from_fasta(path, verbose=False)
    config = lookup_proteome(proteome_id, allow_network=False)
    if not config or config.get("kind") != "ensembl":
        raise ValueError(f"No indexed reference sequence source for {proteome_id}")
    meta_path = mappings_meta_path()
    contract = (
        json.loads(meta_path.read_text())["contract"]
        if meta_path.is_file()
        else {"release": config.get("release", 112)}
    )
    return ProteomeIndex.from_ensembl(
        species=config["species"],
        release=contract["release"],
        gene_biotypes=contract.get("ensembl_gene_biotypes"),
        verbose=False,
        fetch_missing=False,
    )


def _requested_contexts(index, mutations, lengths):
    requests = set()
    for token in mutations:
        match = _MUTATION.fullmatch(token.strip())
        if not match or match[2] == match[4]:
            raise ValueError(f"Expected GENE:R123H substitution, got {token!r}")
        gene, ref, position, alt = match.groups()
        requests.add((gene.upper(), int(position) - 1, ref, alt))
    for protein, sequence in index.proteins.items():
        gene = index.protein_meta[protein].get("gene_name", "").upper()
        for symbol, site, ref, alt in requests:
            if gene != symbol or sequence[site : site + 1] != ref:
                continue
            for length in lengths:
                for start in range(
                    max(0, site - length + 1), min(site, len(sequence) - length) + 1
                ):
                    wt = sequence[start : start + length]
                    offset = site - start
                    yield wt[:offset] + alt + wt[offset + 1 :], wt, protein, start, offset


def _il_seed_variants(seed: str) -> list[str]:
    """Enumerate all I/L combinations of a short reference-index seed."""
    variants = [""]
    for aa in seed:
        if aa in _ISOBARIC_IL:
            variants = [prefix + alt for prefix in variants for alt in ("I", "L")]
        else:
            variants = [prefix + aa for prefix in variants]
    return variants


def _has_reference_il_match(index, peptide: str) -> bool:
    """Return True if ``peptide`` matches any host-reference peptide up to I <-> L."""
    if not index.lengths:
        return False
    seed_len = min(index.lengths)
    if len(peptide) < seed_len:
        return False
    target_il = peptide.replace("I", "L")
    pep_len = len(peptide)
    for seed in _il_seed_variants(peptide[:seed_len]):
        for protein, start in index.lookup(seed):
            candidate = index.proteins[protein][start : start + pep_len]
            if len(candidate) == pep_len and candidate.replace("I", "L") == target_il:
                return True
    return False


def _discovered_contexts(index, peptides, *, exclude_isobaric_il=False):
    for peptide in peptides:
        if exclude_isobaric_il and _has_reference_il_match(index, peptide):
            continue
        for offset, alt in enumerate(peptide):
            for ref in _AA:
                if ref == alt:
                    continue
                if exclude_isobaric_il and {ref, alt} == _ISOBARIC_IL:
                    continue
                wt = peptide[:offset] + ref + peptide[offset + 1 :]
                for protein, start in index.lookup(wt):
                    yield peptide, wt, protein, start, offset


def _contexts(index, candidates, proteome_id):
    rows = []
    il_match_cache: dict[str, bool] = {}
    for peptide, wt, protein, start, offset in candidates:
        meta = index.protein_meta[protein]
        ref_aa = wt[offset]
        alt_aa = peptide[offset]
        is_direct_il = {ref_aa, alt_aa} == _ISOBARIC_IL
        if not is_direct_il:
            has_wt_il = il_match_cache.get(peptide)
            if has_wt_il is None:
                has_wt_il = _has_reference_il_match(index, peptide)
                il_match_cache[peptide] = has_wt_il
        else:
            has_wt_il = True
        rows.append(
            {
                **meta,
                "peptide": peptide,
                "wt_peptide": wt,
                "protein_id": protein,
                "proteome_id": proteome_id,
                "position": start,
                "mutation_offset": offset,
                "protein_position": start + offset + 1,
                "mutation": f"{ref_aa}{start + offset + 1}{alt_aa}",
                "ref_aa": ref_aa,
                "alt_aa": alt_aa,
                "is_isobaric_il": is_direct_il or has_wt_il,
                "n_flank": index.proteins[protein][max(0, start - DEFAULT_FLANK) : start],
                "c_flank": index.proteins[protein][
                    start + len(wt) : start + len(wt) + DEFAULT_FLANK
                ],
            }
        )
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    # Resolve isoform ties within each substitution and gene; distinct plausible
    # WT origins are separate candidates, including ambiguous paralogs.
    selected = []
    for _, group in frame.groupby(
        ["wt_peptide", "gene_name", "gene_id", "mutation"], dropna=False, sort=False
    ):
        primary = build_primary_flanks_table(group)
        selected.append(
            group.merge(primary[["peptide", "protein_id", "position"]]).drop_duplicates()
        )
    return pd.concat(selected, ignore_index=True).rename(columns={"gene_name": "gene"})


def _summaries(frame, species, *, mhc_class=None, requested_alleles=None):
    if frame.empty:
        return {}
    attribution = attribute_peptides(
        frame.peptide.unique(),
        frame,
        requested_alleles=requested_alleles,
        mhc_class=mhc_class,
        mhc_species=species,
        summarize=True,
    ).set_index("peptide")
    results = {}
    for pep, group in frame.groupby("peptide", observed=True):
        summary = attribution.loc[pep]
        healthy = group.reindex(columns=_FLAGS[2:], fill_value=False).fillna(False).any(axis=1)
        entry = {
            "n_rows": len(group),
            "n_pmids": group.pmid.nunique(),
            "n_ex_vivo_observations": int(group.src_ex_vivo.sum()),
            "n_cell_line_observations": int(group.src_cell_line.sum()),
            "n_healthy_observations": int(healthy.sum()),
            "n_healthy_pmids": group.loc[healthy, "pmid"].nunique(),
            "n_healthy_vital_organ_observations": int(summary.n_healthy_vital_organ_observations),
            "ms_vital_organs": summary.ms_vital_organs,
            "n_monoallelic_observations": summary.n_monoallelic_observations,
            "n_endogenous_observations": summary.n_endogenous_observations,
            "n_engineered_antigen_observations": summary.n_engineered_antigen_observations,
            "alleles": summary.ms_alleles,
            "is_cedar_mutant": bool(summary.is_cedar_mutant),
            "cedar_mutation_raw": summary.cedar_mutation_raw,
        }
        if requested_alleles is not None:
            entry.update(
                {
                    "ms_attribution_tier": summary.ms_attribution_tier,
                    "n_exact_mhc_observations": int(summary.n_exact_mhc_observations),
                    "ms_exact_mhc_alleles": summary.ms_exact_mhc_alleles,
                    "n_donor_set_observations": int(summary.n_donor_set_observations),
                    "ms_donor_set_alleles": summary.ms_donor_set_alleles,
                }
            )
        results[pep] = entry
    return results


@_index_snapshot
def find_mutant_ligands(
    mutations=None,
    *,
    min_pmids=2,
    species="Homo sapiens",
    proteome_id=None,
    mhc_class=None,
    requested_alleles=None,
    exclude_healthy=None,
    exclude_isobaric_il=None,
    endogenous_only=False,
    exclude_peptides=(),
    length_min=8,
    length_max=25,
    package=None,
):
    """Find observed one-substitution ligands in a host cancer reference (#1014, #1029).

    Discovery requires cancer observations in at least ``min_pmids`` distinct
    studies, excludes peptides observed in healthy tissue by default, and
    excludes MS-indistinguishable isobaric ``I <-> L`` matches by default
    (``exclude_isobaric_il=True`` in discovery mode, ``False`` in targeted
    mutation mode; every row carries ``is_isobaric_il``, which is True for both
    direct ``I <-> L`` substitutions and peptides whose ``I/L``-collapsed
    sequence matches any wild-type host-reference peptide). When
    ``endogenous_only=True``, retains peptides with reviewed endogenous
    observations or unreviewed ``src_ex_vivo`` observations lacking engineered
    antigen observations. A mutation list (``GENE:R123H``) looks up individual
    observations, including engineered models. Both modes exclude exact
    host-reference matches. Pass ``package=`` (or set
    ``HITLIST_EVIDENCE_PACKAGE``) to pin observations and proteome lookups to a
    verified evidence package.
    """
    if min_pmids < 1 or not 7 <= length_min <= length_max:
        raise ValueError("Require min_pmids >= 1 and 7 <= length_min <= length_max")
    species = normalize_species(species)
    if species not in {"Homo sapiens", "Mus musculus", "Canis lupus", "Canis lupus familiaris"}:
        raise ValueError("Cancer ligand discovery supports human, mouse and dog host references")
    out_columns = (
        [*_COLUMNS, *_REQUESTED_ALLELE_COLUMNS] if requested_alleles is not None else list(_COLUMNS)
    )
    proteome_id = proteome_id or ("Canis lupus" if species == "Canis lupus familiaris" else species)
    index = _reference(species, proteome_id)
    if length_min < min(index.lengths):
        raise ValueError("Minimum ligand length is shorter than the reference index seed")
    excluded = {exclude_peptides} if isinstance(exclude_peptides, str) else set(exclude_peptides)
    drop_isobaric_il = (
        mutations is None if exclude_isobaric_il is None else bool(exclude_isobaric_il)
    )
    query = {"species": species, "length_min": length_min, "length_max": length_max}
    if mhc_class is not None:
        query["mhc_class"] = mhc_class
    if mutations is None:
        cohort = load_observations(**query, columns=["peptide", "pmid", "src_cancer"])
        counts = (
            cohort.loc[cohort.src_cancer.fillna(False)]
            .groupby("peptide", observed=True)
            .pmid.nunique()
        )
        peptides = [
            p
            for p in counts[counts >= min_pmids].index
            if p not in excluded and re.fullmatch(f"[{_AA}]+", p) and not index.lookup(p)
        ]
        contexts = _discovered_contexts(index, peptides, exclude_isobaric_il=drop_isobaric_il)
    else:
        tokens = mutations.split(",") if isinstance(mutations, str) else mutations
        contexts = _requested_contexts(index, tokens, range(length_min, length_max + 1))
    contexts = list(contexts)
    if not contexts:
        return pd.DataFrame(columns=out_columns)
    peptides = sorted({seq for mutant, wt, *_ in contexts for seq in (mutant, wt)})
    evidence = load_observations(**query, peptide=peptides, columns=_EVIDENCE)
    observed = set(evidence.peptide) - excluded
    if mutations is not None:
        observed = {p for p in observed if not index.lookup(p)}
    matches = _contexts(index, (c for c in contexts if c[0] in observed), proteome_id)
    if not matches.empty and drop_isobaric_il:
        matches = matches[~matches["is_isobaric_il"]].reset_index(drop=True)
    if matches.empty:
        return pd.DataFrame(columns=out_columns)
    summaries = _summaries(
        evidence, species, mhc_class=mhc_class, requested_alleles=requested_alleles
    )
    require_healthy_absence = mutations is None if exclude_healthy is None else exclude_healthy
    rows = []
    for row in matches.to_dict("records"):
        stats = summaries.get(row["peptide"])
        if stats is None or (require_healthy_absence and stats["n_healthy_observations"]):
            continue
        if endogenous_only and not (
            stats["n_endogenous_observations"]
            or (stats["n_ex_vivo_observations"] and not stats["n_engineered_antigen_observations"])
        ):
            continue
        wt = summaries.get(row["wt_peptide"], {})
        rows.append(
            {
                **row,
                **stats,
                "wt_n_rows": wt.get("n_rows", 0),
                "wt_n_healthy_observations": wt.get("n_healthy_observations", 0),
                "wt_n_healthy_vital_organ_observations": wt.get(
                    "n_healthy_vital_organ_observations", 0
                ),
                "wt_ms_vital_organs": wt.get("ms_vital_organs", ""),
                "wt_alleles": wt.get("alleles", ""),
            }
        )
    return pd.DataFrame(rows, columns=out_columns).sort_values(
        ["n_pmids", "peptide", "gene", "mutation", "protein_id"],
        ascending=[False, True, True, True, True],
        ignore_index=True,
    )
