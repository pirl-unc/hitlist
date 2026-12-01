"""Find observed cancer ligands with a single substitution from a host reference."""

import hashlib
import json
import re
from pathlib import Path

import pandas as pd

from .aggregate import attribute_peptides
from .curation import normalize_species
from .dataset import dataset_snapshot
from .downloads import data_dir, lookup_proteome
from .host_flanks import build_primary_flanks_table, load_proteomes
from .mappings import mappings_meta_path
from .observations import load_observations
from .proteome import DEFAULT_FLANK, ProteomeIndex

_AA = "ACDEFGHIKLMNPQRSTVWY"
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
    "mutation_offset",
    "n_flank",
    "c_flank",
    "n_rows",
    "n_pmids",
    "n_ex_vivo_observations",
    "n_cell_line_observations",
    "n_healthy_observations",
    "n_healthy_pmids",
    "n_monoallelic_observations",
    "n_endogenous_observations",
    "n_engineered_antigen_observations",
    "alleles",
    "is_cedar_mutant",
    "cedar_mutation_raw",
    "wt_n_rows",
    "wt_n_healthy_observations",
    "wt_alleles",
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
    "src_cancer",
    "antigen_expression_mode",
    "epitope_mutation_raw",
    *_FLAGS,
]


def _reference(species, proteome_id):
    registry = load_proteomes()
    ref = registry.loc[registry.proteome_id.eq(proteome_id)]
    if len(ref) != 1 or normalize_species(ref.iloc[0].species).removesuffix(
        " familiaris"
    ) != species.removesuffix(" familiaris"):
        raise ValueError(f"No unique {species} reference for {proteome_id!r}")
    row = ref.iloc[0]
    if row.fasta_path:
        path = data_dir() / Path(row.fasta_path)
        if row.sha256:
            with path.open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != row.sha256:
                    raise ValueError(f"Reference FASTA digest mismatch: {path}")
        return ProteomeIndex.from_fasta(path, verbose=False)
    config = lookup_proteome(proteome_id, allow_network=False)
    if not config or config.get("kind") != "ensembl":
        raise ValueError(f"No indexed reference sequence source for {proteome_id}")
    contract = json.loads(mappings_meta_path().read_text())["contract"]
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


def _discovered_contexts(index, peptides):
    for peptide in peptides:
        for offset, alt in enumerate(peptide):
            for ref in _AA:
                if ref != alt:
                    wt = peptide[:offset] + ref + peptide[offset + 1 :]
                    for protein, start in index.lookup(wt):
                        yield peptide, wt, protein, start, offset


def _contexts(index, candidates, proteome_id):
    rows = []
    for peptide, wt, protein, start, offset in candidates:
        meta = index.protein_meta[protein]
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
                "mutation": f"{wt[offset]}{start + offset + 1}{peptide[offset]}",
                "ref_aa": wt[offset],
                "alt_aa": peptide[offset],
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


def _summaries(frame, species):
    if frame.empty:
        return {}
    attribution = attribute_peptides(
        frame.peptide.unique(), frame, mhc_class=None, mhc_species=species, summarize=True
    ).set_index("peptide")
    results = {}
    for pep, group in frame.groupby("peptide", observed=True):
        summary = attribution.loc[pep]
        healthy = group.reindex(columns=_FLAGS[2:], fill_value=False).fillna(False).any(axis=1)
        claims = group.get("epitope_mutation_raw", pd.Series(dtype=str)).dropna()
        raw = ";".join(sorted({str(x) for x in claims if str(x).strip()}))
        results[pep] = {
            "n_rows": len(group),
            "n_pmids": group.pmid.nunique(),
            "n_ex_vivo_observations": int(group.src_ex_vivo.sum()),
            "n_cell_line_observations": int(group.src_cell_line.sum()),
            "n_healthy_observations": int(healthy.sum()),
            "n_healthy_pmids": group.loc[healthy, "pmid"].nunique(),
            "n_monoallelic_observations": summary.n_monoallelic_observations,
            "n_endogenous_observations": summary.n_endogenous_observations,
            "n_engineered_antigen_observations": summary.n_engineered_antigen_observations,
            "alleles": summary.ms_alleles,
            "is_cedar_mutant": bool(raw),
            "cedar_mutation_raw": raw,
        }
    return results


@dataset_snapshot()
def find_mutant_ligands(
    mutations=None,
    *,
    min_pmids=2,
    species="Homo sapiens",
    proteome_id=None,
    exclude_healthy=None,
    exclude_peptides=(),
    length_min=8,
    length_max=25,
):
    """Find observed one-substitution ligands in a host cancer reference.

    Discovery requires cancer observations in at least min_pmids distinct studies
    and excludes peptides observed in healthy tissue by default. A mutation list
    (GENE:R123H) looks up individual observations, including engineered models.
    Both modes exclude exact host-reference matches. Protein coordinates are
    one-based and mutation_offset is zero-based within the ligand. The sequence
    match alone does not establish a somatic mutation.
    """
    if min_pmids < 1 or not 7 <= length_min <= length_max:
        raise ValueError("Require min_pmids >= 1 and 7 <= length_min <= length_max")
    species = normalize_species(species)
    if species not in {"Homo sapiens", "Mus musculus", "Canis lupus", "Canis lupus familiaris"}:
        raise ValueError("Cancer ligand discovery supports human, mouse and dog host references")
    proteome_id = proteome_id or ("Canis lupus" if species == "Canis lupus familiaris" else species)
    index = _reference(species, proteome_id)
    if length_min < min(index.lengths):
        raise ValueError("Minimum ligand length is shorter than the reference index seed")
    excluded = {exclude_peptides} if isinstance(exclude_peptides, str) else set(exclude_peptides)
    query = {"species": species, "length_min": length_min, "length_max": length_max}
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
        contexts = _discovered_contexts(index, peptides)
    else:
        tokens = mutations.split(",") if isinstance(mutations, str) else mutations
        contexts = _requested_contexts(index, tokens, range(length_min, length_max + 1))
    contexts = list(contexts)
    if not contexts:
        return pd.DataFrame(columns=_COLUMNS)
    peptides = sorted({seq for mutant, wt, *_ in contexts for seq in (mutant, wt)})
    evidence = load_observations(**query, peptide=peptides, columns=_EVIDENCE)
    observed = set(evidence.peptide) - excluded
    if mutations is not None:
        observed = {p for p in observed if not index.lookup(p)}
    matches = _contexts(index, (c for c in contexts if c[0] in observed), proteome_id)
    if matches.empty:
        return pd.DataFrame(columns=_COLUMNS)
    summaries = _summaries(evidence, species)
    require_healthy_absence = mutations is None if exclude_healthy is None else exclude_healthy
    rows = []
    for row in matches.to_dict("records"):
        stats = summaries.get(row["peptide"])
        if stats is None or (require_healthy_absence and stats["n_healthy_observations"]):
            continue
        wt = summaries.get(row["wt_peptide"], {})
        rows.append(
            {
                **row,
                **stats,
                "wt_n_rows": wt.get("n_rows", 0),
                "wt_n_healthy_observations": wt.get("n_healthy_observations", 0),
                "wt_alleles": wt.get("alleles", ""),
            }
        )
    return pd.DataFrame(rows, columns=_COLUMNS).sort_values(
        ["n_pmids", "peptide", "gene", "mutation", "protein_id"],
        ascending=[False, True, True, True, True],
        ignore_index=True,
    )
