"""One source of processing substrate identities for both sides of the export join."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq


def _identity_rows(frame: pd.DataFrame) -> Iterator[tuple[str, str, str]]:
    """Yield (dataset, reported ID, sequence) in source order, including blanks."""

    def text(name: str) -> pd.Series:
        if name not in frame:
            return pd.Series("", index=frame.index, dtype="string")
        return frame[name].astype("string").fillna("").str.strip()

    accession = text("substrate_uniprot")
    reported = accession.where(accession.ne(""), text("substrate_id"))
    return zip(text("dataset_id"), reported, text("substrate_sequence"), strict=True)


def _proteome(dataset: str) -> str:
    return f"processing_substrates:{dataset or 'unknown'}"


@dataclass
class SubstrateIndex:
    """Assign keys once across the entire source, independently of row group order.

    A unique accession keeps its name. When a name refers to multiple sequences,
    every variant gets a content suffix. Missing accessions use a content key.
    """

    references: pd.DataFrame
    keys: dict[tuple[str, str], dict[str, str]]

    @classmethod
    def read(cls, path: Path) -> SubstrateIndex:
        index = cls(pd.DataFrame(), {})
        if not path.is_file():
            return index
        pf = pq.ParquetFile(path)
        if "substrate_sequence" not in pf.schema_arrow.names:
            return index
        columns = [
            "dataset_id",
            "substrate_uniprot",
            "substrate_id",
            "substrate_sequence",
            "source_organism",
        ]
        species: dict[tuple[str, str, str], str] = {}
        for batch in pf.iter_batches(columns=[c for c in columns if c in pf.schema_arrow.names]):
            frame = batch.to_pandas()
            organisms = (
                frame["source_organism"].astype("string").fillna("").str.strip()
                if "source_organism" in frame
                else [""] * len(frame)
            )
            for key, organism in zip(_identity_rows(frame), organisms, strict=True):
                dataset, reported, sequence = key
                if not sequence:
                    continue
                known = species.get(key, "")
                if known and organism and known != organism:
                    raise ValueError(f"Conflicting substrate organisms for {dataset}/{reported}")
                species[key] = known or organism
                index.keys.setdefault((dataset, reported), {})[sequence] = ""

        rows = []
        used = set()
        for (dataset, reported), sequences in index.keys.items():
            proteome = _proteome(dataset)
            for sequence in sequences:
                protein_id = reported
                if not reported or len(sequences) > 1:
                    digest = hashlib.sha256(sequence.encode()).hexdigest()
                    protein_id = f"{reported}:{digest}" if reported else f"sub_{digest[:12]}"
                if (proteome, protein_id) in used:
                    raise ValueError(f"Conflicting generated substrate key {proteome}/{protein_id}")
                used.add((proteome, protein_id))
                sequences[sequence] = protein_id
                rows.append(
                    {
                        "proteome_id": proteome,
                        "protein_id": protein_id,
                        "sequence": sequence,
                        "sequence_length": len(sequence),
                        "species": species[dataset, reported, sequence],
                    }
                )
        index.references = pd.DataFrame(rows)
        return index

    def links(self, frame: pd.DataFrame) -> tuple[list[str], list[str]]:
        """Keep unlinked external IDs, but never claim a missing or ambiguous local FK."""
        proteomes: list[str] = []
        proteins: list[str] = []
        for dataset, reported, sequence in _identity_rows(frame):
            options = self.keys.get((dataset, reported), {})
            if sequence:
                protein = options[sequence]
            elif not reported or not options:
                proteomes.append("")
                proteins.append(reported)
                continue
            elif len(options) == 1:
                protein = next(iter(options.values()))
            else:
                raise ValueError(f"Ambiguous substrate without sequence for {dataset}/{reported}")
            proteomes.append(_proteome(dataset))
            proteins.append(protein)
        return proteomes, proteins
