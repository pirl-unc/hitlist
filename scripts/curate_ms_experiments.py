"""Rebuild reviewed MS experiment score and inventory tables from local inputs.

Run as python -m scripts.curate_ms_experiments. Requires Poppler's pdftotext.
Check all source pages visually before accepting new layouts or checksums.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
from scripts.curate_ms_predictions import _bulk_rows, _digest, _write

from hitlist.curation_yaml import load_curation_yaml
from hitlist.ligand_types import short_class_ii_mask


def _cells(page, layout):
    """Use only the reported form and experimental columns, never predictor scores."""
    words = [
        (float(w.attrib["xMin"]), float(w.attrib["yMin"]), w.text or "")
        for w in page.findall(".//{*}word")
    ]
    end, experiment, label, score = layout["bounds"]
    scores = sorted((y, t) for x, y, t in words if x > score and re.fullmatch(r"\d+(?:\.\d+)?", t))
    if len(scores) != layout["n_scores"]:
        raise ValueError("Unexpected number of score cells")

    def column(y, left, right):
        # Wrapped names in intervening columns shift the other baselines.
        # Require less than half the minimum row pitch (7.8 PDF points).
        return " ".join(t for x, v, t in sorted(words) if left <= x < right and abs(v - y) < 3.9)

    form = ""
    for index, (y, value) in enumerate(scores, 1):
        form = column(y, 0, end).replace(" ", "") or form
        yield index, form, int(column(y, experiment, label)), column(y, label, score), value


def _scores(study, pdf, assays):
    spec = study["scores"]
    if _digest(pdf) != spec["source_sha256"]:
        raise ValueError("Unexpected supplementary PDF")
    data = subprocess.check_output(["pdftotext", "-bbox", str(pdf), "-"])
    pages = ET.fromstring(data).findall(".//{*}page")
    excluded = short_class_ii_mask(assays)
    sites = assays.peptide_modifications.str.findall(r"\d+").map(lambda v: tuple(map(int, v)))
    seen = set()
    for key in (
        "source",
        "reference_iri",
        "mhc_species",
        "assay_method",
        "cell_name",
        "qualitative_measurement",
    ):
        if not assays[key].eq(study[key]).fillna(False).all():
            raise ValueError(f"Unexpected {key}")
    for number, layout in spec["pages"].items():
        for index, form, exp, sample, score in _cells(pages[number - 1], layout):
            sequence = re.sub(r"\(\+\d+\.\d+\)", "", form)
            positions = tuple(m.start() for m in re.finditer(r"\(\+", form))
            match = (
                assays.mhc_class.eq(layout["class"])
                & assays.assay_location_in_reference.eq("Table " + layout["table"])
                & assays.peptide.eq(sequence)
                & sites.map(lambda value, expected=positions: value == expected)
            )
            if match.sum() != 1 or len(positions) > 1:
                raise ValueError(f"Review material at page {number}, entry {index}")
            row = assays[match].iloc[0]
            seen.add(row.assay_iri)
            yield {
                "page": number,
                "score_row": index,
                "assay_iri": row.assay_iri,
                "mhc_class": row.mhc_class,
                "peptide": sequence,
                "peptide_modifications": row.peptide_modifications,
                "mhc_restriction": row.mhc_restriction,
                "reported_mhc_name_raw": row.reported_mhc_name_raw,
                "restriction_evidence": row.restriction_evidence,
                "mhc_restriction_evidence_code": row.mhc_restriction_evidence_code,
                "source_form": form,
                "experiment": exp,
                "sample_raw": sample,
                "score_raw": score,
                "exclusion_reason": "short_class_ii_ms" if excluded.loc[row.name] else "",
            }
    if len(assays) != len(seen):
        raise ValueError("Some deposited assays do not have a unique source identity")


def _inventory(study, sdrf, pages):
    spec = study["inventory"]
    if _digest(sdrf) != spec["source_sha256"]:
        raise ValueError("Unexpected SDRF")
    project = study["experiments"][spec["experiment"]]["project"]
    raw = {}
    for page in pages:
        for file in json.loads(page.read_bytes()):
            if project not in file["projectAccessions"]:
                raise ValueError("Wrong project")
            if file["fileCategory"]["value"] == "RAW":
                name = file["fileName"]
                if name in raw:
                    raise ValueError(f"Duplicate raw file {name}")
                raw[name] = file["accession"]
    columns = {
        "source name": "source_name",
        "characteristics[biological replicate]": "biological_replicate",
        "comment[technical replicate]": "technical_replicate",
        "comment[fraction identifier]": "fraction_id",
        "comment[data file]": "raw_file",
        "characteristics[treatment]": "treatment_raw",
        "characteristics[antibody enrichment]": "capture_clone",
        "characteristics[mhc protein complex]": "complex_raw",
        "comment[instrument]": "instrument_raw",
    }
    df = pd.read_csv(sdrf, sep="\t", dtype=str, keep_default_na=False)[list(columns)].rename(
        columns=columns
    )
    if not df.raw_file.is_unique or set(df.raw_file) != raw.keys():
        raise ValueError("SDRF and PRIDE raw files differ")
    df["file_accession"] = df.raw_file.map(raw)
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pmid", type=int)
    parser.add_argument("bulk", type=Path)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("sdrf", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("inventory", nargs="+", type=Path)
    args = parser.parse_args()
    registry = Path(__file__).resolve().parents[1] / "hitlist/data/ms_experiment_reviews.yaml"
    study = load_curation_yaml(str(registry))[args.pmid]
    assays = _bulk_rows(args.bulk, args.pmid, study["bulk_sha256"])
    args.output.mkdir(exist_ok=True, parents=True)
    _write(args.output, study["scores"], _scores(study, args.pdf, assays))
    _write(args.output, study["inventory"], _inventory(study, args.sdrf, args.inventory))


if __name__ == "__main__":
    main()
