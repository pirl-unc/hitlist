"""Rebuild compact MS prediction reviews from pinned S1 typing, S2 forms and S3 calls.

Run from the checkout with the curation extra. This reads local sources only.
The output directory is separate from the registry so changes require review.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import re
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from openpyxl import load_workbook

from hitlist.curation_yaml import load_curation_yaml
from hitlist.scanner import scan_partitioned_tables


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _bulk_rows(path, pmid, digest):
    if _digest(path) != digest:
        raise ValueError("The full IEDB CSV does not match the reviewed snapshot")
    with TemporaryDirectory() as tmp:
        subset = Path(tmp) / "subset.csv"
        with (
            path.open(encoding="utf-8-sig", newline="") as src,
            subset.open("w", encoding="utf-8", newline="") as dst,
        ):
            reader = csv.reader(src)
            writer = csv.writer(dst)
            header = next(reader), next(reader)
            col = list(zip(*header, strict=True)).index(("Reference", "PMID"))
            writer.writerows(header)
            writer.writerows(row for row in reader if row and row[col] == str(pmid))
        return scan_partitioned_tables("iedb", subset)[0].to_pandas()


def _sheet(source, book, name, first):
    path = source / book["url"].rsplit("/", 1)[1]
    if _digest(path) != book["sha256"]:
        raise ValueError(f"Unexpected source digest for {name}")
    wb = load_workbook(path, read_only=True, data_only=True)
    try:
        yield from enumerate(wb[name].iter_rows(min_row=first, values_only=True), first)
    finally:
        wb.close()


def _typing(source, book):
    records = {}
    for sheet, offset in zip(book["sheets"], (2, 0), strict=True):
        for number, row in _sheet(source, book, sheet, 4):
            label, chains, candidates = row[offset : offset + 3]
            if not label:
                continue
            if label in records or not chains or not candidates:
                raise ValueError(f"Invalid typing at {sheet} row {number}")
            records[label] = {
                "source_sample": label,
                "typing_sheet": sheet,
                "typing_row": number,
                "typing_raw": chains,
                "predictor_list_raw": candidates,
            }
    return records


def _confidence(source, books, samples, review):
    """Keep every S2 row, even when no corresponding IEDB material is established."""
    validation = review["validation_sheet"]
    typing = defaultdict(list)
    for number, row in _sheet(source, books["typing"], validation, 4):
        if row[0]:
            typing[row[0].strip()].append((number, *row[1:3]))
    book = books["observations"]
    exceptions = []
    external = set()
    forms = []
    for role, sheet in (("discovery", book["sheet"]), ("validation", validation)):
        rows = _sheet(source, book, sheet, 2)
        if next(rows)[1][9:15] != (
            "PEP",
            "Score",
            "Delta score",
            "Localization prob",
            "Sequence",
            "Modified sequence",
        ):
            raise ValueError(f"Unexpected confidence headers in {sheet}")
        for number, row in rows:
            seq, names = row[:2]
            pep, score, delta, localization, base, modified = row[9:15]
            labels = names.split(", ")
            if (
                seq.upper() != base
                or not modified
                or len(labels) != len(set(labels))
                or not 0 <= pep <= 1
                or not review["localization_exclusive_min"] < localization <= 1
                or score < review["score_min"]
            ):
                raise ValueError(f"Invalid source form in {sheet} row {number}")
            if role == "validation":
                external.update(labels)
                if delta < review["delta_score_min"]:
                    exceptions.append(number)
            elif set(labels) - samples.keys() or delta < review["delta_score_min"]:
                raise ValueError(f"Unexpected discovery evidence at row {number}")
            forms.append(
                {
                    "form_id": f"{role}:{number}",
                    "source_form": seq,
                    "source_modified_sequence": modified,
                    "source_samples": names,
                    "source_pep": pep,
                    "source_score": score,
                    "source_delta_score": delta,
                    "source_localization_probability": localization,
                }
            )
    holds = {label for label in external if len(typing[label]) != 1}
    if (
        holds != set(review["validation_typing_holds"])
        or exceptions != review["validation_delta_exceptions"]
    ):
        raise ValueError("Validation exceptions changed")
    validation_samples = {}
    for label in sorted(external):
        if label in samples:
            raise ValueError(f"Cross-role sample collision for {label}")
        number, chains, candidates = ("", "", "") if label in holds else typing[label][0]
        validation_samples[label] = {
            "source_sample": label,
            "typing_sheet": validation,
            "typing_row": number,
            "typing_raw": chains,
            "predictor_list_raw": candidates,
        }
    return forms, validation_samples


def _material_matches(record):
    """Compare the entire submitted residue pattern with both S2 notations."""
    sequence = list(record["peptide"])
    for token in record["peptide_modifications"].split(";"):
        kind, site = token.split(":")
        if site[0] not in "STYM" or (site[0] == "M" and kind != "MULT"):
            return False
        sequence[int(site[1:]) - 1] += "(ox)" if site[0] == "M" else "(ph)"
    modified = re.sub(r"p([STY])", r"\1(ph)", record["source_modified_sequence"])
    return "_" + "".join(sequence) + "_" == modified


def _forms(source, books, samples):
    calls = {}
    pred = books["predictions"]
    for number, (seq, names, _) in _sheet(source, pred, pred["sheet"], 3):
        if seq in calls or not names:
            raise ValueError(f"Missing or duplicate prediction at row {number}")
        calls[seq] = number, names
    forms = defaultdict(list)
    observations = books["observations"]
    for number, row in _sheet(source, observations, observations["sheet"], 3):
        seq, raw_files = row[:2]
        labels = raw_files.split(", ")
        if (
            not re.fullmatch("[A-Zsty]+", seq)
            or seq.upper() != row[13]
            or len(labels) != len(set(labels))
            or set(labels) - samples.keys()
        ):
            raise ValueError(f"Invalid form or source label at row {number}")
        call_row, names = calls.pop(seq, ("", ""))
        positions = tuple(idx for idx, aa in enumerate(seq, 1) if aa.islower())
        forms[seq.upper()].append(
            (
                positions,
                {
                    "observation_row": str(number),
                    "source_form": seq,
                    "source_modified_sequence": row[14],
                    "source_samples": raw_files,
                    "prediction_row": str(call_row),
                    "predictions_raw": names,
                },
            )
        )
    if calls:
        raise ValueError("Prediction keys without a case-sensitive observation")
    return forms


def _review(rows, forms, study):
    if rows.assay_iri.duplicated().any() or rows.empty:
        raise ValueError("Expected one observation per assay IRI")
    keys = [
        "assay_iri",
        "cell_name",
        "peptide",
        "peptide_modifications",
        "mhc_restriction",
        "reported_mhc_name_raw",
        "mhc_restriction_evidence_code",
        "assay_location_in_reference",
    ]
    for field in (
        "source",
        "reference_iri",
        "mhc_class",
        "mhc_species",
        "assay_method",
        "qualitative_measurement",
    ):
        if not rows[field].eq(study[field]).fillna(False).all():
            raise ValueError(f"Unexpected {field} in input cohort")
    for record in rows[keys].sort_values("assay_iri").to_dict("records"):
        sequence = record["peptide"]
        # MULT may also encode oxidation. Only reported S/T/Y coordinates
        # take part in the comparison with the localized case-sensitive key.
        sites = []
        for token in record["peptide_modifications"].split(";"):
            site = re.fullmatch(r"(?:MULT|PHOS):([A-Z])(\d+)", token)
            if not site or sequence[int(site[2]) - 1 : int(site[2])] != site[1]:
                raise ValueError(f"Invalid modification in {record['assay_iri']}")
            if site[1] in "STY":
                sites.append(int(site[2]))
        candidates = forms[sequence]
        matches = [r for coords, r in candidates if coords == tuple(sorted(sites))]
        if len(matches) == 1:
            record.update(matches[0], match_status="site_matched")
        elif len(candidates) == 1:
            record["match_status"] = "base_only"
        else:
            record["match_status"] = "ambiguous_base" if candidates else "unmatched"
        record["material_match"] = len(matches) == 1 and _material_matches(record)
        yield record


def _write(output, target, records):
    path = output / target["file"]
    frame = pd.DataFrame(records).fillna("")
    raw = frame.to_csv(index=False, lineterminator="\n").encode()
    if path.suffix == ".gz":
        with (
            path.open("wb") as stream,
            gzip.GzipFile(fileobj=stream, filename="", mode="wb", mtime=0) as compressed,
        ):
            compressed.write(raw)
    else:
        path.write_bytes(raw)
    print(path.name, len(frame), _digest(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pmid", type=int)
    parser.add_argument("bulk_csv", type=Path)
    parser.add_argument("workbooks", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    registry = Path(__file__).resolve().parents[1] / "hitlist/data/ms_prediction_reviews.yaml"
    study = load_curation_yaml(str(registry))[args.pmid]
    books = study["workbooks"]
    samples = _typing(args.workbooks, books["typing"])
    forms = _forms(args.workbooks, books, samples)
    rows = _bulk_rows(args.bulk_csv, args.pmid, study["bulk_sha256"])
    args.output.mkdir(exist_ok=True, parents=True)
    confidence, external = _confidence(args.workbooks, books, samples, study["reanalysis"])
    _write(args.output, study["forms"], confidence)
    _write(args.output, study["samples"], (samples | external).values())
    _write(args.output, study["assays"], _review(rows, forms, study))


if __name__ == "__main__":
    main()
