"""Shared loaders for non-bundled external CC-BY 4.0 CD8+ T-cell screens (#1711).

All study metadata, pinned URLs, byte sizes, SHA-256 digests, and per-study
exclusion contracts live declaratively in ``hitlist/data/tcell_sources.yaml``
(#986). External datasets are never bundled into PyPI wheels or sdists.
"""

from __future__ import annotations

import csv
import hashlib
import io
import re
import zipfile
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .curation_yaml import load_curation_yaml
from .mhc_genotypes import normalize_mhc_token
from .tcell_immunogenicity import (
    TASK,
    compute_wt_mutant_diff,
)
from .tcell_peptides import CANONICAL_PEPTIDE

TCELL_SOURCES_PATH = Path(__file__).parent / "data" / "tcell_sources.yaml"

_JCI_HLA_RE = re.compile(r"^[ABC]\*\d{2}:\d{2}$")
_IMPROVE_HLA_RE = re.compile(r"^HLA-([ABC])(\d{2,3}:\d{2,3})$")


def load_tcell_sources_registry(path: Path | str | None = None) -> dict[str, Any]:
    """Load the declarative external T-cell source registry YAML."""
    return load_curation_yaml(path or TCELL_SOURCES_PATH)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _verify_file_pin(
    path: Path,
    *,
    expected_sha256: str | None = None,
    expected_size: int | None = None,
    verify_pin: bool = True,
) -> None:
    if not verify_pin:
        return
    if expected_size is not None:
        actual_size = path.stat().st_size
        if actual_size != expected_size:
            raise ValueError(
                f"Source size differs for {path.name}: expected {expected_size}, got {actual_size}"
            )
    if expected_sha256 is not None:
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                digest.update(chunk)
        actual_sha = digest.hexdigest()
        if actual_sha != expected_sha256:
            raise ValueError(
                f"Source SHA-256 differs for {path.name}: expected {expected_sha256}, got {actual_sha}"
            )


def _normalize_improve_hla(raw: str) -> str:
    text = (raw or "").strip()
    m = _IMPROVE_HLA_RE.fullmatch(text)
    if m:
        text = f"HLA-{m.group(1)}*{m.group(2)}"
    norm = normalize_mhc_token(text)
    if not norm.is_exact_molecule or not norm.canonical:
        raise ValueError(f"Unrecognized IMPROVE HLA allele token: {raw!r}")
    return norm.canonical


def _normalize_jci_hla(raw: str) -> str:
    text = (raw or "").strip()
    if not _JCI_HLA_RE.fullmatch(text):
        raise ValueError(f"Unrecognized JCI MCC HLA haplotype token: {raw!r}")
    norm = normalize_mhc_token(f"HLA-{text}")
    if not norm.is_exact_molecule or not norm.canonical:
        raise ValueError(f"Unresolved JCI MCC HLA allele: {raw!r}")
    return norm.canonical


def _base_external_row(
    *,
    example_id: str,
    target_value: bool,
    peptide: str,
    wt_peptide: str,
    wt_peptide_provenance: str,
    cedar_mutation_raw: str,
    mutation_position: int | None,
    mutation_type: str,
    wt_edit_distance: int | None,
    antigen_format: str,
    antigen_delivery_mode: str,
    antigen_delivery: str | None,
    antigen_category: str,
    antigen_origin: str,
    antigen_origin_basis: str,
    epitope_source_organism: str,
    epitope_source_organism_iri: str,
    assay_family: str,
    immunogenicity_modality: str,
    cytokine_or_readout: str,
    assay_method: str,
    response_measured: str,
    n_subjects_tested: int | None,
    n_subjects_positive: int | None,
    in_vivo_process_type: str,
    in_vivo_process_type_raw: str,
    in_vivo_exposure: str | None,
    disease_context: str,
    in_vitro_process_type: str,
    in_vitro_process_type_raw: str,
    culture_protocol: str | None,
    effector_cell_name: str,
    apc_lineage: str,
    apc_context: str | None,
    apc_name: str,
    mhc_allele: str | None,
    mhc_allele_set: str,
    mhc_allele_set_size: int,
    mhc_allele_cardinality: str,
    mhc_allele_set_provenance: str,
    reported_mhc_name: str,
    reported_mhc_class: str,
    restriction_evidence_code: str,
    mhc_assignment_status: str,
    host_mhc_genotype: str,
    host_mhc_genotype_provenance: str,
    donor_id: str,
    pmhc_binding_confirmed: bool | None,
    source_assay_id: str,
    source_dataset: str,
    source_reference_id: str,
    reference_pmid: str,
    study_group_id: str,
    reference_year: int | None = None,
) -> dict[str, Any]:
    qual = "Positive" if target_value else "Negative"
    ordinal_label = "Positive-Ungraded" if target_value else "Negative"
    ordinal_rank = None if target_value else 0
    return {
        "example_id": example_id,
        "example_unit": "assay",
        "task": TASK,
        "target_value": target_value,
        "ordinal_intensity": ordinal_label,
        "ordinal_intensity_rank": ordinal_rank,
        "source_qualitative_result": qual,
        "label_consistency_status": (
            "agrees_with_reported_subject_count"
            if n_subjects_positive is not None
            else "subject_count_not_reported"
        ),
        "peptide": peptide,
        "wt_peptide": wt_peptide,
        "wt_peptide_provenance": wt_peptide_provenance,
        "cedar_mutation_raw": cedar_mutation_raw,
        "mutation_position": mutation_position,
        "mutation_type": mutation_type,
        "wt_edit_distance": wt_edit_distance,
        "antigen_format": antigen_format,
        "antigen_delivery_mode": antigen_delivery_mode,
        "antigen_delivery": antigen_delivery,
        "antigen_category": antigen_category,
        "antigen_origin": antigen_origin,
        "antigen_origin_basis": antigen_origin_basis,
        "epitope_source_organism": epitope_source_organism,
        "epitope_source_organism_iri": epitope_source_organism_iri,
        "assay_family": assay_family,
        "immunogenicity_modality": immunogenicity_modality,
        "cytokine_or_readout": cytokine_or_readout,
        "assay_method": assay_method,
        "response_measured": response_measured,
        "quantitative_value": None,
        "quantitative_measurement": "",
        "measurement_inequality": "",
        "measurement_units": "",
        "n_subjects_tested": n_subjects_tested,
        "n_subjects_positive": n_subjects_positive,
        "reported_response_frequency_pct": None,
        "in_vivo_process_type": in_vivo_process_type,
        "in_vivo_process_type_raw": in_vivo_process_type_raw,
        "in_vivo_exposure": in_vivo_exposure,
        "disease_context": disease_context,
        "in_vitro_process_type": in_vitro_process_type,
        "in_vitro_process_type_raw": in_vitro_process_type_raw,
        "culture_protocol": culture_protocol,
        "effector_repertoire_type": "endogenous_polyclonal",
        "effector_tcr_name": "",
        "effector_cell_name": effector_cell_name,
        "effector_culture_condition": "",
        "apc_lineage": apc_lineage,
        "apc_context": apc_context,
        "apc_name": apc_name,
        "apc_culture_condition": "",
        "mhc_allele": mhc_allele,
        "mhc_allele_set": mhc_allele_set,
        "mhc_allele_set_size": mhc_allele_set_size,
        "mhc_allele_cardinality": mhc_allele_cardinality,
        "mhc_allele_set_provenance": mhc_allele_set_provenance,
        "reported_mhc_name": reported_mhc_name,
        "reported_mhc_class": reported_mhc_class,
        "restriction_evidence_code": restriction_evidence_code,
        "mhc_assignment_status": mhc_assignment_status,
        "is_predicted_restriction": False,
        "mhc_species": "Homo sapiens",
        "host_species": "Homo sapiens",
        "is_chimeric_mhc_host": False,
        "mhc_construct_id": "",
        "mhc_groove_species": "Homo sapiens",
        "mhc_stalk_species": "Homo sapiens",
        "mhc_stalk_allele": "",
        "b2m_species": "Homo sapiens",
        "is_chimeric_stalk": False,
        "effector_species": "Homo sapiens",
        "effector_receptor_family": "tcr_cd8",
        "coreceptor": "CD8",
        "receptor_gene": "CD8A;CD8B",
        "host_name": "Homo sapiens",
        "host_mhc_genotype": host_mhc_genotype,
        "host_mhc_genotype_provenance": host_mhc_genotype_provenance,
        "donor_id": donor_id,
        "pmhc_binding_confirmed": pmhc_binding_confirmed,
        "source_assay_id": source_assay_id,
        "source_dataset": source_dataset,
        "source_reference_id": source_reference_id,
        "reference_pmid": reference_pmid,
        "reference_year": reference_year,
        "study_group_id": study_group_id,
        "cedar_present": False,
    }


def iter_improve_2024_rows(
    source_path: Path | str,
    *,
    verify_pin: bool = True,
    registry_path: Path | str | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield schema-aligned rows from IMPROVE 2024 (PMID 38633261, CC-BY 4.0).

    Accepts either the pinned ``data.zip`` archive or an extracted
    ``01_Validated_neoepitopes.txt`` TSV file.
    """
    reg = load_tcell_sources_registry(registry_path)["sources"]["improve_2024_neoepitope_multimer"]
    path = Path(source_path)
    if path.suffix.lower() == ".zip":
        _verify_file_pin(
            path,
            expected_sha256=reg["sha256"],
            expected_size=reg["size_bytes"],
            verify_pin=verify_pin,
        )
        member = reg["archive_member"]
        with zipfile.ZipFile(path) as zf:
            raw_bytes = zf.read(member)
        if verify_pin:
            if len(raw_bytes) != reg["archive_member_size_bytes"]:
                raise ValueError(
                    f"IMPROVE member size differs: expected {reg['archive_member_size_bytes']}, "
                    f"got {len(raw_bytes)}"
                )
            if _sha256_bytes(raw_bytes) != reg["archive_member_sha256"]:
                raise ValueError("IMPROVE member SHA-256 differs from pinned registry")
    else:
        _verify_file_pin(
            path,
            expected_sha256=reg["archive_member_sha256"],
            expected_size=reg["archive_member_size_bytes"],
            verify_pin=verify_pin,
        )
        raw_bytes = path.read_bytes()

    records = list(csv.DictReader(io.StringIO(raw_bytes.decode("utf-8")), delimiter="\t"))
    cohort_meta = reg.get("cohorts", {})

    # Pre-compute each patient's screened Class I allele subset.
    patient_alleles: dict[str, set[str]] = defaultdict(set)
    for rec in records:
        if (rec.get("validation") or "").strip() != "Sufficient":
            continue
        pat = (rec.get("Patient") or "").strip()
        hla = _normalize_improve_hla(rec.get("HLA_allele") or "")
        if pat:
            patient_alleles[pat].add(hla)

    pmid_str = str(reg["pmid"])
    ref_iri = str(reg["reference_iri"])
    dataset_label = str(reg["source_dataset_label"])

    for row_idx, rec in enumerate(records, start=1):
        if (rec.get("validation") or "").strip() != "Sufficient":
            continue
        peptide = (rec.get("Mut_peptide") or "").strip().upper()
        if not CANONICAL_PEPTIDE.fullmatch(peptide):
            continue
        resp_raw = (rec.get("response") or "").strip().casefold()
        if resp_raw in {"yes", "1", "true"}:
            target_value = True
        elif resp_raw in {"no", "0", "false"}:
            target_value = False
        else:
            continue

        hla = _normalize_improve_hla(rec.get("HLA_allele") or "")
        patient = (rec.get("Patient") or "").strip()
        cohort = (rec.get("cohort") or "").strip()
        disease = str((cohort_meta.get(cohort) or {}).get("disease_context") or cohort or "cancer")
        mut_cons = (rec.get("Mutation_Consequence") or "").strip().upper()
        aa_change = (rec.get("Amino_Acid_Change") or "").strip()
        norm_raw = (rec.get("Norm_peptide") or "").strip().upper()

        wt_peptide = ""
        wt_prov = ""
        if (
            norm_raw
            and norm_raw not in {"NA", "NAN", "-"}
            and CANONICAL_PEPTIDE.fullmatch(norm_raw)
        ):
            if norm_raw == peptide:
                wt_prov = "identical_to_self_proteome"
            elif mut_cons == "M":
                wt_peptide = norm_raw
                wt_prov = "author_reported_wt_counterpart"
            else:
                wt_peptide = norm_raw
                wt_prov = "author_nearest_self_peptide_mupexi"

        raw_mut_kind = {
            "M": "missense",
            "F": "frameshift",
            "I": "inframe_insertion",
            "D": "inframe_deletion",
        }.get(mut_cons, "")
        mut_pos, mut_type, edit_dist = compute_wt_mutant_diff(
            peptide,
            wt_peptide,
            raw_mutation_type=raw_mut_kind,
            is_mutated=True,
        )
        host_geno = ";".join(sorted(patient_alleles.get(patient, ())))
        source_assay_id = f"improve2024:{row_idx}:{patient}:{hla}:{peptide}"
        yield _base_external_row(
            example_id=f"improve2024:tcell:{row_idx}",
            target_value=target_value,
            peptide=peptide,
            wt_peptide=wt_peptide,
            wt_peptide_provenance=wt_prov,
            cedar_mutation_raw=aa_change,
            mutation_position=mut_pos,
            mutation_type=mut_type,
            wt_edit_distance=edit_dist,
            antigen_format="direct_linear_peptide",
            antigen_delivery_mode="exogenous_peptide",
            antigen_delivery="preformed_pmhc_multimer",
            antigen_category="mutated_neoantigen",
            antigen_origin="somatic_neoantigen",
            antigen_origin_basis="external_source_curated",
            epitope_source_organism="Homo sapiens",
            epitope_source_organism_iri="http://purl.obolibrary.org/obo/NCBITaxon_9606",
            assay_family="pmhc_multimer",
            immunogenicity_modality="pmhc_multimer",
            cytokine_or_readout="multimer_binding",
            assay_method="DNA-barcoded pMHC multimer",
            response_measured="qualitative binding",
            n_subjects_tested=1,
            n_subjects_positive=1 if target_value else 0,
            in_vivo_process_type="cancer",
            in_vivo_process_type_raw="Occurrence of cancer",
            in_vivo_exposure="cancer",
            disease_context=disease,
            in_vitro_process_type="ex_vivo_direct",
            in_vitro_process_type_raw="",
            culture_protocol=None,
            effector_cell_name="CD8+ T cell",
            apc_lineage="unreported",
            apc_context="none_multimer",
            apc_name="",
            mhc_allele=hla,
            mhc_allele_set=hla,
            mhc_allele_set_size=1,
            mhc_allele_cardinality="single_allele",
            mhc_allele_set_provenance="single_allele_experimental_restriction_evidence",
            reported_mhc_name=hla,
            reported_mhc_class="I",
            restriction_evidence_code="Single allele present",
            mhc_assignment_status="single_allele_experimental_restriction_evidence",
            host_mhc_genotype=host_geno,
            host_mhc_genotype_provenance=("donor_screened_hla_subset" if host_geno else ""),
            donor_id=f"improve:{patient}" if patient else "",
            pmhc_binding_confirmed=None,
            source_assay_id=source_assay_id,
            source_dataset=dataset_label,
            source_reference_id=ref_iri,
            reference_pmid=pmid_str,
            reference_year=2024,
            study_group_id=f"pmid:{pmid_str}",
        )


def iter_jci_2024_mcc_rows(
    xlsx_path: Path | str,
    *,
    verify_pin: bool = True,
    registry_path: Path | str | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield schema-aligned rows from JCI 2024 MCC MCPyV barcoded multimer screen (PMID 38618958)."""
    import openpyxl

    reg = load_tcell_sources_registry(registry_path)["sources"]["jci_2024_mcc_barcoded_multimer"]
    path = Path(xlsx_path)
    _verify_file_pin(
        path,
        expected_sha256=reg["sha256"],
        expected_size=reg["size_bytes"],
        verify_pin=verify_pin,
    )
    excluded_alleles = frozenset(reg.get("excluded_unscreened_alleles", ()))
    pmid_str = str(reg["pmid"])
    ref_iri = str(reg["reference_iri"])
    dataset_label = str(reg["source_dataset_label"])

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        ws = wb[reg["sheet_name"]]
        rows_iter = ws.iter_rows(values_only=True)
        header_raw = next(rows_iter, None)
        if header_raw is None:
            return
        header = [str(h or "").strip() for h in header_raw]
        idx = {name: pos for pos, name in enumerate(header)}
        hla_i = idx["HLA haplotype"]
        seq_i = idx["Amino acid sequence"]
        rec_i = idx["T cell recognition with DNA barcoded multimers"]

        row_num = 0
        for row in rows_iter:
            if row is None or hla_i >= len(row):
                continue
            hla_raw = str(row[hla_i] or "").strip()
            if not _JCI_HLA_RE.fullmatch(hla_raw):
                continue
            hla = _normalize_jci_hla(hla_raw)
            rec_val = row[rec_i] if rec_i < len(row) else None
            n_pos = 0
            if rec_val is not None and str(rec_val).strip() != "":
                n_pos = int(float(str(rec_val).strip()))
            if hla in excluded_alleles:
                if n_pos > 0:
                    raise ValueError(
                        f"JCI 2024 unscreened allele {hla} unexpectedly reported n_pos={n_pos}"
                    )
                continue
            peptide = str(row[seq_i] or "").strip().upper()
            if not CANONICAL_PEPTIDE.fullmatch(peptide):
                continue
            row_num += 1
            target_value = n_pos > 0
            source_assay_id = f"jci2024mcc:{row_num}:{hla}:{peptide}"
            yield _base_external_row(
                example_id=f"jci2024mcc:tcell:{row_num}",
                target_value=target_value,
                peptide=peptide,
                wt_peptide="",
                wt_peptide_provenance="",
                cedar_mutation_raw="",
                mutation_position=None,
                mutation_type="unmutated",
                wt_edit_distance=None,
                antigen_format="direct_linear_peptide",
                antigen_delivery_mode="exogenous_peptide",
                antigen_delivery="preformed_pmhc_multimer",
                antigen_category="viral_oncoantigen",
                antigen_origin="viral",
                antigen_origin_basis="external_source_curated",
                epitope_source_organism="Merkel cell polyomavirus",
                epitope_source_organism_iri="http://purl.obolibrary.org/obo/NCBITaxon_493803",
                assay_family="pmhc_multimer",
                immunogenicity_modality="pmhc_multimer",
                cytokine_or_readout="multimer_binding",
                assay_method="DNA-barcoded pMHC multimer",
                response_measured="qualitative binding",
                n_subjects_tested=None,
                n_subjects_positive=n_pos,
                in_vivo_process_type="cancer",
                in_vivo_process_type_raw="Occurrence of cancer",
                in_vivo_exposure="cancer",
                disease_context="Merkel cell carcinoma",
                in_vitro_process_type="ex_vivo_direct",
                in_vitro_process_type_raw="",
                culture_protocol="direct_ex_vivo",
                effector_cell_name="CD8+ T cell",
                apc_lineage="unreported",
                apc_context="none_multimer",
                apc_name="",
                mhc_allele=hla,
                mhc_allele_set=hla,
                mhc_allele_set_size=1,
                mhc_allele_cardinality="single_allele",
                mhc_allele_set_provenance="single_allele_experimental_restriction_evidence",
                reported_mhc_name=hla,
                reported_mhc_class="I",
                restriction_evidence_code="Single allele present",
                mhc_assignment_status="single_allele_experimental_restriction_evidence",
                host_mhc_genotype="",
                host_mhc_genotype_provenance="",
                donor_id="",
                pmhc_binding_confirmed=None,
                source_assay_id=source_assay_id,
                source_dataset=dataset_label,
                source_reference_id=ref_iri,
                reference_pmid=pmid_str,
                reference_year=2024,
                study_group_id=f"pmid:{pmid_str}",
            )
    finally:
        wb.close()


def iter_gartner_2021_rows(
    *,
    training_path: Path | str | None = None,
    testing_path: Path | str | None = None,
    verify_pin: bool = True,
    registry_path: Path | str | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield schema-aligned screened CD8+ TIL rows from Gartner 2021 (PMID 34927080, CC-BY 4.0)."""
    reg = load_tcell_sources_registry(registry_path)["sources"]["gartner_2021_nci_neoantigen"]
    files_spec = reg["files"]
    pmid_str = str(reg["pmid"])
    ref_iri = str(reg["reference_iri"])
    dataset_label = str(reg["source_dataset_label"])

    split_inputs: list[tuple[str, Path, dict[str, Any]]] = []
    if training_path is not None:
        split_inputs.append(("training", Path(training_path), files_spec["training"]))
    if testing_path is not None:
        split_inputs.append(("testing", Path(testing_path), files_spec["testing"]))

    row_num = 0
    for split_name, path, spec in split_inputs:
        _verify_file_pin(
            path,
            expected_sha256=spec["sha256"],
            expected_size=spec["size_bytes"],
            verify_pin=verify_pin,
        )
        pos_tokens = set(spec["positive_tokens"])
        neg_tokens = set(spec["negative_tokens"])
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for rec in csv.DictReader(fh, delimiter="\t"):
                status = (rec.get("Screening Status") or "").strip()
                if status == "unscreened":
                    continue
                comments = (rec.get("Comments") or "").strip()
                if "cd4 epitope" in comments.casefold():
                    continue
                if status in pos_tokens:
                    target_value = True
                elif status in neg_tokens:
                    target_value = False
                else:
                    continue
                peptide = (rec.get("Mut Epitope") or "").strip().upper()
                if not CANONICAL_PEPTIDE.fullmatch(peptide):
                    continue
                wt_raw = (rec.get("Wt Epitope") or "").strip().upper()
                wt_peptide = (
                    wt_raw
                    if (wt_raw and wt_raw != peptide and CANONICAL_PEPTIDE.fullmatch(wt_raw))
                    else ""
                )
                wt_prov = "author_reported_wt_counterpart" if wt_peptide else ""
                raw_mut_type = (rec.get("Mutation type") or "").strip()
                aa_change = (rec.get("AA change") or "").strip()
                mut_pos, mut_type, edit_dist = compute_wt_mutant_diff(
                    peptide,
                    wt_peptide,
                    raw_mutation_type=raw_mut_type,
                    is_mutated=True,
                )
                patient = (rec.get("ID") or "").strip()
                tumor = (rec.get("tumor type") or "").strip()
                row_num += 1
                source_assay_id = f"gartner2021:{split_name}:{row_num}:{patient}"
                yield _base_external_row(
                    example_id=f"gartner2021:tcell:{split_name}:{row_num}",
                    target_value=target_value,
                    peptide=peptide,
                    wt_peptide=wt_peptide,
                    wt_peptide_provenance=wt_prov,
                    cedar_mutation_raw=aa_change,
                    mutation_position=mut_pos,
                    mutation_type=mut_type,
                    wt_edit_distance=edit_dist,
                    antigen_format="indirect_or_processed_antigen",
                    antigen_delivery_mode="endogenous_processed",
                    antigen_delivery="endogenous",
                    antigen_category="mutated_neoantigen",
                    antigen_origin="somatic_neoantigen",
                    antigen_origin_basis="external_source_curated",
                    epitope_source_organism="Homo sapiens",
                    epitope_source_organism_iri="http://purl.obolibrary.org/obo/NCBITaxon_9606",
                    assay_family="soluble_factor_release",
                    immunogenicity_modality="th1_cytokine",
                    cytokine_or_readout="IFNG",
                    assay_method="ELISPOT / 4-1BB flow (autologous TMG/25-mer TIL screen)",
                    response_measured="IFNg release",
                    n_subjects_tested=1,
                    n_subjects_positive=1 if target_value else 0,
                    in_vivo_process_type="cancer",
                    in_vivo_process_type_raw="Occurrence of cancer",
                    in_vivo_exposure="cancer",
                    disease_context=tumor.lower() if tumor else "cancer",
                    in_vitro_process_type="restimulation_in_vitro",
                    in_vitro_process_type_raw="TIL coculture with autologous DC",
                    culture_protocol="in_vitro_restimulated",
                    effector_cell_name="CD8+ TIL",
                    apc_lineage="dc",
                    apc_context="dc",
                    apc_name="autologous dendritic cell",
                    mhc_allele=None,
                    mhc_allele_set="",
                    mhc_allele_set_size=0,
                    mhc_allele_cardinality="untyped",
                    mhc_allele_set_provenance="unreported",
                    reported_mhc_name="HLA class I",
                    reported_mhc_class="I",
                    restriction_evidence_code="",
                    mhc_assignment_status="unreported",
                    host_mhc_genotype="",
                    host_mhc_genotype_provenance="",
                    donor_id=f"gartner:{patient}" if patient else "",
                    pmhc_binding_confirmed=None,
                    source_assay_id=source_assay_id,
                    source_dataset=dataset_label,
                    source_reference_id=ref_iri,
                    reference_pmid=pmid_str,
                    reference_year=2021,
                    study_group_id=f"pmid:{pmid_str}",
                )


def resolve_external_tcell_source_paths(
    external_sources_dir: Path | str | None,
    *,
    registry_path: Path | str | None = None,
) -> dict[str, Any]:
    """Discover pinned external T-cell source files under ``external_sources_dir``."""
    if external_sources_dir is None:
        return {}
    root = Path(external_sources_dir)
    if not root.exists():
        return {}
    reg = load_tcell_sources_registry(registry_path)["sources"]
    found: dict[str, Any] = {}

    imp_spec = reg["improve_2024_neoepitope_multimer"]
    for cand in (
        root / imp_spec["filename"],
        root / "improve" / "data.zip",
        root / "data.zip",
        root / "01_Validated_neoepitopes.txt",
    ):
        if cand.exists():
            found["improve_2024_neoepitope_multimer"] = cand
            break

    jci_spec = reg["jci_2024_mcc_barcoded_multimer"]
    for cand in (
        root / jci_spec["filename"],
        root / "JCI177082.sdt1.xlsx",
    ):
        if cand.exists():
            found["jci_2024_mcc_barcoded_multimer"] = cand
            break

    gart_spec = reg["gartner_2021_nci_neoantigen"]["files"]
    tr_path = None
    for cand in (
        root / gart_spec["training"]["filename"],
        root / "gartner" / "NmersTrainingSet.txt",
        root / "NmersTrainingSet.txt",
    ):
        if cand.exists():
            tr_path = cand
            break
    te_path = None
    for cand in (
        root / gart_spec["testing"]["filename"],
        root / "gartner" / "NmersTestingSet.txt",
        root / "NmersTestingSet.txt",
    ):
        if cand.exists():
            te_path = cand
            break
    if tr_path is not None or te_path is not None:
        found["gartner_2021_nci_neoantigen"] = {"training": tr_path, "testing": te_path}
    return found


def load_external_tcell_datasets(
    external_sources_dir: Path | str | None = None,
    *,
    improve_path: Path | str | None = None,
    jci_mcc_path: Path | str | None = None,
    gartner_training_path: Path | str | None = None,
    gartner_testing_path: Path | str | None = None,
    verify_pin: bool = True,
    registry_path: Path | str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load configured external CC-BY 4.0 T-cell screen rows and build IEDB enrichment lookups.

    Returns ``(external_rows, enrichment_index)`` where ``enrichment_index`` contains:
    - ``improve_pos_by_key``: ``(peptide, mhc_allele) -> row`` for enriching matching
      IEDB/CEDAR ``PMID 38633261`` positives in-place without duplication.
    - ``gartner_wt_by_peptide``: unambiguous ``peptide -> (wt_peptide, mut_pos, mut_type,
      edit_dist, raw_aa_change)`` for enriching overlapping NCI Surgery Branch IEDB/CEDAR
      rows that lack WT coordinates.
    - ``datasets_loaded``: list of dataset identifiers actually loaded.
    """
    discovered = resolve_external_tcell_source_paths(
        external_sources_dir, registry_path=registry_path
    )
    imp = improve_path or discovered.get("improve_2024_neoepitope_multimer")
    jci = jci_mcc_path or discovered.get("jci_2024_mcc_barcoded_multimer")
    gart_disc = discovered.get("gartner_2021_nci_neoantigen") or {}
    g_tr = gartner_training_path or gart_disc.get("training")
    g_te = gartner_testing_path or gart_disc.get("testing")

    rows: list[dict[str, Any]] = []
    datasets_loaded: list[str] = []
    improve_pos_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    gartner_wt_candidates: dict[str, set[tuple[str, int | None, str, int | None, str]]] = (
        defaultdict(set)
    )

    if imp is not None:
        datasets_loaded.append("improve_2024_neoepitope_multimer")
        for row in iter_improve_2024_rows(imp, verify_pin=verify_pin, registry_path=registry_path):
            rows.append(row)
            if row["target_value"] and row["mhc_allele"]:
                improve_pos_by_key[(row["peptide"], row["mhc_allele"])] = row

    if jci is not None:
        datasets_loaded.append("jci_2024_mcc_barcoded_multimer")
        rows.extend(iter_jci_2024_mcc_rows(jci, verify_pin=verify_pin, registry_path=registry_path))

    if g_tr is not None or g_te is not None:
        datasets_loaded.append("gartner_2021_nci_neoantigen")
        for row in iter_gartner_2021_rows(
            training_path=g_tr,
            testing_path=g_te,
            verify_pin=verify_pin,
            registry_path=registry_path,
        ):
            rows.append(row)
            if row["wt_peptide"]:
                gartner_wt_candidates[row["peptide"]].add(
                    (
                        row["wt_peptide"],
                        row["mutation_position"],
                        row["mutation_type"],
                        row["wt_edit_distance"],
                        row["cedar_mutation_raw"],
                    )
                )

    gartner_wt_by_peptide: dict[str, tuple[str, int | None, str, int | None, str]] = {
        pep: next(iter(cands)) for pep, cands in gartner_wt_candidates.items() if len(cands) == 1
    }
    return rows, {
        "datasets_loaded": datasets_loaded,
        "improve_pos_by_key": improve_pos_by_key,
        "gartner_wt_by_peptide": gartner_wt_by_peptide,
    }
