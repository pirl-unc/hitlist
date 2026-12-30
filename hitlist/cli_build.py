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

"""``hitlist build``: MHC evidence bundle and reference proteome builds."""

from __future__ import annotations

import argparse
import sys

from .cli_common import print_subgroup_help


def _data_build(args: argparse.Namespace) -> None:
    from .builder import build_mhc_bundle

    build_mhc_bundle(
        with_flanking=args.with_flanking,
        proteome_release=args.proteome_release,
        force=args.force,
        fetch_missing_proteomes=not args.no_fetch_proteomes,
        use_uniprot_search=args.use_uniprot,
        build_mappings=not args.no_mappings,
        include_line_expression=not args.no_line_expression,
        include_systemhc_atlas=args.include_systemhc_atlas,
    )


def _data_build_line_expression(args: argparse.Namespace) -> None:
    """Build or refresh the unified expression table via streaming bounded-RAM writes (#1805, #1828)."""
    from pathlib import Path

    from .builder import build_expression

    out_arg = getattr(args, "output", None)
    build_expression(
        verbose=True,
        include_all_depmap_lines=args.include_all_depmap_lines,
        out_path=Path(out_arg) if out_arg else None,
    )


def _data_fetch_proteomes(args: argparse.Namespace) -> None:
    """Auto-fetch reference proteomes for species present in MHC elution data."""

    from .downloads import fetch_species_proteome, lookup_proteome
    from .observations import is_built, load_mhc_elution

    if not is_built():
        print(
            "MHC evidence bundle not built. Run: hitlist build mhc-bundle",
            file=sys.stderr,
        )
        sys.exit(1)

    obs = load_mhc_elution(columns=["source_organism", "mhc_species"])
    counts: dict[str, int] = {}
    if "source_organism" in obs.columns:
        for sp, n in obs["source_organism"].value_counts().items():
            counts[str(sp)] = int(n)

    # Also include mhc_species entries that aren't already covered by
    # source_organism — this captures species where source_organism is
    # missing but the MHC allele reveals the host species.
    mhc_counts = obs["mhc_species"].value_counts()
    for sp, n in mhc_counts.items():
        if sp and str(sp) not in counts:
            counts[str(sp)] = int(n)

    if not counts:
        print("No species information found in observations.")
        sys.exit(0)

    use_uniprot = getattr(args, "use_uniprot", False)

    # Plan the work
    plan: list[tuple[str, int, dict]] = []
    skipped: list[tuple[str, int]] = []
    for organism, n in counts.items():
        if n < args.min_observations:
            continue
        entry = lookup_proteome(str(organism), use_uniprot=use_uniprot)
        if entry is None:
            skipped.append((str(organism), int(n)))
            continue
        plan.append((str(organism), int(n), entry))

    if not plan:
        print(
            f"No registered proteomes for any species with >= {args.min_observations} observations."
        )
        if skipped:
            print("\nUnmatched organisms (no proteome registered):")
            for organism, n in skipped[:10]:
                print(f"  {organism!r}: {n:,} obs")
        sys.exit(0)

    print(f"Fetching reference proteomes for {len(plan)} species/organism(s):\n")
    for organism, n, entry in plan:
        canonical = entry.get("canonical_species", organism)
        kind = entry["kind"]
        proteome_id = entry.get("proteome_id", f"ensembl-{entry.get('release')}")
        print(f"  {organism!r}  ({n:,} obs)  → {canonical}  [{kind}:{proteome_id}]")
    print()

    fetched: list[str] = []
    cached: list[str] = []
    for organism, _n, _entry in plan:
        path = fetch_species_proteome(
            organism, force=args.force, verbose=True, use_uniprot=use_uniprot
        )
        if path is None:
            cached.append(organism)  # ensembl — no local file to track
        else:
            if path.exists():
                fetched.append(organism)

    print(
        f"\nDone. Fetched: {len(fetched)}, Ensembl (no download): {len(cached)}, "
        f"Skipped unknown: {len(skipped)}"
    )
    if skipped:
        print("\nUnmatched organisms (no proteome registered):")
        for organism, n in skipped[:10]:
            print(f"  {organism!r}: {n:,} obs")
        if len(skipped) > 10:
            print(f"  ... and {len(skipped) - 10} more")


def _add_build_observations_args(p: argparse.ArgumentParser) -> None:
    """Argparse setup for the `hitlist build observations` (== legacy `data build`)
    command.  Shared between the canonical and deprecated entry points so the
    flag set never drifts between them."""
    p.add_argument(
        "--no-mappings",
        action="store_true",
        default=False,
        help=(
            "Skip building the peptide_mappings sidecar.  By default, every "
            "build produces multi-mapping peptide→protein attribution and "
            "annotates observations with semicolon-joined gene_names/gene_ids/"
            "protein_ids columns."
        ),
    )
    p.add_argument(
        "--with-flanking",
        action="store_true",
        help="Deprecated — flanks are always stored in peptide_mappings.parquet.",
    )
    p.add_argument(
        "--proteome-release", type=int, default=112, help="Ensembl release (default 112)"
    )
    p.add_argument(
        "--no-fetch-proteomes",
        action="store_true",
        default=False,
        help="Do not auto-fetch missing proteomes when --with-flanking is set",
    )
    p.add_argument(
        "--use-uniprot",
        action="store_true",
        default=False,
        help=(
            "Query UniProt REST for organisms not in the curated registry. "
            "Required to map peptides from rare/pathogen source proteomes."
        ),
    )
    p.add_argument(
        "--no-line-expression",
        action="store_true",
        default=False,
        help=(
            "Skip materializing line_expression.parquet during an MS-only bundle build (#1805). "
            "Publishes a complete, hash-verifiable generation with an explicitly omitted 0-row "
            "line_expression.parquet; run `hitlist build line-expression` later to add RNA-seq."
        ),
    )
    p.add_argument(
        "--include-systemhc-atlas",
        action="store_true",
        default=False,
        help=(
            "Opt in to scanning the legacy 2019 SysteMHC Atlas archive into bundle "
            "other_assays.parquet during mhc-bundle builds (#1827). Disabled by default "
            "because verified non-IEDB SysteMHC cohorts are promoted directly during release builds."
        ),
    )
    p.add_argument("--force", "-f", action="store_true", help="Rebuild even if cached")


def _add_build_proteomes_args(p: argparse.ArgumentParser) -> None:
    """Argparse setup for `hitlist build proteomes` (== legacy `data fetch-proteomes`)."""
    p.add_argument(
        "--min-observations",
        type=int,
        default=100,
        help="Only fetch proteomes for species with >= N observations (default 100)",
    )
    p.add_argument(
        "--use-uniprot",
        action="store_true",
        default=False,
        help=(
            "Query UniProt REST for organisms not in the curated registry. "
            "Resolved mappings are cached in the manifest."
        ),
    )
    p.add_argument("--force", "-f", action="store_true", help="Re-download cached proteomes")


def _data_build_quantitative_ms(args: argparse.Namespace) -> None:
    """Fetch, verify, ingest, and write the shared ``quantitative_ms.parquet`` table."""
    from .quantitative_ms import build_quantitative_ms

    meta = build_quantitative_ms(
        datasets=args.dataset or None,
        source_root=args.source_dir,
        out_path=args.output,
        force=args.force,
        fetch=not args.no_fetch,
        verbose=True,
    )
    print(
        f"\nWrote {meta['parquet_file']}: {meta['n_rows']:,} rows across "
        f"{meta['n_datasets']} dataset(s), {meta['n_peptides']:,} unique peptides "
        f"(sha256={meta['sha256'][:16]}...)."
    )
    for ds in meta.get("by_dataset", []):
        print(
            f"  - {ds['dataset_id']}: {ds['n_rows']:,} rows, {ds['n_peptides']:,} peptides, "
            f"observed={ds['n_observed_rows']:,}, missing={ds['n_missing_rows']:,}, "
            f"units={ds['measurement_units']}, pools={ds['measured_pools']}"
        )


def _add_build_quantitative_ms_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--dataset",
        action="append",
        default=[],
        help="Registered quantitative MS dataset_id to ingest (repeatable; default: all ingestible)",
    )
    p.add_argument(
        "--source-dir",
        default=None,
        help="Directory holding cached/fetched per-dataset source files (default: ~/.hitlist/quantitative_ms_sources)",
    )
    p.add_argument(
        "--output",
        default=None,
        help="Output parquet path (default: ~/.hitlist/quantitative_ms/quantitative_ms.parquet)",
    )
    p.add_argument(
        "--no-fetch",
        action="store_true",
        default=False,
        help="Skip downloading remote assets and read only pre-fetched files under --source-dir",
    )
    p.add_argument(
        "--force",
        "-f",
        action="store_true",
        default=False,
        help="Re-download remote source assets even when cached SHA-256 matches",
    )


def _data_build_processing_assays(args: argparse.Namespace) -> None:
    """Fetch, verify, ingest, and write the shared ``processing_assays.parquet`` table."""
    from .processing_assays import build_processing_assays

    meta = build_processing_assays(
        datasets=args.dataset or None,
        source_root=args.source_dir,
        out_path=args.output,
        force=args.force,
        fetch=not args.no_fetch,
        verbose=True,
    )
    print(
        f"\nWrote {meta['parquet_file']}: {meta['n_rows']:,} rows across "
        f"{meta['n_datasets']} dataset(s), {meta['n_peptides']:,} unique peptides "
        f"(sha256={meta['sha256'][:16]}...)."
    )
    for ds in meta.get("by_dataset", []):
        print(
            f"  - {ds['dataset_id']}: {ds['n_rows']:,} rows, {ds['n_peptides']:,} peptides, "
            f"pathways={ds['pathways']}, endpoints={ds['endpoints']}"
        )


def _add_build_processing_assays_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--dataset",
        action="append",
        default=[],
        help="Registered processing assay dataset_id to ingest (repeatable; default: all ingestible)",
    )
    p.add_argument(
        "--source-dir",
        default=None,
        help=(
            "Directory holding cached/fetched per-dataset source files "
            "(default: ~/.hitlist/processing_assay_sources)"
        ),
    )
    p.add_argument(
        "--output",
        default=None,
        help="Output parquet path (default: ~/.hitlist/processing_assays/processing_assays.parquet)",
    )
    p.add_argument(
        "--no-fetch",
        action="store_true",
        default=False,
        help="Skip downloading remote assets and read only pre-fetched files under --source-dir",
    )
    p.add_argument(
        "--force",
        "-f",
        action="store_true",
        default=False,
        help="Re-download remote source assets even when cached SHA-256 matches",
    )


def _data_build_bronze(args: argparse.Namespace) -> None:
    """Ingest raw IEDB/CEDAR CSVs into raw-SHA-256-cached bronze Parquet (#1740)."""
    from pathlib import Path

    from .downloads import load_manifest
    from .release.bronze import ingest_iedb_cedar_bronze

    sources = tuple(args.source) if args.source else ("iedb", "cedar")
    manifest = load_manifest()
    datasets = manifest.get("datasets") or {}
    key_map = {
        "iedb": ("iedb_mhc_ligand", Path.home() / ".hitlist" / "raw" / "mhc_ligand_full.csv"),
        "cedar": (
            "cedar_mhc_ligand",
            Path.home() / ".hitlist" / "raw" / "cedar_mhc_ligand_full.csv",
        ),
    }
    cache_dir = Path(args.output_dir) if args.output_dir else None
    for name in sources:
        ds_key, fallback_path = key_map[name]
        entry = datasets.get(ds_key)
        src_path = (
            Path(str(entry["path"]))
            if isinstance(entry, dict) and entry.get("path")
            else fallback_path
        )
        if not src_path.is_file():
            print(f"{name}: source file not found ({src_path}); skipping.", file=sys.stderr)
            continue
        art = ingest_iedb_cedar_bronze(
            source_id=name,
            source_path=src_path,
            cache_dir=cache_dir,
            force=args.force,
            max_workers=args.max_workers,
        )
        status = "cached" if art.cache_hit else "built"
        print(
            f"{name}: {status} {art.n_rows:,} rows in {art.path} "
            f"(sha256={art.source_sha256[:16]}..., {art.elapsed_seconds:.2f}s)"
        )


def _add_build_bronze_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--source",
        action="append",
        choices=("iedb", "cedar"),
        default=[],
        help="Raw source to ingest into bronze Parquet (repeatable; default: iedb and cedar)",
    )
    p.add_argument(
        "--output-dir",
        default=None,
        help="Bronze cache root directory (default: ~/.hitlist/v2/bronze)",
    )
    p.add_argument(
        "--max-workers",
        type=int,
        default=8,
        help="Worker threads for chunk-parallel C++ CSV parsing (default: 8)",
    )
    p.add_argument("--force", "-f", action="store_true", help="Rebuild even if SHA-256 cache hits")


def _data_build_release(args: argparse.Namespace) -> None:
    """Build a unified, verified Hitlist star-schema release directory (#1740, #1829)."""
    from .release.collate import build_release

    ensembl_rels = tuple(int(r) for r in args.ensembl_release) if args.ensembl_release else (112,)
    overlap_overrides: dict[str, str] | None = None
    if args.training_set_overlap:
        overlap_overrides = {}
        for spec in args.training_set_overlap:
            if "=" not in spec:
                raise SystemExit(
                    f"--training-set-overlap must be NAME=PATH (e.g. netmhcpan_4_2=/path/to/archive), got {spec!r}"
                )
            k, v = spec.split("=", 1)
            overlap_overrides[k.strip()] = v.strip()
    manifest = build_release(
        args.output_dir,
        bundle_dir=args.bundle_dir,
        expression_path=args.expression_path,
        stream_expression_sources=bool(args.stream_expression_sources),
        quantitative_ms_path=args.quantitative_ms_path,
        processing_assays_path=args.processing_assays_path,
        tcell_path=args.tcell_path,
        vdjdb_path=args.vdjdb_path,
        tcr_germline_path=args.tcr_germline_path,
        pmid_years_path=args.pmid_years_path,
        training_set_overlaps=overlap_overrides,
        include_monomer_chemistry=bool(args.include_monomer_chemistry),
        prospect_ptms_dir=args.prospect_ptms_dir,
        ensembl_releases=ensembl_rels,
        max_workers=args.max_workers,
        verify=not args.no_verify,
        verbose=True,
    )
    print(
        f"\nWrote Hitlist release (schema_version={manifest.get('schema_version')}) to {args.output_dir}:"
    )
    for fname, meta in manifest["files"].items():
        mb = meta["size_bytes"] / (1024 * 1024)
        print(f"  - {fname:28s} {meta['n_rows']:12,} rows  ({mb:7.1f} MB)")


def _add_build_release_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--output-dir",
        required=True,
        help="Target release directory (e.g. ~/.hitlist/releases/v17)",
    )
    p.add_argument(
        "--bundle-dir",
        default=None,
        help="Source MHC bundle directory (default: latest built bundle)",
    )
    p.add_argument(
        "--expression-path",
        default=None,
        help="Optional explicit expression.parquet (or legacy line_expression.parquet) input (#1828)",
    )
    p.add_argument(
        "--stream-expression-sources",
        action="store_true",
        default=False,
        help=(
            "Stream registered RNA expression sources directly into release expression.parquet "
            "when the bundle omits line_expression.parquet (#1828)"
        ),
    )
    p.add_argument(
        "--quantitative-ms-path",
        default=None,
        help="Path to quantitative_ms.parquet (default: ~/.hitlist/quantitative_ms/quantitative_ms.parquet)",
    )
    p.add_argument(
        "--processing-assays-path",
        default=None,
        help="Path to processing_assays.parquet (default: ~/.hitlist/processing_assays/processing_assays.parquet)",
    )
    p.add_argument(
        "--tcell-path",
        default=None,
        help="Path to tcell_immunogenicity training.parquet (default: ~/.hitlist/tcell_immunogenicity/training.parquet)",
    )
    p.add_argument(
        "--vdjdb-path",
        default=None,
        help="Path to VDJdb archive or TSV (default: registered vdjdb dataset when fetched)",
    )
    p.add_argument(
        "--tcr-germline-path",
        default=None,
        help=(
            "Path to IMGT/V-QUEST cross-species germline reference zip or directory "
            "for full TCR V-domain reconstruction (default: registered "
            "imgt_vquest_tcr_germline dataset when fetched)"
        ),
    )
    p.add_argument(
        "--pmid-years-path",
        default=None,
        help="Path to cached PMID->publication year JSON (default: <data_dir>/pmid_years.json when present)",
    )
    p.add_argument(
        "--training-set-overlap",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help=(
            "Override or add an external predictor training-set archive for training_set_overlap "
            "flagging (repeatable, e.g. netmhcpan_4_2=/path/to/NetMHCpan_train.tar.gz)"
        ),
    )
    p.add_argument(
        "--include-monomer-chemistry",
        action="store_true",
        help="Write optional monomer_chemistry.parquet (20 AAs + 32 UniMod PTMs, #1790)",
    )
    p.add_argument(
        "--prospect-ptms-dir",
        default=None,
        help=(
            "Directory containing fetched Wilhelmlab/prospect-ptms-irt Parquet splits to emit "
            "optional peptide_properties.parquet with matched ±PTM ΔiRT pairs (#1790)"
        ),
    )
    p.add_argument(
        "--ensembl-release",
        action="append",
        type=int,
        default=[],
        help="Ensembl release(s) to include in content-deduplicated proteins.parquet (repeatable; default: 112)",
    )
    p.add_argument(
        "--max-workers",
        type=int,
        default=8,
        help="Worker threads for ahocorasick-rs peptide mapping (default: 8)",
    )
    p.add_argument(
        "--no-verify",
        action="store_true",
        default=False,
        help="Skip post-write SHA-256 and foreign-key verification",
    )


def _build_top_level_build_parser(sub: argparse._SubParsersAction) -> None:
    """Register the canonical ``hitlist build`` group."""
    p_build = sub.add_parser(
        "build",
        help=(
            "Build canonical artifacts: MHC evidence bundle "
            "(mhc_ligand_ms_observations.parquet, binding, other assays, samples, "
            "mappings) and reference proteomes."
        ),
    )
    p_build.set_defaults(_subgroup_parser=p_build, func=_handle_build)
    bs = p_build.add_subparsers(dest="build_command")

    p = bs.add_parser(
        "mhc-bundle",
        aliases=["observations"],
        help="Build the multi-table MHC evidence bundle (MS elution, binding, other, samples, mappings)",
    )
    _add_build_observations_args(p)

    p = bs.add_parser(
        "expression",
        aliases=["line-expression"],
        help="Build or refresh the unified RNA expression table in a streaming bounded-RAM pass (#1805, #1828)",
    )
    p.add_argument(
        "--output",
        default=None,
        help="Optional explicit output Parquet path (e.g. expression.parquet)",
    )
    p.add_argument(
        "--include-all-depmap-lines",
        action="store_true",
        default=False,
        help="Include all DepMap gene-TPM models instead of only curated corpus anchors",
    )

    p = bs.add_parser(
        "proteomes",
        help="Auto-fetch reference proteomes for species present in MHC elution data",
    )
    _add_build_proteomes_args(p)

    p = bs.add_parser(
        "quantitative-ms",
        help="Fetch, verify, and ingest registered quantitative MS tables into quantitative_ms.parquet",
    )
    _add_build_quantitative_ms_args(p)

    p = bs.add_parser(
        "processing-assays",
        help=(
            "Fetch, verify, and ingest registered partial-pathway antigen processing assays "
            "into processing_assays.parquet"
        ),
    )
    _add_build_processing_assays_args(p)

    p = bs.add_parser(
        "bronze",
        help="Ingest raw IEDB/CEDAR CSVs into cached bronze Parquet (#1740)",
    )
    _add_build_bronze_args(p)

    p = bs.add_parser(
        "release",
        help="Build a unified, verified Hitlist star-schema release directory (#1740, #1829)",
    )
    _add_build_release_args(p)


def _handle_build(args: argparse.Namespace) -> None:
    """Dispatch ``hitlist build <subcommand>`` to the same handlers as the
    legacy ``hitlist data {build,fetch-proteomes}`` entry points."""
    cmd = getattr(args, "build_command", None)
    if cmd is None:
        print_subgroup_help(args._subgroup_parser)
        sys.exit(1)
    if cmd == "observations":
        print(
            "Note: 'hitlist build observations' is deprecated; "
            "use 'hitlist build mhc-bundle' instead.",
            file=sys.stderr,
        )
    if cmd == "line-expression":
        print(
            "Note: 'hitlist build line-expression' is deprecated; "
            "use 'hitlist build expression' instead.",
            file=sys.stderr,
        )
    handlers = {
        "mhc-bundle": _data_build,
        "observations": _data_build,
        "expression": _data_build_line_expression,
        "line-expression": _data_build_line_expression,
        "proteomes": _data_fetch_proteomes,
        "quantitative-ms": _data_build_quantitative_ms,
        "processing-assays": _data_build_processing_assays,
        "bronze": _data_build_bronze,
        "release": _data_build_release,
    }
    handlers[cmd](args)


def register(sub: argparse._SubParsersAction) -> None:
    """Register ``hitlist build``."""
    _build_top_level_build_parser(sub)
