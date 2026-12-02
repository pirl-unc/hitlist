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

"""Tests for the canonical ``hitlist build`` top-level group and the
deprecation notice on the legacy ``hitlist data {build,fetch-proteomes}``
entry points.  The legacy ``index`` subcommand was removed in v1.30.41
when the per-source CSV-scan cache was obliterated; ``get_index()`` now
derives counts from ``observations.parquet`` directly so there's nothing
to "build" anymore."""

from __future__ import annotations

import argparse


def _build_full_parser() -> argparse.ArgumentParser:
    """Construct the same parser ``main()`` constructs, so we can drive
    argparse end-to-end without invoking subcommand handlers."""
    from hitlist.cli_build import _build_top_level_build_parser
    from hitlist.cli_data import _build_data_parser

    parser = argparse.ArgumentParser(prog="hitlist")
    sub = parser.add_subparsers(dest="command")
    _build_data_parser(sub)
    _build_top_level_build_parser(sub)
    return parser


def test_build_group_routes_mhc_bundle_and_observations_alias():
    """``hitlist build mhc-bundle`` (and deprecated alias ``observations``)
    must produce a Namespace with the expected fields."""
    parser = _build_full_parser()
    for leaf in ("mhc-bundle", "observations"):
        args = parser.parse_args(["build", leaf, "--proteome-release", "114", "--use-uniprot"])
        assert args.command == "build"
        assert args.build_command == leaf
        assert args.proteome_release == 114
        assert args.use_uniprot is True
        assert args.no_mappings is False
        assert args.force is False


def test_build_group_routes_proteomes_args():
    parser = _build_full_parser()
    args = parser.parse_args(["build", "proteomes", "--min-observations", "500"])
    assert args.command == "build"
    assert args.build_command == "proteomes"
    assert args.min_observations == 500
    assert args.use_uniprot is False
    assert args.force is False


def test_legacy_data_subcommands_still_parse():
    """Legacy paths must still parse identically to the canonical paths so users
    on old scripts aren't broken."""
    parser = _build_full_parser()
    legacy = parser.parse_args(["data", "build", "--proteome-release", "114", "--use-uniprot"])
    canonical = parser.parse_args(
        ["build", "mhc-bundle", "--proteome-release", "114", "--use-uniprot"]
    )
    # Same flag-derived attributes.
    assert legacy.proteome_release == canonical.proteome_release
    assert legacy.use_uniprot == canonical.use_uniprot
    assert legacy.no_mappings == canonical.no_mappings
    # Different command identification (so dispatcher can decide).
    assert legacy.command == "data" and legacy.data_command == "build"
    assert canonical.command == "build" and canonical.build_command == "mhc-bundle"


def test_legacy_data_build_emits_deprecation_notice(monkeypatch, capsys):
    """``hitlist data build`` must still work but print a stderr notice
    pointing at the new path."""
    from hitlist.cli_data import _handle_data

    called = {}

    def fake_data_build(_args):
        called["data_build"] = True

    monkeypatch.setattr("hitlist.cli_data._data_build", fake_data_build)

    args = argparse.Namespace(
        command="data",
        data_command="build",
    )
    _handle_data(args)

    captured = capsys.readouterr()
    assert "deprecated" in captured.err
    assert "hitlist build mhc-bundle" in captured.err
    assert called.get("data_build") is True


def test_build_dispatcher_calls_same_handlers_and_warns_on_observations_alias(monkeypatch, capsys):
    """``hitlist build mhc-bundle`` runs cleanly; ``hitlist build observations``
    still runs the same handler with a deprecation notice on stderr."""
    from hitlist.cli_build import _handle_build

    called = []

    def fake_data_build(_args):
        called.append("data_build")

    monkeypatch.setattr("hitlist.cli_build._data_build", fake_data_build)

    _handle_build(argparse.Namespace(command="build", build_command="mhc-bundle"))
    assert capsys.readouterr().err == ""

    _handle_build(argparse.Namespace(command="build", build_command="observations"))
    err = capsys.readouterr().err
    assert "deprecated" in err
    assert "hitlist build mhc-bundle" in err
    assert called == ["data_build", "data_build"]


def test_export_mhc_elution_and_mhc_binding_subcommands_parse():
    """``hitlist export mhc-elution`` (aliases ``ms``, ``observations``) and
    ``hitlist export mhc-binding`` (alias of ``binding``) parse cleanly."""
    from hitlist.cli_export import register as register_export

    parser = argparse.ArgumentParser(prog="hitlist")
    sub = parser.add_subparsers(dest="command")
    register_export(sub)

    for leaf in ("mhc-elution", "ms", "observations"):
        args = parser.parse_args(["export", leaf, "--species", "Homo sapiens"])
        assert args.command == "export"
        assert args.export_command == leaf
        assert args.species == "Homo sapiens"

    for leaf in ("binding", "mhc-binding"):
        args = parser.parse_args(["export", leaf, "--species", "Homo sapiens"])
        assert args.command == "export"
        assert args.export_command == leaf
        assert args.species == "Homo sapiens"
