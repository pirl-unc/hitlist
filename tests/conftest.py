"""Shared test fixtures.

The full observations export is expensive to build and too large to duplicate
in pytest's retained temporary directories. Keep one session frame and send all
of its consumers to the same xdist worker. Serial runs use the same fixture.
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path

import pytest

from tests.mhcgnomes_floor_check import check as _check_mhcgnomes_floor

# Keep accidental full-corpus writes below 1 GB, even for direct pytest
# invocations. RLIMIT_FSIZE limits each file, not cumulative test I/O.
_MAX_TEST_FILE_BYTES = 950_000_000


@pytest.fixture(scope="session", autouse=True)
def bound_test_file_size():
    """Guard test workers and their children without raising a stricter inherited limit."""
    if sys.platform not in {"darwin", "linux"}:
        yield
        return

    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    if soft != resource.RLIM_INFINITY and soft <= _MAX_TEST_FILE_BYTES:
        yield
        return

    resource.setrlimit(resource.RLIMIT_FSIZE, (_MAX_TEST_FILE_BYTES, hard))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))


@pytest.fixture
def threaded_parent():
    """Keep a live parent thread during process-start regressions (#541)."""
    stop = threading.Event()
    thread = threading.Thread(target=stop.wait)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=5)
        assert not thread.is_alive()


def pytest_configure(config):
    """Fail the whole session immediately, with one clear message, when the
    installed ``mhcgnomes`` predates this project's declared floor (#467) --
    instead of 200+ scattered ``AttributeError``\\ s with nothing connecting
    any one traceback back to the actual cause. Runs once, before collection.
    """
    # pytest-xdist defaults to distributing individual tests across workers.
    # loadgroup preserves that behavior for ungrouped tests and lets the
    # full-corpus tests share a single session fixture (#1868).
    options = getattr(config, "option", None)
    if getattr(options, "dist", None) == "load":
        options.dist = "loadgroup"
    elif hasattr(config, "workerinput"):
        # Workers reparse the original argv and reset dist to "no" before
        # pytest_configure. They must send the group names to the controller.
        options.loadgroup = True

    message = _check_mhcgnomes_floor()
    if message:
        pytest.exit(message, returncode=1)


@pytest.fixture(autouse=True)
def isolated_unit_data_dir(request, tmp_path, tmp_path_factory, monkeypatch):
    """Ordinary tests cannot pick up a developer's or CI's installed corpus.

    Tests can override this with their own paths or explicitly exercise directory
    resolution. Integration tests retain the configured canonical corpus.
    """
    if request.node.get_closest_marker("integration") is None:
        import pandas as pd
        import pyarrow.parquet as pq

        from hitlist import downloads

        corpus = downloads.data_dir().resolve()
        owned = tmp_path_factory.getbasetemp().resolve()
        package_data = Path(downloads.__file__).resolve().parent / "data"
        reference_dirs = {
            package_data / "bulk_proteomics",
            package_data / "supplementary",
        }

        def bounded_read(original):
            def read(source, *args, **kwargs):
                try:
                    path = Path(source).resolve()
                except TypeError:
                    return original(source, *args, **kwargs)
                if (
                    owned not in path.parents
                    and path.is_file()
                    and (
                        path.parent == corpus
                        or path.parent in reference_dirs
                        or path.stat().st_size > 10 * 1024**2
                    )
                ):
                    raise RuntimeError(
                        f"Full reference data requires an integration test: {path}. "
                        "Use small test-owned fixtures for unit contracts."
                    )
                return original(source, *args, **kwargs)

            return read

        monkeypatch.setattr(pd, "read_csv", bounded_read(pd.read_csv))
        monkeypatch.setattr(pd, "read_parquet", bounded_read(pd.read_parquet))
        monkeypatch.setattr(pq, "read_table", bounded_read(pq.read_table))
        monkeypatch.setattr(downloads, "_override_data_dir", tmp_path / "hitlist-data")


@pytest.fixture
def _isolated_curation_root(tmp_path, monkeypatch):
    """Shared base for a test-isolated curation YAML tree (#471, #474).

    Copies the packaged ``pmid_overrides.yaml`` / ``tissue_categories.yaml``
    / ``monoallelic_lines.yaml`` / ``cell_lines.yaml`` into an isolated temp
    dir and points ``curation._data_path`` / ``cell_name_parser._registry_path``
    at it, clearing every curation ``lru_cache`` on setup and teardown.

    Every curation loader this touches is process-global, keyed on no
    arguments or on a PMID that can collide with a real one, so a value
    cached under this fixture's fake data survives ``monkeypatch``'s own
    teardown (which only restores ``_data_path``, not whatever got cached
    while it was patched) and leaks into whatever test runs next on the
    same xdist worker. #448's ``curation_referencing_uncached_asset`` shipped
    without this and stayed safe only because nothing in its call graph
    happened to reach ``load_pmid_overrides()`` -- until #471 gave
    ``load_supplementary_manifest`` an indirect path to it, and the leak
    failed 23 unrelated tests on the very next deploy. One fixture with an
    unconditional clear, reused everywhere a test needs this, is the version
    that survives the next such addition -- see #474.

    Callers overwrite ``pmid_overrides.yaml`` with their own fake content
    before the test body runs; nothing here calls a cached loader in
    between, so the caller's final content is always what gets read first.
    """
    from hitlist import cell_name_parser, curation

    data_root = tmp_path / "curation"
    data_root.mkdir()
    for name in ("pmid_overrides.yaml", "tissue_categories.yaml", "monoallelic_lines.yaml"):
        (data_root / name).write_bytes(Path(curation._data_path(name)).read_bytes())
    (data_root / "cell_lines.yaml").write_bytes(cell_name_parser._registry_path().read_bytes())
    monkeypatch.setattr(curation, "_data_path", lambda name: str(data_root / name))
    monkeypatch.setattr(cell_name_parser, "_registry_path", lambda: data_root / "cell_lines.yaml")
    curation._clear_curation_caches()
    yield data_root
    curation._clear_curation_caches()


@pytest.fixture(scope="session")
def full_supplementary_df():
    """One canonical classified scan, shared by read-only full-data assertions."""
    from hitlist.supplement import scan_supplementary

    return scan_supplementary()


@pytest.fixture(scope="session")
def full_observations_df():
    """One read-only, unfiltered export. Select columns before filtering rows."""
    from hitlist.export import generate_observations_table
    from hitlist.observations import is_built

    if not is_built():
        pytest.skip("Observations table not built")

    return generate_observations_table()


def pytest_addoption(parser):
    """Add optional integration shard selector for bounded-memory CI (#1705)."""
    parser.addoption(
        "--integration-shard",
        action="store",
        default="all",
        choices=("all", "full_observations", "standalone"),
        help=(
            "Partition tests by whether they require the session-scoped "
            "'full_observations_df' fixture so CI never stacks that ~15 GiB "
            "fixture with independent multi-GB corpus builders (#1705)."
        ),
    )


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    """Auto-tag tests that depend on the built observations corpus.

    Any test that requests ``full_observations_df`` or ``full_supplementary_df`` is implicitly an
    integration test — it cannot run without the built parquet, takes
    seconds-to-minutes per call after the session fixture warms, and
    is the dominant cost driver for ``./test.sh``. Marking them
    automatically means the default ``-m "not integration"`` filter
    just works without each test author remembering to add the tag.

    Tests that internally call ``hitlist.observations.is_built()`` and
    branch on the result aren't auto-marked here because some of them
    intentionally test the not-built error path; those carry an
    explicit ``@pytest.mark.integration`` decorator instead.
    """
    integration = pytest.mark.integration
    for item in items:
        fixtures = getattr(item, "fixturenames", ())
        if {"full_observations_df", "full_supplementary_df"}.intersection(fixtures):
            item.add_marker(integration)
        if config.pluginmanager.hasplugin("xdist"):
            for shared in ("full_observations_df", "full_supplementary_df", "depmap_index"):
                if shared in fixtures:
                    item.add_marker(pytest.mark.xdist_group(shared))

    shard = config.getoption("--integration-shard")
    if shard != "all":
        selected = []
        deselected = []
        for item in items:
            uses_full_obs = "full_observations_df" in getattr(item, "fixturenames", ())
            if (shard == "full_observations" and uses_full_obs) or (
                shard == "standalone" and not uses_full_obs
            ):
                selected.append(item)
            else:
                deselected.append(item)
        if deselected:
            config.hook.pytest_deselected(items=deselected)
            items[:] = selected
