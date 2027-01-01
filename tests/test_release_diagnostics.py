"""Partial, heartbeat, and signal/timeout-terminated gates retain durable evidence (#1639, #1643)."""

import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/release_diagnostics.py"


@pytest.mark.parametrize("code", [0, 42, 143])
def test_gate_records_output_and_preserves_exit_status(tmp_path, code):
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            str(tmp_path),
            "--",
            sys.executable,
            "-c",
            f'print("last completed test", flush=True); raise SystemExit({code})',
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == code
    receipt = json.loads((tmp_path / "gate.json").read_text())
    assert receipt["status"] == ("success" if code == 0 else "failed")
    assert receipt["returncode"] == code
    assert receipt["timed_out"] is False
    assert receipt["terminating_signal"] is None  # 143 is a shell status, not an OOM diagnosis
    assert "last completed test" in (tmp_path / "gate.log").read_text()
    assert receipt["progress"]["last_output_line"] == "last completed test"
    assert receipt["before"]["files"]
    assert receipt["after"]["files"]


def test_gate_forwards_shutdown_and_retains_signal_evidence(tmp_path):
    ready = tmp_path / "ready"
    code = "from pathlib import Path; import sys, time; Path(sys.argv[1]).touch(); time.sleep(30)"
    process = subprocess.Popen(
        [sys.executable, str(SCRIPT), str(tmp_path), "--", sys.executable, "-c", code, str(ready)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 10
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert ready.exists()
        os.kill(process.pid, signal.SIGTERM)
        process.communicate(timeout=10)
        assert process.returncode == 143
        receipt = json.loads((tmp_path / "gate.json").read_text())
        assert receipt["status"] == "failed"
        assert receipt["terminating_signal"] == signal.SIGTERM
        assert receipt["received_signals"][0]["signal"] == signal.SIGTERM
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()


def test_gate_soft_timeout_preserves_last_test_and_exits_124_on_silent_hang(tmp_path):
    """Soft timeout fires even when a hung child produces zero further stdout (#1639)."""
    child_code = (
        "import time\n"
        "print(\"[test.sh] Resource profile for 'integration'\", flush=True)\n"
        "print('tests/test_alpha.py::test_fast PASSED [ 50%]', flush=True)\n"
        "print('tests/test_beta.py::test_slow_hang ', flush=True)\n"
        "time.sleep(30)\n"
    )
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            str(tmp_path),
            "--timeout-seconds",
            "0.6",
            "--kill-grace-seconds",
            "0.5",
            "--",
            sys.executable,
            "-c",
            child_code,
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 124
    receipt = json.loads((tmp_path / "gate.json").read_text())
    assert receipt["status"] == "timed_out"
    assert receipt["timed_out"] is True
    assert receipt["timeout_seconds"] == pytest.approx(0.6)
    assert int(signal.SIGTERM) in receipt["timeout_signals_sent"]
    assert receipt["progress"]["current_phase"] == "integration"
    assert receipt["progress"]["last_test"] == "tests/test_beta.py::test_slow_hang"
    assert receipt["progress"]["n_tests_completed"] == 1
    assert receipt["before_timeout_kill"]["files"]
    assert receipt["after"]["files"]
    assert "SOFT TIMEOUT" in result.stdout
    assert "tests/test_beta.py::test_slow_hang" in (tmp_path / "gate.log").read_text()


def test_gate_soft_timeout_escalates_sigterm_to_sigkill(tmp_path):
    """A child ignoring SIGTERM is terminated with SIGKILL after grace_seconds (#1639)."""
    child_code = (
        "import signal, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "print('[gw0] [ 10%] PASSED tests/test_stub.py::test_ignores_term', flush=True)\n"
        "time.sleep(30)\n"
    )
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            str(tmp_path),
            "--timeout-seconds",
            "0.4",
            "--kill-grace-seconds",
            "0.3",
            "--",
            sys.executable,
            "-c",
            child_code,
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 124
    receipt = json.loads((tmp_path / "gate.json").read_text())
    assert receipt["timed_out"] is True
    assert receipt["timeout_signals_sent"] == [int(signal.SIGTERM), int(signal.SIGKILL)]
    assert receipt["progress"]["last_test"] == "tests/test_stub.py::test_ignores_term"
    assert receipt["progress"]["n_tests_completed"] == 1


def test_gate_writes_periodic_heartbeat_and_live_progress(tmp_path):
    """Periodic heartbeats write heartbeat.json and emit live stdout progress (#1639, #1643)."""
    hb_path = tmp_path / "heartbeat.json"
    child_code = (
        "from pathlib import Path\n"
        "import sys, time\n"
        "hb = Path(sys.argv[1])\n"
        "print('tests/test_hb.py::test_one PASSED', flush=True)\n"
        "deadline = time.monotonic() + 10\n"
        "while not hb.exists() and time.monotonic() < deadline:\n"
        "    time.sleep(0.02)\n"
        "print('tests/test_hb.py::test_two PASSED', flush=True)\n"
    )
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            str(tmp_path),
            "--heartbeat-seconds",
            "0.2",
            "--",
            sys.executable,
            "-c",
            child_code,
            str(hb_path),
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0
    receipt = json.loads((tmp_path / "gate.json").read_text())
    assert receipt["status"] == "success"
    assert receipt["heartbeat_count"] >= 1
    assert receipt["last_heartbeat"]["progress"]["last_test"] in {
        "tests/test_hb.py::test_one",
        "tests/test_hb.py::test_two",
    }
    assert receipt["progress"]["last_test"] == "tests/test_hb.py::test_two"
    assert receipt["progress"]["n_tests_completed"] == 2
    hb_file = json.loads(hb_path.read_text())
    assert hb_file["snapshot"]["files"]
    assert "[diagnostics] heartbeat #1" in result.stdout
    assert "last_test=tests/test_hb.py::test_one" in result.stdout


def test_ci_integration_and_release_workflows_wire_soft_deadline_and_diagnostics():
    """Both Tests/integration and Release build shard memory-heavy integration phases and retain diagnostics (#1639, #1643, #1705)."""
    tests_wf = yaml.safe_load((ROOT / ".github/workflows/tests.yml").read_text())
    integ = tests_wf["jobs"]["integration"]
    integ_job_seconds = int(integ["timeout-minutes"]) * 60
    shards = integ["strategy"]["matrix"]["shard"]
    assert shards == ["full_observations", "standalone"]
    assert integ["strategy"]["fail-fast"] is False

    run_step = next(
        s for s in integ["steps"] if s.get("name") == "Run integration tests (with coverage)"
    )
    run_cmd = run_step["run"]
    assert "scripts/release_diagnostics.py" in run_cmd
    assert "--integration-shard=" in run_cmd
    assert "--child-oom-score-adj 500" in run_cmd
    assert "--cov=hitlist" in run_cmd
    assert "-vv" in run_cmd
    assert "--durations=" in run_cmd
    m_timeout = re.search(r"--timeout-seconds\s+(\d+)", run_cmd)
    m_hb = re.search(r"--heartbeat-seconds\s+(\d+)", run_cmd)
    assert m_timeout is not None and int(m_timeout.group(1)) < integ_job_seconds - 180
    assert m_hb is not None and int(m_hb.group(1)) > 0
    upload_step = next(
        s for s in integ["steps"] if s.get("name") == "Retain integration diagnostics"
    )
    assert upload_step.get("if") == "always()"

    cov_job = tests_wf["jobs"]["coverage"]
    combine_step = next(
        s for s in cov_job["steps"] if s.get("name") == "Combine unit and integration coverage"
    )
    for shard in shards:
        assert f".coverage.integration-{shard}" in combine_step["run"]

    rel_wf = yaml.safe_load((ROOT / ".github/workflows/release-build.yml").read_text())
    build = rel_wf["jobs"]["build"]
    build_job_seconds = int(build["timeout-minutes"]) * 60
    assert build["env"]["PYTHONUNBUFFERED"] == "1"

    steps = build["steps"]
    step_names = [s.get("name") for s in steps]
    unit_idx = step_names.index("Format, lint, and unit gate")
    pre_cp_idx = step_names.index("Checkpoint pre-integration diagnostics")
    full_obs_idx = step_names.index("Integration gate (full_observations)")
    full_obs_cp_idx = step_names.index("Checkpoint integration diagnostics (full_observations)")
    standalone_idx = step_names.index("Integration gate (standalone)")
    standalone_cp_idx = step_names.index("Checkpoint integration diagnostics (standalone)")
    build_idx = step_names.index("Build and verify release artifacts")
    assert (
        unit_idx
        < pre_cp_idx
        < full_obs_idx
        < full_obs_cp_idx
        < standalone_idx
        < standalone_cp_idx
        < build_idx
    )

    # Durable off-runner checkpoints must run after each major phase before
    # entering the next risky phase so sudden runner loss retains evidence (#1643, #1705).
    for cp_idx in (pre_cp_idx, full_obs_cp_idx, standalone_cp_idx):
        assert steps[cp_idx].get("if") == "always()"
        assert "upload-artifact" in steps[cp_idx].get("uses", "")

    total_soft_seconds = 0
    for idx in (unit_idx, full_obs_idx, standalone_idx, build_idx):
        cmd = steps[idx]["run"]
        assert "scripts/release_diagnostics.py" in cmd
        m_timeout = re.search(r"--timeout-seconds\s+(\d+)", cmd)
        m_hb = re.search(r"--heartbeat-seconds\s+(\d+)", cmd)
        assert m_timeout is not None and int(m_timeout.group(1)) > 0
        assert m_hb is not None and int(m_hb.group(1)) > 0
        assert int(m_timeout.group(1)) < build_job_seconds - 180
        total_soft_seconds += int(m_timeout.group(1))
    # Integration gates must preserve --integration-only, disjoint sharding, and full artifact checks.
    assert "./lint.sh" in steps[unit_idx]["run"]
    assert "./test.sh --retry-memory" in steps[unit_idx]["run"]
    assert (
        "./test.sh --integration-only --retry-memory --integration-shard=full_observations"
        in steps[full_obs_idx]["run"]
    )
    assert "--child-oom-score-adj 500" in steps[full_obs_idx]["run"]
    assert (
        "./test.sh --integration-only --retry-memory --integration-shard=standalone"
        in steps[standalone_idx]["run"]
    )
    assert "--child-oom-score-adj 500" in steps[standalone_idx]["run"]
    assert "python -m build" in steps[build_idx]["run"]
    assert "check_distribution_license.py" in steps[build_idx]["run"]
    assert "twine check" in steps[build_idx]["run"]
    assert "release_artifacts.py write" in steps[build_idx]["run"]
    assert total_soft_seconds > 0


def test_integration_shards_partition_all_integration_tests_exhaustively():
    """--integration-shard=full_observations and standalone partition -m integration with zero overlap or drift (#1705)."""

    def _collect(shard: str) -> set[str]:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "tests/",
                "-m",
                "integration",
                f"--integration-shard={shard}",
                "--collect-only",
                "-q",
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        return {
            line.strip()
            for line in proc.stdout.splitlines()
            if line.strip().startswith("tests/") and "::" in line
        }

    all_nodes = _collect("all")
    full_obs_nodes = _collect("full_observations")
    standalone_nodes = _collect("standalone")
    assert all_nodes
    assert full_obs_nodes
    assert standalone_nodes
    assert full_obs_nodes.isdisjoint(standalone_nodes)
    assert (full_obs_nodes | standalone_nodes) == all_nodes


def test_gate_tracks_phase_transitions_and_writes_phase_json(tmp_path):
    """Phase transitions write durable phase.json and ordered phase_history (#1643)."""
    child_code = (
        "print('==> Running lint checks...', flush=True)\n"
        "print(\"[test.sh] Resource profile for 'not integration'\", flush=True)\n"
        "print('tests/test_sample.py .... [ 50%]', flush=True)\n"
        "print(\"[test.sh] Resource profile for 'integration'\", flush=True)\n"
        "print('tests/test_integ.py::test_full PASSED [100%]', flush=True)\n"
        "print('==> Building distribution...', flush=True)\n"
        "print('==> Verifying distribution license metadata...', flush=True)\n"
    )
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(tmp_path), "--", sys.executable, "-c", child_code],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0
    receipt = json.loads((tmp_path / "gate.json").read_text())
    phase_doc = json.loads((tmp_path / "phase.json").read_text())
    phases = [entry["phase"] for entry in receipt["phase_history"]]
    assert phases == ["lint", "not integration", "integration", "build", "license"]
    assert receipt["progress"]["current_phase"] == "license"
    assert receipt["progress"]["last_test"] == "tests/test_integ.py::test_full"
    assert receipt["progress"]["n_tests_completed"] == 1
    assert phase_doc["status"] == "success"
    assert phase_doc["current_phase"] == "license"
    assert [entry["phase"] for entry in phase_doc["phase_history"]] == phases


def test_source_qualification_workflows_bound_integration_memory_budget():
    """Source-only workflows on ubuntu-latest must not inherit the 14 GiB full-corpus guard (#1696)."""
    for workflow_name in ("netmhcstabpan-stability.yml", "perturbation-quantities.yml"):
        wf = yaml.safe_load((ROOT / ".github/workflows" / workflow_name).read_text())
        env = wf["jobs"]["source"]["env"]
        assert "INTEGRATION_PER_WORKER_GB" in env, workflow_name
        budget = float(env["INTEGRATION_PER_WORKER_GB"])
        assert 0 < budget <= 8, (workflow_name, budget)


def test_gate_records_child_oom_score_adj_and_validates_bounds(tmp_path):
    """--child-oom-score-adj records the configured OOM preference and rejects out-of-range values (#1705)."""
    ok_dir = tmp_path / "ok"
    result = subprocess.run(
        [
            sys.executable,
            "-W",
            "error",
            str(SCRIPT),
            str(ok_dir),
            "--child-oom-score-adj",
            "500",
            "--",
            sys.executable,
            "-c",
            "print('oom-protected child ok', flush=True)",
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    receipt = json.loads((ok_dir / "gate.json").read_text())
    assert receipt["child_oom_score_adj"] == 500

    bad = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            str(tmp_path / "bad"),
            "--child-oom-score-adj",
            "1001",
            "--",
            sys.executable,
            "-c",
            "pass",
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert bad.returncode != 0
    assert "child_oom_score_adj" in bad.stderr


def test_full_observations_fixture_has_no_disk_copy(tmp_path, monkeypatch):
    import pandas as pd

    from tests import conftest

    frame = pd.DataFrame({"peptide": ["SIINFEKL"]})
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("hitlist.observations.is_built", lambda: True)
    monkeypatch.setattr("hitlist.export.generate_observations_table", lambda: frame)

    assert conftest.full_observations_df.__wrapped__() is frame
    assert not list(tmp_path.iterdir())


def test_full_observations_uses_one_worker(tmp_path):
    """Exercise real xdist scheduling with an inexpensive replacement fixture."""
    pytest.importorskip("xdist")
    probe = tmp_path / "test_sharing.py"
    probe.write_text(
        """import pytest
from pathlib import Path

@pytest.fixture(scope="session")
def full_observations_df(worker_id):
    Path(__file__).with_name(worker_id + ".built").touch()
    return worker_id

@pytest.mark.parametrize("case", range(8))
def test_shared(full_observations_df, case):
    assert full_observations_df
"""
    )
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "tests.conftest", "-n", "2", "-q", str(probe)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "8 passed" in proc.stdout
    assert len(list(tmp_path.glob("gw*.built"))) == 1


@pytest.mark.skipif(sys.platform not in {"darwin", "linux"}, reason="POSIX file limit")
def test_fixture_file_limit_preserves_stricter_limits_and_restores_state(monkeypatch):
    import resource
    from contextlib import contextmanager

    from tests import conftest

    inherited, _ = resource.getrlimit(resource.RLIMIT_FSIZE)
    assert 0 <= inherited <= 950_000_000
    changes = []
    monkeypatch.setattr(resource, "setrlimit", lambda key, limits: changes.append((key, limits)))
    guard = contextmanager(conftest.bound_test_file_size.__wrapped__)
    unlimited = resource.RLIM_INFINITY
    monkeypatch.setattr(resource, "getrlimit", lambda key: (1024, unlimited))
    with guard():
        assert changes == []

    monkeypatch.setattr(resource, "getrlimit", lambda key: (unlimited, unlimited))
    with guard():
        assert changes == [(resource.RLIMIT_FSIZE, (950_000_000, unlimited))]
    assert changes[-1] == (resource.RLIMIT_FSIZE, (unlimited, unlimited))
