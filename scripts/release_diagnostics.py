"""Retain release- and integration-gate output, resource snapshots, heartbeats and exit evidence.

These are diagnostics, never approval to publish. A runner shutdown can prevent
post-job uploads, so line-buffered live Actions logs and periodic heartbeats
remain essential evidence (#1639, #1643).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import queue
import re
import resource
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_TEST_NODE_RE = re.compile(r"\b(tests/[^\s]+\.py::[^\s]+)")
_TEST_FILE_RE = re.compile(r"\b(tests/[^\s]+\.py)\b")
_TEST_OUTCOME_RE = re.compile(r"\b(PASSED|FAILED|SKIPPED|XFAIL|XPASS|ERROR)\b")
_PHASE_RE = re.compile(r"\[test\.sh\]\s+Resource profile for '([^']+)'")
_BANNER_PHASES = (
    ("==> Running lint checks", "lint"),
    ("==> Running tests", "tests"),
    ("==> Building distribution", "build"),
    ("==> Verifying distribution license metadata", "license"),
)


def snapshot() -> dict[str, Any]:
    files = ["/proc/meminfo", "/proc/pressure/memory", "/proc/self/cgroup"]
    cgroup = Path("/sys/fs/cgroup")
    membership = Path("/proc/self/cgroup")
    if membership.exists():
        for line in membership.read_text().splitlines():
            if line.startswith("0::"):
                candidate = cgroup / line[3:].lstrip("/")
                if candidate.is_dir():
                    cgroup = candidate
    files += [
        str(cgroup / name)
        for name in (
            "memory.current",
            "memory.peak",
            "memory.max",
            "memory.events",
            "memory.swap.current",
            "memory.swap.max",
            "memory.swap.events",
        )
    ]
    result: dict[str, Any] = {"timestamp": datetime.now(timezone.utc).isoformat(), "files": {}}
    for filename in files:
        try:
            result["files"][filename] = Path(filename).read_text()
        except OSError as error:
            result["files"][filename] = {"unavailable": str(error)}
    return result


def summarize_memory(snap: dict[str, Any]) -> dict[str, str]:
    """Extract compact human-readable memory/swap figures from a snapshot for live logs."""
    files = snap.get("files") or {}
    summary: dict[str, str] = {}
    meminfo = files.get("/proc/meminfo")
    if isinstance(meminfo, str):
        for key in ("MemAvailable", "SwapFree", "SwapTotal"):
            match = re.search(rf"^{key}:\s+(\d+\s+\w+)", meminfo, re.MULTILINE)
            if match:
                summary[key] = match.group(1)
    for path, content in files.items():
        if not isinstance(content, str):
            continue
        name = Path(path).name
        if name in ("memory.current", "memory.peak", "memory.swap.current"):
            text = content.strip()
            if text.isdigit():
                summary[name] = f"{int(text) / (1024**3):.2f}GiB"
            elif text:
                summary[name] = text
    return summary


def write_json(path: Path, value: Any) -> None:
    """Atomically write JSON with fsync so sudden runner loss never corrupts diagnostics."""
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp_path, path)


def _update_progress(state: dict[str, Any], line: str, elapsed: float) -> str | None:
    stripped = line.strip()
    if not stripped:
        return None
    state["last_output_line"] = stripped[:500]
    state["last_output_elapsed_seconds"] = round(elapsed, 2)
    new_phase: str | None = None
    phase_match = _PHASE_RE.search(stripped)
    if phase_match:
        new_phase = phase_match.group(1)
    else:
        for prefix, phase_name in _BANNER_PHASES:
            if prefix in stripped:
                new_phase = phase_name
                break
    phase_changed: str | None = None
    if new_phase is not None and new_phase != state["current_phase"]:
        state["current_phase"] = new_phase
        phase_changed = new_phase
    node_match = _TEST_NODE_RE.search(stripped)
    if node_match:
        state["last_test"] = node_match.group(1)
        if _TEST_OUTCOME_RE.search(stripped):
            state["n_tests_completed"] += 1
    else:
        file_match = _TEST_FILE_RE.search(stripped)
        if file_match and not stripped.startswith("[test.sh]"):
            state["last_test"] = file_match.group(1)
    return phase_changed


def _terminate_process_group(
    process: subprocess.Popen[str],
    *,
    grace_seconds: float,
    drain_fn: Any,
) -> list[int]:
    """Send SIGTERM to child process group, escalating to SIGKILL after grace_seconds."""
    sent: list[int] = []
    if process.poll() is not None:
        return sent
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
        sent.append(int(signal.SIGTERM))
    deadline = time.monotonic() + max(0.0, grace_seconds)
    while process.poll() is None and time.monotonic() < deadline:
        drain_fn(min(0.2, max(0.01, deadline - time.monotonic())))
    if process.poll() is None:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
            sent.append(int(signal.SIGKILL))
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(timeout=10)
    drain_fn(0.2)
    return sent


def _make_child_preexec(child_oom_score_adj: int | None) -> Any:
    """Return a child preexec hook that raises OOM score before exec on Linux (#1705)."""
    if child_oom_score_adj is None:
        return None

    def _configure_child() -> None:
        with contextlib.suppress(OSError):
            Path("/proc/self/oom_score_adj").write_text(f"{child_oom_score_adj}\n")

    return _configure_child


def run_gate(
    directory: Path,
    command: list[str],
    *,
    timeout_seconds: float | None = None,
    kill_grace_seconds: float = 30.0,
    heartbeat_seconds: float | None = None,
    child_oom_score_adj: int | None = None,
) -> int:
    if timeout_seconds is not None and timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive when set")
    if heartbeat_seconds is not None and heartbeat_seconds <= 0:
        raise ValueError("heartbeat_seconds must be positive when set")
    if kill_grace_seconds < 0:
        raise ValueError("kill_grace_seconds must be non-negative")
    if child_oom_score_adj is not None and not (-1000 <= child_oom_score_adj <= 1000):
        raise ValueError("child_oom_score_adj must be between -1000 and 1000")

    directory.mkdir(parents=True, exist_ok=True)
    progress: dict[str, Any] = {
        "current_phase": None,
        "last_test": None,
        "last_output_line": None,
        "last_output_elapsed_seconds": None,
        "n_tests_completed": 0,
    }
    receipt: dict[str, Any] = {
        "schema_version": 2,
        "status": "running",
        "command": command,
        "timeout_seconds": timeout_seconds,
        "heartbeat_seconds": heartbeat_seconds,
        "child_oom_score_adj": child_oom_score_adj,
        "timed_out": False,
        "received_signals": [],
        "timeout_signals_sent": [],
        "heartbeat_count": 0,
        "last_heartbeat": None,
        "phase_history": [],
        "before": snapshot(),
        "workflow_run_id": os.environ.get("GITHUB_RUN_ID"),
        "workflow_run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT"),
        "source_commit": os.environ.get("GITHUB_SHA"),
    }
    receipt_path = directory / "gate.json"
    heartbeat_path = directory / "heartbeat.json"
    phase_path = directory / "phase.json"
    write_json(receipt_path, receipt)
    write_json(
        phase_path,
        {
            "status": "running",
            "current_phase": None,
            "elapsed_seconds": 0.0,
            "progress": dict(progress),
            "memory_summary": summarize_memory(receipt["before"]),
            "phase_history": [],
        },
    )
    started = time.monotonic()
    process: subprocess.Popen[str] | None = None
    previous: dict[int, Any] = {}
    line_queue: queue.Queue[str | None] = queue.Queue()

    def forward(number: int, _frame: Any) -> None:
        receipt["received_signals"].append(
            {"signal": number, "elapsed_seconds": round(time.monotonic() - started, 2)}
        )
        receipt["progress"] = dict(progress)
        write_json(receipt_path, receipt)
        if process is not None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, number)

    def reader_thread(stream: Any) -> None:
        try:
            for line in stream:
                line_queue.put(line)
        finally:
            line_queue.put(None)

    try:
        for number in (signal.SIGTERM, signal.SIGINT):
            previous[number] = signal.signal(number, forward)
        with (directory / "gate.log").open("w", buffering=1) as log:
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                start_new_session=True,
                preexec_fn=_make_child_preexec(child_oom_score_adj),
            )
            assert process.stdout is not None
            thread = threading.Thread(target=reader_thread, args=(process.stdout,), daemon=True)
            thread.start()
            eof_seen = False

            def emit_line(line: str) -> None:
                log.write(line)
                print(line, end="", flush=True)
                elapsed = time.monotonic() - started
                changed_phase = _update_progress(progress, line, elapsed)
                if changed_phase is not None:
                    snap = snapshot()
                    mem = summarize_memory(snap)
                    entry = {
                        "phase": changed_phase,
                        "timestamp": snap["timestamp"],
                        "elapsed_seconds": round(elapsed, 2),
                        "memory_summary": mem,
                        "last_test": progress["last_test"],
                        "n_tests_completed": progress["n_tests_completed"],
                    }
                    receipt["phase_history"].append(entry)
                    receipt["progress"] = dict(progress)
                    write_json(
                        phase_path,
                        {
                            "status": "running",
                            "current_phase": changed_phase,
                            "elapsed_seconds": round(elapsed, 2),
                            "progress": dict(progress),
                            "memory_summary": mem,
                            "phase_history": list(receipt["phase_history"]),
                        },
                    )
                    write_json(receipt_path, receipt)
                    log.flush()
                    with contextlib.suppress(OSError):
                        os.fsync(log.fileno())

            def drain(wait_budget: float) -> None:
                nonlocal eof_seen
                end = time.monotonic() + wait_budget
                while not eof_seen:
                    remaining = end - time.monotonic()
                    if remaining <= 0:
                        break
                    try:
                        item = line_queue.get(timeout=min(0.1, remaining))
                    except queue.Empty:
                        continue
                    if item is None:
                        eof_seen = True
                        break
                    emit_line(item)

            next_heartbeat = (started + heartbeat_seconds) if heartbeat_seconds else None
            soft_deadline = (started + timeout_seconds) if timeout_seconds else None

            while not eof_seen:
                now = time.monotonic()
                if soft_deadline is not None and now >= soft_deadline:
                    elapsed = round(now - started, 2)
                    idle = (
                        round(elapsed - progress["last_output_elapsed_seconds"], 2)
                        if progress["last_output_elapsed_seconds"] is not None
                        else elapsed
                    )
                    snap = snapshot()
                    receipt["timed_out"] = True
                    receipt["timeout_elapsed_seconds"] = elapsed
                    receipt["before_timeout_kill"] = snap
                    receipt["progress"] = dict(progress)
                    write_json(receipt_path, receipt)
                    mem = summarize_memory(snap)
                    notice = (
                        f"[diagnostics] SOFT TIMEOUT after {elapsed:.1f}s "
                        f"(limit={timeout_seconds:.1f}s, idle={idle:.1f}s, "
                        f"phase={progress['current_phase'] or '-'}, "
                        f"completed={progress['n_tests_completed']}, "
                        f"last_test={progress['last_test'] or '-'}, "
                        f"mem={mem or '-'})\n"
                    )
                    log.write(notice)
                    print(notice, end="", flush=True)
                    receipt["timeout_signals_sent"] = _terminate_process_group(
                        process,
                        grace_seconds=kill_grace_seconds,
                        drain_fn=drain,
                    )
                    break

                if next_heartbeat is not None and now >= next_heartbeat:
                    elapsed = round(now - started, 2)
                    idle = (
                        round(elapsed - progress["last_output_elapsed_seconds"], 2)
                        if progress["last_output_elapsed_seconds"] is not None
                        else elapsed
                    )
                    snap = snapshot()
                    mem = summarize_memory(snap)
                    hb = {
                        "elapsed_seconds": elapsed,
                        "seconds_since_last_output": idle,
                        "progress": dict(progress),
                        "memory_summary": mem,
                        "snapshot": snap,
                    }
                    write_json(heartbeat_path, hb)
                    write_json(
                        phase_path,
                        {
                            "status": "running",
                            "current_phase": progress["current_phase"],
                            "elapsed_seconds": elapsed,
                            "seconds_since_last_output": idle,
                            "progress": dict(progress),
                            "memory_summary": mem,
                            "phase_history": list(receipt["phase_history"]),
                        },
                    )
                    receipt["heartbeat_count"] += 1
                    receipt["last_heartbeat"] = {
                        "elapsed_seconds": elapsed,
                        "seconds_since_last_output": idle,
                        "memory_summary": mem,
                        "progress": dict(progress),
                    }
                    receipt["progress"] = dict(progress)
                    write_json(receipt_path, receipt)
                    hb_line = (
                        f"[diagnostics] heartbeat #{receipt['heartbeat_count']} "
                        f"t={elapsed:.1f}s idle={idle:.1f}s "
                        f"phase={progress['current_phase'] or '-'} "
                        f"completed={progress['n_tests_completed']} "
                        f"last_test={progress['last_test'] or '-'} "
                        f"mem={mem or '-'}\n"
                    )
                    log.write(hb_line)
                    log.flush()
                    with contextlib.suppress(OSError):
                        os.fsync(log.fileno())
                    print(hb_line, end="", flush=True)
                    while next_heartbeat <= now:
                        next_heartbeat += heartbeat_seconds

                wait_for = 0.25
                if soft_deadline is not None:
                    wait_for = min(wait_for, max(0.01, soft_deadline - now))
                if next_heartbeat is not None:
                    wait_for = min(wait_for, max(0.01, next_heartbeat - now))

                try:
                    item = line_queue.get(timeout=wait_for)
                except queue.Empty:
                    continue
                if item is None:
                    eof_seen = True
                    break
                emit_line(item)

            thread.join(timeout=5)
            returncode = process.wait()

        receipt["returncode"] = returncode
        receipt["terminating_signal"] = -returncode if returncode < 0 else None
        receipt["progress"] = dict(progress)
        if receipt["timed_out"]:
            receipt["status"] = "timed_out"
            return 124
        # Shell exit 143 alone is not proof of either SIGTERM provenance or OOM.
        receipt["status"] = (
            "success" if returncode == 0 and not receipt["received_signals"] else "failed"
        )
        if receipt["received_signals"] and returncode == 0:
            return 128 + receipt["received_signals"][0]["signal"]
        return 128 - returncode if returncode < 0 else returncode
    except BaseException as error:
        receipt.update(
            status="failed",
            progress=dict(progress),
            error={"type": type(error).__name__, "message": str(error)},
        )
        raise
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)
        receipt["after"] = snapshot()
        receipt["wall_seconds"] = round(time.monotonic() - started, 3)
        receipt["progress"] = dict(progress)
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        receipt["children"] = {
            "cpu_seconds": round(usage.ru_utime + usage.ru_stime, 3),
            "peak_process_rss_bytes": usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024),
            "rss_scope": "largest child process high-water mark; not simultaneous tree total",
        }
        write_json(
            phase_path,
            {
                "status": receipt["status"],
                "current_phase": progress["current_phase"],
                "elapsed_seconds": receipt["wall_seconds"],
                "progress": dict(progress),
                "memory_summary": summarize_memory(receipt["after"]),
                "phase_history": list(receipt["phase_history"]),
            },
        )
        write_json(receipt_path, receipt)


def parse_cli_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=None,
        help="Soft deadline in seconds before the CI platform hard timeout (exits 124 cleanly).",
    )
    parser.add_argument(
        "--kill-grace-seconds",
        type=float,
        default=30.0,
        help="Seconds to wait after SIGTERM before escalating to SIGKILL on soft timeout.",
    )
    parser.add_argument(
        "--heartbeat-seconds",
        type=float,
        default=None,
        help="Periodic interval in seconds to write heartbeat.json and emit live resource progress.",
    )
    parser.add_argument(
        "--child-oom-score-adj",
        type=int,
        default=None,
        help=(
            "Optional Linux /proc/self/oom_score_adj (-1000..1000) applied to the child "
            "process group so the kernel OOM-reaps the test workload before the CI runner (#1705)."
        ),
    )
    if "--" in argv:
        split_at = argv.index("--")
        parsed = parser.parse_args(argv[:split_at])
        command = argv[split_at + 1 :]
    else:
        parser.add_argument("command", nargs=argparse.REMAINDER)
        parsed = parser.parse_args(argv)
        command = parsed.command
    if not command:
        parser.error("a gate command is required")
    return parsed, command


if __name__ == "__main__":
    args, command = parse_cli_args(sys.argv[1:])
    sys.exit(
        run_gate(
            args.directory,
            command,
            timeout_seconds=args.timeout_seconds,
            kill_grace_seconds=args.kill_grace_seconds,
            heartbeat_seconds=args.heartbeat_seconds,
            child_oom_score_adj=args.child_oom_score_adj,
        )
    )
