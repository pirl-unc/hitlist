#!/usr/bin/env bash
# Run the hitlist test suite with a memory- and CPU-aware pytest-xdist
# worker count.
#
# Default: skip integration tests (those that exercise the built
# ``observations.parquet`` corpus). Pass ``--all`` to include them.
# ``./deploy.sh`` always runs the full set so deploys remain safe.
#
# See ~/code/trufflepig/test.sh for the worker-cap rationale: running
# several sibling repos' suites concurrently can fork-bomb the laptop,
# so we cap workers at min(cpu_reserve, available_RAM / PER_WORKER_GB).
#
# ``--all`` runs as TWO separate pytest processes, not one (#483):
# non-integration first, then integration. CI has done this since
# #272/#274 — a fresh process for the session-scoped ``full_observations_df``
# fixture, rather than one that already carries whatever the preceding
# ~1500 non-integration tests left allocated (freed objects don't
# necessarily return pages to the OS; a long-lived interpreter's heap
# only gets more fragmented). ``deploy.sh``'s single combined pass hit
# this directly: two sessions independently got OOM-killed by the OS
# running ``--all`` as one process on an otherwise memory-constrained
# machine, even down to a single worker. Splitting doesn't fix that
# ceiling by itself, but it removes one avoidable multiplier on it, and
# the integration pass gets its own, more conservative worker budget
# instead of inheriting the light pass's.
#
# xdist is optional — fall back to serial pytest when it isn't
# installed.
#
# See issues #223, #244, #262, #440, #483.
#
# Preflight memory guard (#483): if available memory can't even cover
# TEST_SH_MIN workers at the pass's own per-worker budget, abort with a
# clear message instead of silently forcing TEST_SH_MIN anyway and letting
# the OS SIGKILL pytest later with no useful signal. Both prior OOM kills
# this issue was filed from would have hit this guard instead of burning
# 10+ minutes of test progress on an ambiguous "process vanished".
#
# Tunables (env vars):
#   PER_WORKER_GB               non-integration per-worker budget in GB (default: 2.5)
#   INTEGRATION_PER_WORKER_GB   integration per-worker budget in GiB
#                               (default: Linux 14, macOS/other 24)
#   TEST_SH_MIN                 floor on workers (default: 1); also the preflight guard's
#                               worker-count target -- lower it to relax the guard
#   TEST_SH_MAX                 hard ceiling on workers, both passes (default: unset)
#   TEST_SH_UNIT_MAX            optional per-phase ceiling for non-integration pass (default: TEST_SH_MAX)
#   TEST_SH_INTEGRATION_MAX     optional per-phase ceiling for integration pass (default: TEST_SH_MAX)
#   TEST_SH_CPU_RESERVE         optional explicit CPU core reserve (default: unset = 1 on 2-3 CPUs, 2 on 4+;
#                               set to 0 on dedicated CI runners to use all available cores)
#   TEST_SH_MEMORY_RETRY_DELAY_SECONDS  delay for --retry-memory (default: 120)
#   TEST_SH_ALLOW_UNKNOWN_MEMORY       explicit opt-in to one worker when the
#                                      memory probe fails (default: 0)
#   TEST_SH_PROFILE                   report elapsed time and peak RSS per phase
#                                      using /usr/bin/time (default: 1)
#   TEST_SH_NO_COV                    set to 1 to omit --cov flags (default: 0;
#                                      used by release-build.yml since coverage is
#                                      already measured by Tests/coverage)
#
# --retry-memory retries a refused memory preflight once per phase, before
# pytest starts. A passed phase is never replayed and test failures are not retried.

set -eo pipefail

PER_WORKER_GB="${PER_WORKER_GB:-2.5}"
TEST_SH_MIN="${TEST_SH_MIN:-1}"
TEST_SH_MAX="${TEST_SH_MAX:-0}"
TEST_SH_UNIT_MAX="${TEST_SH_UNIT_MAX:-$TEST_SH_MAX}"
TEST_SH_INTEGRATION_MAX="${TEST_SH_INTEGRATION_MAX:-$TEST_SH_MAX}"
TEST_SH_CPU_RESERVE="${TEST_SH_CPU_RESERVE:-}"
TEST_SH_MEMORY_RETRY_DELAY_SECONDS="${TEST_SH_MEMORY_RETRY_DELAY_SECONDS:-120}"
TEST_SH_ALLOW_UNKNOWN_MEMORY="${TEST_SH_ALLOW_UNKNOWN_MEMORY:-0}"
TEST_SH_PROFILE="${TEST_SH_PROFILE:-1}"
TEST_SH_NO_COV="${TEST_SH_NO_COV:-0}"

log() { printf '[test.sh] %s\n' "$*" >&2; }

case "$(uname -s)" in
    Darwin) OS=macos ;;
    Linux)  OS=linux ;;
    *)      OS=unknown ;;
esac

# Linux full-corpus validation peaked at ~11.6 GiB RSS (#636). macOS
# compressed pages make RSS an underestimate: the measured integration
# physical footprint was ~19.5 GB (#603). Include platform-specific headroom.
# Ordinary units use tiny inputs; full bulk/supplement data is integration.
if [[ "$OS" == "linux" ]]; then
    INTEGRATION_PER_WORKER_GB="${INTEGRATION_PER_WORKER_GB:-14}"
else
    INTEGRATION_PER_WORKER_GB="${INTEGRATION_PER_WORKER_GB:-24}"
fi

cpu_count() {
    local n=""
    if command -v getconf >/dev/null 2>&1; then
        n=$(getconf _NPROCESSORS_ONLN 2>/dev/null || true)
    fi
    if [[ -z "$n" && "$OS" == "macos" ]]; then
        n=$(sysctl -n hw.logicalcpu 2>/dev/null || true)
    fi
    if [[ -z "$n" && -r /proc/cpuinfo ]]; then
        n=$(grep -c '^processor' /proc/cpuinfo 2>/dev/null || true)
    fi
    if [[ -z "$n" || "$n" -lt 1 ]]; then n=1; fi
    echo "$n"
}

cpu_cap() {
    local c="$1"
    if [[ -n "$TEST_SH_CPU_RESERVE" ]]; then
        local cap=$(( c - TEST_SH_CPU_RESERVE ))
        if (( cap < 1 )); then cap=1; fi
        echo "$cap"
        return
    fi
    if   (( c <= 1 )); then echo 1
    elif (( c <= 3 )); then echo $(( c - 1 ))
    else                    echo $(( c - 2 ))
    fi
}

mac_available_bytes() {
    local page_size
    page_size=$(sysctl -n hw.pagesize 2>/dev/null) || return 1
    [[ "$page_size" =~ ^[0-9]+$ ]] && (( page_size > 0 )) || return 1
    vm_stat 2>/dev/null | awk -v ps="$page_size" '
        /Pages free/        { gsub(/\./, "", $3); free = $3; found=1; if ($3 !~ /^[0-9]+$/) invalid=1 }
        /Pages speculative/ { gsub(/\./, "", $3); spec = $3; if ($3 !~ /^[0-9]+$/) invalid=1 }
        # Inactive pages may require eviction and swap I/O to reclaim.
        # Counting them as free overcommits a busy machine (#440).
        END { if (!found || invalid) exit 1; printf "%.0f\n", (free + spec) * ps }
    '
}

linux_available_bytes() {
    [[ -r /proc/meminfo ]] || return 1
    awk '
        /^MemAvailable:/ { if ($2 !~ /^[0-9]+$/) exit 1; printf "%.0f\n", $2 * 1024; found=1; exit }
        END              { if (!found) exit 1 }
    ' /proc/meminfo
}

available_bytes() {
    case "$OS" in
        macos) mac_available_bytes ;;
        linux) linux_available_bytes ;;
        *)     return 1 ;;
    esac
}

CPUS=$(cpu_count)
if [[ -z "$TEST_SH_CPU_RESERVE" && ( -n "${CI:-}" || -n "${GITHUB_ACTIONS:-}" ) ]]; then
    CPU_CAP=$CPUS
else
    CPU_CAP=$(cpu_cap "$CPUS")
fi

# Re-probed for each pass (not cached), since availability can shift
# meaningfully between the light pass finishing and the heavy one
# starting -- exactly the situation #483 was filed from.
worker_count() {
    local per_worker_gb="$1"
    local phase_max="${2:-$TEST_SH_MAX}"
    local avail mem_cap avail_gb workers probed=1
    if avail=$(available_bytes 2>/dev/null) && [[ "$avail" =~ ^[0-9]+$ ]]; then
        mem_cap=$(awk -v b="$avail" -v g="$per_worker_gb" 'BEGIN { print int(b / 1024^3 / g) }')
        avail_gb=$(awk -v b="$avail" 'BEGIN { printf "%.2f", b / 1024^3 }')
        mem_note="ram_free=${avail_gb}GB mem_cap=${mem_cap}"
    else
        if [[ "$TEST_SH_ALLOW_UNKNOWN_MEMORY" != "1" ]]; then
            echo "probe_failed 0 memory probe unavailable or invalid; cannot establish worker capacity -- restore the probe, or explicitly set TEST_SH_ALLOW_UNKNOWN_MEMORY=1 to accept unknown capacity"
            return
        fi
        probed=0
        mem_cap=1
        mem_note="ram_free=? (probe unavailable) mem_cap=1"
    fi
    if (( CPU_CAP < mem_cap )); then workers=$CPU_CAP; else workers=$mem_cap; fi
    if (( workers < TEST_SH_MIN )); then workers=$TEST_SH_MIN; fi
    if (( phase_max > 0 && workers > phase_max )); then workers=$phase_max; fi
    # Serial fallback still consumes one worker's budget (#526).
    if (( ! use_xdist )); then workers=1; fi
    # -n 0 still executes serial pytest and consumes one process's budget (#635).
    if (( workers < 1 )); then workers=1; fi
    if (( ! probed )); then
        workers=1
        mem_note="${mem_note} (explicit opt-in; capacity unknown)"
    fi
    # TEST_SH_MIN (and, on a low-CPU box, TEST_SH_MAX) can each force workers
    # above what mem_cap actually supports. Check the worker count that
    # would really run, after every floor/ceiling has applied, not just the
    # raw memory division -- otherwise a TEST_SH_MAX clamp that brings it
    # back into a safe range would abort anyway on the pre-clamp value.
    if (( probed )) && (( workers > mem_cap )); then
        local need_gb
        need_gb=$(awk -v g="$per_worker_gb" -v w="$workers" 'BEGIN { printf "%.1f", g * w }')
        echo "abort 0 only ${avail_gb}GB available, need ~${need_gb}GB for ${workers} worker(s) at ${per_worker_gb}GB each -- free memory and retry (or lower TEST_SH_MIN if it forces extra workers)"
        return
    fi
    echo "ok ${workers} ${mem_note}"
}

# Argument parsing: --all expands to include integration tests;
# --integration-only runs only the integration phase (keeping its full memory
# preflight guard, -vv progress, and worker cap intact for checkpointed CI #1643).
# Caller -m expressions are composed with each phase's marker so a trailing -m
# cannot overwrite phase separation or bypass the integration memory guard (#929).
run_all=0
integration_only=0
retry_memory=0
has_user_selection=0
user_markers=()
extra=()
expect_marker_arg=0
past_double_dash=0
for arg in "$@"; do
    if (( expect_marker_arg )); then
        if [[ -z "$arg" ]]; then
            log "-m requires a non-empty marker expression"
            exit 2
        fi
        user_markers+=("($arg)")
        has_user_selection=1
        expect_marker_arg=0
    elif (( past_double_dash )); then
        extra+=("$arg")
        has_user_selection=1
    elif [[ "$arg" == "--" ]]; then
        past_double_dash=1
        extra+=("$arg")
    elif [[ "$arg" == "--all" ]]; then
        run_all=1
    elif [[ "$arg" == "--integration-only" ]]; then
        integration_only=1
    elif [[ "$arg" == "--retry-memory" ]]; then
        retry_memory=1
    elif [[ "$arg" == "-m" ]]; then
        expect_marker_arg=1
    elif [[ "$arg" == -m=* ]]; then
        marker_val="${arg#-m=}"
        if [[ -z "$marker_val" ]]; then
            log "-m= requires a non-empty marker expression"
            exit 2
        fi
        user_markers+=("($marker_val)")
        has_user_selection=1
    else
        extra+=("$arg")
        has_user_selection=1
    fi
done
if (( expect_marker_arg )); then
    log "-m requires a marker expression"
    exit 2
fi
if (( run_all && integration_only )); then
    log "--all and --integration-only are mutually exclusive"
    exit 2
fi

use_xdist=0
if python -c "import xdist" 2>/dev/null; then
    use_xdist=1
else
    log "platform=${OS} cpus=${CPUS} (pytest-xdist not installed; running serial)"
fi

run_pytest() {
    # $1 = per-worker GB, $2 = -m marker expression (empty = no filter),
    # remaining args = extra pytest cov/report flags for this invocation.
    # Plain positional args rather than an array-by-reference: this
    # machine's /bin/bash is 3.2, which predates nameref support (4.3+).
    local per_worker_gb=$1
    local marker=$2
    shift 2
    local effective_marker="$marker"
    if (( ${#user_markers[@]} > 0 )); then
        local joined_user_marker="${user_markers[0]}"
        local idx
        for (( idx = 1; idx < ${#user_markers[@]}; idx++ )); do
            joined_user_marker="${joined_user_marker} and ${user_markers[idx]}"
        done
        if [[ -n "$effective_marker" ]]; then
            effective_marker="(${effective_marker}) and ${joined_user_marker}"
        else
            effective_marker="${joined_user_marker}"
        fi
    fi
    local filter_args=()
    if [[ -n "$effective_marker" ]]; then
        filter_args=(-m "$effective_marker")
    fi
    local progress_args=()
    if [[ "$marker" == "integration" ]]; then
        # If the runner terminates mid-corpus, retain the last completed test
        # name rather than only a count of pytest dots (#754).
        progress_args=(-vv)
    fi
    local phase_max="$TEST_SH_UNIT_MAX"
    if [[ "$marker" == "integration" ]]; then
        phase_max="$TEST_SH_INTEGRATION_MAX"
    fi
    local xdist_flags=()
    local status workers mem_note attempted_retry=0
    while true; do
        read -r status workers mem_note < <(worker_count "$per_worker_gb" "$phase_max")
        if [[ "$status" == "probe_failed" ]]; then
            log "$mem_note (#634)"
            return 2
        elif [[ "$status" == "ok" ]]; then
            break
        elif [[ "$status" != "abort" ]]; then
            log "Memory preflight returned an invalid result (#634)"
            return 2
        fi
        log "${mem_note} (#483)"
        if (( ! retry_memory || attempted_retry )); then
            return 1
        fi
        log "Memory preflight for '${marker}' refused; waiting ${TEST_SH_MEMORY_RETRY_DELAY_SECONDS}s and retrying once (#526)"
        sleep "$TEST_SH_MEMORY_RETRY_DELAY_SECONDS" || return $?
        attempted_retry=1
    done
    log "cpus=${CPUS} cpu_cap=${CPU_CAP} ${mem_note} per_worker=${per_worker_gb}GB workers=${workers}"
    if (( use_xdist )); then
        xdist_flags=(-n "$workers")
    fi
    # Delegate default testpaths=["tests"] to pyproject.toml so explicit file
    # and node selectors do not also collect the entire tests/ tree (#929).
    log "→ exec python -m pytest ${xdist_flags[*]:-} ${filter_args[*]:-} ${progress_args[*]:-} $* ${extra[*]:-}"
    local pytest_command=(
        python -m pytest
        ${xdist_flags[@]+"${xdist_flags[@]}"}
        ${filter_args[@]+"${filter_args[@]}"}
        ${progress_args[@]+"${progress_args[@]}"}
        "$@"
        ${extra[@]+"${extra[@]}"}
    )
    if [[ "$TEST_SH_PROFILE" == "1" && -x /usr/bin/time ]]; then
        log "Resource profile for '${marker}' (peak RSS is a process peak, not summed worker RAM)"
        case "$OS" in
            linux) /usr/bin/time -v "${pytest_command[@]}" ;;
            macos) /usr/bin/time -l "${pytest_command[@]}" ;;
            *) "${pytest_command[@]}" ;;
        esac
    else
        "${pytest_command[@]}"
    fi
}

light_cov_args=(--cov=hitlist/)
integration_cov_args=(--cov=hitlist/ --cov-append --cov-report=term-missing)
default_cov_args=(--cov=hitlist/ --cov-report=term-missing)
if [[ "$TEST_SH_NO_COV" == "1" ]]; then
    light_cov_args=()
    integration_cov_args=()
    default_cov_args=()
fi

if (( integration_only )); then
    run_pytest "$INTEGRATION_PER_WORKER_GB" "integration" ${default_cov_args[@]+"${default_cov_args[@]}"}
elif (( run_all )); then
    # Two processes, not one (#483): the integration pass starts with a
    # clean interpreter instead of inheriting whatever ~1500 preceding
    # non-integration tests left allocated, and gets its own (higher)
    # per-worker memory budget rather than the light pass's.
    if (( has_user_selection )); then
        # Explicit selectors may match only non-integration or only integration
        # tests (pytest exit 5 = no tests collected). Allow exit 5 in one phase
        # when the other phase exits 0; propagate 5 if neither collects tests.
        light_rc=0
        run_pytest "$PER_WORKER_GB" "not integration" ${light_cov_args[@]+"${light_cov_args[@]}"} || light_rc=$?
        if (( light_rc != 0 && light_rc != 5 )); then
            exit "$light_rc"
        fi
        integration_rc=0
        run_pytest "$INTEGRATION_PER_WORKER_GB" "integration" ${integration_cov_args[@]+"${integration_cov_args[@]}"} || integration_rc=$?
        if (( integration_rc != 0 && integration_rc != 5 )); then
            exit "$integration_rc"
        fi
        if (( light_rc == 5 && integration_rc == 5 )); then
            exit 5
        fi
    else
        run_pytest "$PER_WORKER_GB" "not integration" ${light_cov_args[@]+"${light_cov_args[@]}"}
        run_pytest "$INTEGRATION_PER_WORKER_GB" "integration" ${integration_cov_args[@]+"${integration_cov_args[@]}"}
    fi
else
    run_pytest "$PER_WORKER_GB" "not integration" ${default_cov_args[@]+"${default_cov_args[@]}"}
fi
