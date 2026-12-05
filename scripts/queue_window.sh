#!/usr/bin/env bash
# One GPU window (planned Thu 3 Dec 2026): the Piper queue first, then E3, all before one absolute deadline by which the
# GPU is idle again for the arm. Takes the exclusive GPU lock for the whole window (its child queues inherit it); writes
# results/gpu_window/ACTIVE (deadline, flags, relaunch count) for scripts/queue_relaunch.sh and removes it at the end,
# after checking that no compute process is left on the GPU.
#
#   shared checks: the lock, clean tree, idle GPU, CUDA kernels run (tests/test_environment.py -m gpu), disk
#   1  bash scripts/queue_piper_<NAME>.sh --deadline T     (--piper-queue NAME, default sausage; independent of E3: an
#      E3 problem cannot cost the arm session)
#   2  bash scripts/queue_e3.sh --deadline T --seeds "0 1 2" (unless --no-e3)
#
# Usage:   bash scripts/queue_window.sh --deadline 2026-12-07T13:00:00+01:00 [--no-e3] [--piper-queue NAME] [--relaunch N]
# Launch:  DBUS_SESSION_BUS_ADDRESS=unix:path=/nonexistent/bus tmux new-session -d -s gpu_window_$(date +%m%d_%H%M) \
#            "bash scripts/queue_window.sh --deadline 2026-12-07T13:00:00+01:00; exec bash"
# Status:  the last line of results/gpu_window/logs/window_<time>/window.log: "WINDOW DONE piper=<rc> e3=<rc> gpu_idle=<yes|no>".
set -u
USAGE="usage: queue_window.sh --deadline ISO [--no-e3] [--piper-queue NAME] [--relaunch N]"
DEADLINE=""; NO_E3=0; RELAUNCH=0; PIPER=sausage
while [ $# -gt 0 ]; do
    case "$1" in
        --deadline) DEADLINE="${2:-}"; shift 2 || { echo "$USAGE" >&2; exit 2; } ;;
        --no-e3) NO_E3=1; shift ;;
        --piper-queue) PIPER="${2:-}"; shift 2 || { echo "$USAGE" >&2; exit 2; } ;;
        --relaunch) RELAUNCH="${2:-}"; shift 2 || { echo "$USAGE" >&2; exit 2; } ;;
        *) echo "unknown argument '$1'; $USAGE" >&2; exit 2 ;;
    esac
done
[ -n "$DEADLINE" ] || { echo "$USAGE" >&2; exit 2; }
case "$PIPER" in ""|*[!a-z0-9_]*) echo "bad --piper-queue '$PIPER'; $USAGE" >&2; exit 2 ;; esac
cd "$(dirname "$0")/.." || exit 1
[ -f "scripts/queue_piper_$PIPER.sh" ] || { echo "no scripts/queue_piper_$PIPER.sh" >&2; exit 2; }
# shellcheck source=scripts/lib_window.sh
. scripts/lib_window.sh
deadline_init "$DEADLINE" || exit 2
WIN=${QUEUE_WIN_DIR:-results/gpu_window}
LOGDIR="${QUEUE_LOG_ROOT:-$WIN/logs}/window_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOGDIR" "$WIN"
QUEUE_LOG="$LOGDIR/window.log"
FAILED=""

note "WINDOW START deadline $DEADLINE no_e3=$NO_E3 piper=$PIPER relaunch=$RELAUNCH git $(git rev-parse --short HEAD)"
gpu_lock || { note "WINDOW REFUSED: the GPU lock is held"; exit 1; }
ok=1
if [ "${QUEUE_DRY_RUN:-0}" != "1" ]; then
    [ -z "$(git status --porcelain)" ] || { note "refused: dirty tree"; ok=0; }
    gpu_idle || { note "refused: a compute process is on the GPU"; ok=0; }
    .venv/bin/python -m pytest -q -m gpu tests/test_environment.py -o tmp_path_retention_policy=failed \
        > "$LOGDIR/cuda_check.log" 2>&1 || { note "refused: CUDA kernels do not run (see cuda_check.log)"; ok=0; }
    [ "$(free_gb "$(pwd)/results")" -ge 20 ] || { note "refused: less than 20 GB free"; ok=0; }
fi
[ $ok = 1 ] || { note "WINDOW DONE piper=- e3=- gpu_idle=-"; exit 1; }
printf 'deadline=%s\nno_e3=%s\npiper=%s\nrelaunch=%s\nstarted=%s\n' "$DEADLINE" "$NO_E3" "$PIPER" "$RELAUNCH" "$(date -Is)" \
    > "$WIN/ACTIVE"

QUEUE_LOG_ROOT="${QUEUE_LOG_ROOT:+$LOGDIR}" bash "scripts/queue_piper_$PIPER.sh" --deadline "$DEADLINE"
PIPER_RC=$?
note "piper queue rc=$PIPER_RC"
E3_RC=-
if [ $NO_E3 = 0 ]; then
    if fits 0; then
        QUEUE_LOG_ROOT="${QUEUE_LOG_ROOT:+$LOGDIR}" bash scripts/queue_e3.sh --deadline "$DEADLINE" --seeds "0 1 2"
        E3_RC=$?
    else
        note "E3 not started: the deadline is near"
    fi
    note "e3 queue rc=$E3_RC"
fi
idle=no
for _ in 1 2 3 4 5 6; do gpu_idle && { idle=yes; break; }; sleep 10; done
rm -f "$WIN/ACTIVE"
note "WINDOW DONE piper=$PIPER_RC e3=$E3_RC gpu_idle=$idle"
