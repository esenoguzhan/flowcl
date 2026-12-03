#!/usr/bin/env bash
# E3's path on env B before any E3 run (Thu 3 Dec 2026): 4-task smoke runs, their resume at stage 4 into
# seq_hetero_t8 (E3's path), and an uninterrupted control resumed at stage 3 that crosses T4->T5 inside one process
# in the same seed namespace. Seed 0, 200 steps per stage, 1 episode per cell, into DIR (outside results/), on an
# uncommitted tree if need be. Checks: scripts/check_e3_smoke.py. Holds the GPU lock (results/gpu_window/gpu.lock)
# for its whole run.
#
# Usage:    bash scripts/queue_e3_smoke.sh DIR
#   S_seq_ft, S_gpm, S_replay     4-task runs (gpm and replay: T1 pairing against S_seq_ft; replay: identity at 0)
#   A_seq_ft, A_gpm, A_replay     each resumed at stage 4 into seq_hetero_t8 (each after its --check-resume-only)
#   C_gpm, C_replay               gpm and replay resumed at stage 3 into seq_hetero_t8
#   check                         scripts/check_e3_smoke.py --root DIR
# Status: the last line is "QUEUE DONE ok" (exit 0) or "QUEUE DONE FAILED: <steps>" (exit 1).
set -u
ROOT="${1:-}"
case "$ROOT" in /*) ;; *) echo "usage: queue_e3_smoke.sh DIR (absolute, outside results/)" >&2; exit 2 ;; esac
cd "$(dirname "$0")/.." || exit 1
case "$ROOT/" in "$(pwd)/results/"*) echo "DIR must be outside results/" >&2; exit 2 ;; esac
export MUJOCO_GL=egl
mkdir -p "$ROOT" results/gpu_window
exec 9>results/gpu_window/gpu.lock
flock -n 9 || { echo "the GPU lock is held (results/gpu_window/gpu.lock)" >&2; exit 1; }
LOG="$ROOT/queue.log"
FAILED=""
PY=.venv/bin/python
COMMON=(--seed 0 --amp --steps-per-task 200 --n-episodes 1 --allow-dirty)

note() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
step() {
    local name=$1; shift
    note "START $name: $*"
    "$@" > "$ROOT/$name.log" 2>&1
    local rc=$?
    note "END $name rc=$rc"
    [ $rc -eq 0 ] || FAILED="$FAILED $name"
    return $rc
}
run_dir() { echo "$ROOT/$1/$2__$3__seed0"; }
# resume SUB METHOD LABEL START
resume() {
    local sub=$1 method=$2 label=$3 start=$4
    local src
    src=$(run_dir S seq_hetero "$label")
    local sha
    sha=$(sha256sum "$src/checkpoints/stage$((start - 1)).pt" | cut -d' ' -f1)
    local args=(--curriculum seq_hetero_t8 "${COMMON[@]}" --method "$method" --resume-run "$src"
                --start-stage "$start" --resume-sha256 "$sha" --no-eval-unseen --probe-every 50
                --results-root "$ROOT/$sub")
    step "${sub}_check_$method" $PY scripts/run_continual.py "${args[@]}" --check-resume-only || return 1
    step "${sub}_$method" $PY scripts/run_continual.py "${args[@]}"
}

note "QUEUE START e3_smoke root=$ROOT git $(git rev-parse HEAD) status '$(git status --porcelain | wc -l) changes'"
REF=$(run_dir S seq_hetero seq_ft)
step S_seq_ft $PY scripts/run_continual.py --curriculum seq_hetero "${COMMON[@]}" --method seq_ft \
    --results-root "$ROOT/S" || { note "QUEUE DONE FAILED:$FAILED"; exit 1; }
step S_gpm $PY scripts/run_continual.py --curriculum seq_hetero "${COMMON[@]}" --method gpm \
    --t1-reference-run "$REF" --results-root "$ROOT/S"
step S_replay $PY scripts/run_continual.py --curriculum seq_hetero "${COMMON[@]}" --method replay \
    --t1-reference-run "$REF" --identity-reference-run "$REF" --identity-stages 0 --results-root "$ROOT/S"
resume A seq_ft seq_ft 4
resume A gpm gpm_projected_adam 4
resume A replay replay 4
resume C gpm gpm_projected_adam 3
resume C replay replay 3
step check $PY scripts/check_e3_smoke.py --root "$ROOT"
if [ -z "$FAILED" ]; then note "QUEUE DONE ok"; exit 0; fi
note "QUEUE DONE FAILED:$FAILED"
exit 1
