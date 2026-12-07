#!/usr/bin/env bash
# Piper, the fourth task (Mon 7 Dec 2026): push_pot (registry push_pot_trim2_ho10_336: 109 trained, 10 held out), trained
# two ways with the shift8 recipe (daylight 0.3, shadows 0.5 with the table2 maps at share 0.5, 8 px shift, AMP), both at
# STEPS = 36,200 x 1 (shift8's ~100 passes over push's 17,037 frames is 26,700, rounded to a whole stage):
#   1. push alone (gate0);
#   2. the GPM e999 run (grape -> carrot -> sausage, carrot's memory rebuilt at 0.999) continued on push: run_continual
#      resumed at stage 3 from piper_grape_carrot_sausage__gpm_projected_adam_e999__seed0 (its stage2.pt pinned by
#      SHA-256) into piper_grape_carrot_sausage_push, the three memories restored, the earlier tasks' probe loss every
#      1000 steps.
# Both trainings run first, then the checks: push alone's offline and relight checks; on the GPM stage3.pt the offline and
# relight checks of push, sausage, grape and carrot and grape's start check; then the release pair check, e999's stage2.pt
# against stage3.pt on grape's logged arm observations and grape's and carrot's held-out demos ("after push").
# No start check for push or sausage: piper_start_check.py replays the 24 Nov grape rollouts and --task only swaps the
# instruction, so it would measure departure on another task's scenes; that is left to the arm. The pair check covers
# grape and carrot only; sausage's two releases are also left to the arm.
# A step whose output exists is skipped, so a relaunch resumes; a partial run directory is moved aside first (kept as
# *.partial-<time>). A failed training is retried once at the end if it still fits before the deadline. Each training needs
# MIN_FREE_GB on /home. The deadline and the GPU lock are scripts/lib_window.sh's. Do not serve a policy on this GPU while
# it trains (Xid 8 risk): serve_piper.py takes the same lock.
#
# Usage:   bash scripts/queue_piper_push.sh --deadline 2026-12-08T13:00:00+01:00 [--est-train 6.5] [--preflight-only]
# Status:  the last line of results/piper_queue/push/<launch>/queue.log is "QUEUE DONE ok", "QUEUE STOPPED (deadline)"
#          or "QUEUE DONE FAILED: <steps>" (exit 0, 0, 1). "QUEUE DONE ok" means the diagnostics ran, not that they read
#          well: the pair check exits 0 when it reads "deferral worse".
set -u
USAGE="usage: queue_piper_push.sh --deadline ISO [--est-train H] [--preflight-only]"
DEADLINE=""; EST_TRAIN=6.5; PREFLIGHT_ONLY=0
while [ $# -gt 0 ]; do
    case "$1" in
        --deadline) DEADLINE="${2:-}"; shift 2 || { echo "$USAGE" >&2; exit 2; } ;;
        --est-train) EST_TRAIN="${2:-}"; shift 2 || { echo "$USAGE" >&2; exit 2; } ;;
        --preflight-only) PREFLIGHT_ONLY=1; shift ;;
        *) echo "unknown argument '$1'; $USAGE" >&2; exit 2 ;;
    esac
done
[ -n "$DEADLINE" ] || { echo "$USAGE" >&2; exit 2; }
cd "$(dirname "$0")/.." || exit 1
# shellcheck source=scripts/lib_window.sh
. scripts/lib_window.sh
deadline_init "$DEADLINE" || exit 2

RES=${QUEUE_RESULTS_ROOT:-results}
LOGDIR="${QUEUE_LOG_ROOT:-$RES/piper_queue/push}/queue_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOGDIR"
QUEUE_LOG="$LOGDIR/queue.log"
FAILED=""; STOPPED=0
PY="$(pwd)/.venv/bin/python"
STAGE=36200
FACTOR=1
STEPS=$((STAGE * FACTOR))
MIN_FREE_GB=20
GRAPE=new_grape_plus_trim2_ho10_336
CARROT=carrot_pot_trim2_ho10_336
SAUSAGE=sausage_pan_lid_trim2_ho10_336
PUSH=push_pot_trim2_ho10_336
N_TRAIN=109
SRC=$RES/piper_cl/piper_grape_carrot_sausage__gpm_projected_adam_e999__seed0
SRC_SHA=3da1c3e86bf97c31bb03687552bb515b3dc33b04a40dc1935051f00556c076ca
GPM=$RES/piper_cl/piper_grape_carrot_sausage_push__gpm_projected_adam_e999__seed0
ALONE=$RES/piper_push/shift8/single__piper__${PUSH}__seed0
FLAGS=(--augment-daylight 0.3 --augment-shadow 0.5 --augment-shadow-maps datasets/piper/shadow_maps/table2_train.npz
       --augment-shadow-map-share 0.5 --augment-shift-px 8)
GPM_ARGS=(--curriculum piper_grape_carrot_sausage_push --method gpm_e999 --embodiment agilex_piper_table2_336
          --policy flowpolicy_base_t1300 --seed 0 --amp --steps-per-task "$STAGE" --no-eval --no-t1-check
          --probe-every 1000 --resume-run "$SRC" --start-stage 3 --resume-sha256 "$SRC_SHA" "${FLAGS[@]}"
          --results-root "$RES/piper_cl")

preflight() {
    local ok=1
    if [ "${QUEUE_DRY_RUN:-0}" != "1" ]; then
        [ -z "$(git status --porcelain)" ] || { echo "dirty tree"; git status --porcelain; ok=0; }
        [ -f "datasets/piper/cache/$PUSH.h5" ] || { echo "no cache for $PUSH"; ok=0; }
        local sha
        sha=$(sha256sum "$SRC/checkpoints/stage2.pt" | cut -d' ' -f1)
        [ "$sha" = "$SRC_SHA" ] || { echo "stage2.pt is $sha, pinned $SRC_SHA"; ok=0; }
        [ "$(free_gb /home/oguzhan)" -ge "$MIN_FREE_GB" ] || { echo "less than $MIN_FREE_GB GB free"; ok=0; }
        if [ ! -e "$GPM/checkpoints/stage3.pt" ]; then
            "$PY" scripts/run_continual.py "${GPM_ARGS[@]}" --check-resume-only > "$LOGDIR/check_resume.log" 2>&1 \
                || { echo "the GPM resume would be refused (see $LOGDIR/check_resume.log)"; ok=0; }
        fi
    fi
    [ $ok = 1 ]
}

disk_ok() {
    [ "${QUEUE_DRY_RUN:-0}" = "1" ] && return 0
    local free
    free=$(free_gb /home/oguzhan)
    if [ "$free" -lt "$MIN_FREE_GB" ]; then note "refuse $1: ${free} GB free < ${MIN_FREE_GB}"; FAILED="$FAILED $1"; return 1; fi
}

# a run directory without its final checkpoint is partial: keep it, out of the way
clear_partial() {
    local dir=$1 final=$2
    if [ -e "$dir" ] && [ ! -e "$final" ]; then move_aside "$dir" "$(dirname "$dir")/interrupted"; fi
}

train_alone() {
    [ $STOPPED = 1 ] && return 3
    disk_ok train_alone || return 1
    clear_partial "$ALONE" "$ALONE/checkpoints/final.pt"
    bounded train_alone "$ALONE/checkpoints/final.pt" "$EST_TRAIN" 36000 "$PY" scripts/gate0.py --tasks "piper/$PUSH" \
        --embodiment agilex_piper_table2_336 --policy flowpolicy_base_t1300 --n-demos "$N_TRAIN" --no-eval \
        --train-steps "$STEPS" --amp --seed 0 --checkpoint-every 15000 --results-root "$RES/piper_push/shift8" "${FLAGS[@]}"
}

checks_alone() {
    local ck=$ALONE/checkpoints/final.pt
    [ -e "$ck" ] || [ "${QUEUE_DRY_RUN:-0}" = "1" ] || return 0
    [ $STOPPED = 1 ] && return 3
    bounded offline_alone "$ALONE/offline_check.json" 0.5 2700 "$PY" scripts/hw/piper_offline_check.py \
        --task "$PUSH" --checkpoint "$ck" --out "$ALONE/offline_check.json" || [ $STOPPED = 0 ] || return 3
    bounded relight_alone "$ALONE/relight_check.json" 0.5 2700 "$PY" scripts/hw/piper_relight_check.py \
        --checkpoint "$ck" --eval-task "$PUSH" --out "$ALONE/relight_check.json"
}

train_gpm() {
    [ $STOPPED = 1 ] && return 3
    disk_ok train_gpm || return 1
    clear_partial "$GPM" "$GPM/checkpoints/stage3.pt"
    bounded train_gpm "$GPM/checkpoints/stage3.pt" "$EST_TRAIN" 36000 "$PY" scripts/run_continual.py "${GPM_ARGS[@]}"
}

checks_gpm() {
    local ck=$GPM/checkpoints/stage3.pt
    [ -e "$ck" ] || [ "${QUEUE_DRY_RUN:-0}" = "1" ] || return 0
    local name task kind
    for name in push:$PUSH sausage:$SAUSAGE grape:$GRAPE carrot:$CARROT; do
        task=${name#*:}; name=${name%%:*}
        for kind in offline relight start; do
            [ "$kind" = start ] && [ "$name" != grape ] && continue
            [ $STOPPED = 1 ] && return 3
            local out=$GPM/${kind}_check_${name}.json
            case $kind in
                offline) bounded "offline_gpm_$name" "$out" 0.5 2700 "$PY" scripts/hw/piper_offline_check.py \
                             --task "$task" --checkpoint "$ck" --out "$out" ;;
                relight) bounded "relight_gpm_$name" "$out" 0.5 2700 "$PY" scripts/hw/piper_relight_check.py \
                             --checkpoint "$ck" --eval-task "$task" --out "$out" ;;
                start) bounded "start_gpm_$name" "$out" 0.5 2700 "$PY" scripts/hw/piper_start_check.py \
                           --checkpoint "$ck" --task "$task" --out "$out" ;;
            esac
        done
    done
}

pair_check() {
    [ -e "$GPM/checkpoints/stage3.pt" ] || [ "${QUEUE_DRY_RUN:-0}" = "1" ] || return 0
    [ $STOPPED = 1 ] && return 3
    bounded release_pair "$GPM/release_check/pair.json" 1.5 7200 "$PY" scripts/hw/piper_release_check.py pair \
        --stage1 "$SRC/checkpoints/stage2.pt" --stage2 "$GPM/checkpoints/stage3.pt" --comparison "after push" \
        --out "$GPM/release_check/pair.json"
}

note "QUEUE START piper_push deadline $DEADLINE at $(git rev-parse --short HEAD)$(git diff --quiet HEAD && echo '' || echo ' (DIRTY)') free $(free_gb /home/oguzhan) GB"
if ! preflight > "$LOGDIR/preflight.log" 2>&1; then
    note "STOP: the preflight refused the launch (see $LOGDIR/preflight.log)"
    note "QUEUE DONE FAILED: preflight"
    exit 1
fi
note "preflight ok"
[ $PREFLIGHT_ONLY = 1 ] && { note "QUEUE DONE ok (preflight only)"; exit 0; }
gpu_lock || { note "QUEUE DONE FAILED: gpu_lock"; exit 1; }
if [ "${QUEUE_DRY_RUN:-0}" != "1" ]; then
    nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,clocks.sm,utilization.gpu,memory.used,pstate \
        --format=csv -l 60 >> "$LOGDIR/gpu.csv" 2>&1 &
    GPU_LOG_PID=$!
    trap 'kill "$GPU_LOG_PID" 2>/dev/null' EXIT
fi

train_alone
train_gpm
checks_alone
checks_gpm
pair_check

# One retry per failed training (its checks follow), if it fits; a failed check alone is rerun once too.
if [ $STOPPED = 0 ] && [ -n "$FAILED" ]; then
    first_pass="$FAILED"; FAILED=""
    case " $first_pass " in *" train_alone "*) note "retry train_alone"; train_alone; checks_alone ;; esac
    case " $first_pass " in *" train_gpm "*) note "retry train_gpm"; train_gpm; checks_gpm; pair_check ;; esac
    case " $first_pass " in *" offline_alone "*|*" relight_alone "*) checks_alone ;; esac
    case " $first_pass " in *_gpm_*) checks_gpm ;; esac
    case " $first_pass " in *" release_pair "*) pair_check ;; esac
fi
if [ $STOPPED = 1 ]; then note "QUEUE STOPPED (deadline)${FAILED:+ with failures:$FAILED}"; [ -z "$FAILED" ]; exit $?; fi
if [ -n "$FAILED" ]; then note "QUEUE DONE FAILED:$FAILED"; exit 1; fi
note "QUEUE DONE ok"
