#!/usr/bin/env bash
# Piper, the third task (Thu 3 Dec 2026): sausage_pan_lid (registry sausage_pan_lid_trim2_ho10_336: 109 trained, 10 held
# out), trained two ways with the shift8 recipe (daylight 0.3, shadows 0.5 with the table2 maps at share 0.5, 8 px shift,
# AMP), both at STEPS = 36,200 x FACTOR (shift8's ~100 passes as a whole multiple of carrot's stage):
#   1. sausage alone (gate0), with its offline, relight and start checks;
#   2. the grape -> carrot GPM e99 run continued on sausage: run_continual resumed at stage 2 from
#      piper_grape_carrot__gpm_projected_adam_e99__seed0 (its stage1.pt pinned by SHA-256) into
#      piper_grape_carrot_sausage, carrot's memory restored, the grape and carrot probe loss every 1000 steps; then the
#      sausage, grape and carrot checks on stage2.pt;
#   3. the release pair check: GPM stage1.pt against stage2.pt on grape's logged arm observations and on grape's and
#      carrot's held-out demos (scripts/hw/piper_release_check.py pair).
# A step whose output exists is skipped, so a relaunch resumes; a partial run directory is moved aside first (kept as
# *.partial-<time>). A failed training is retried once at the end if it still fits before the deadline. Each training needs
# MIN_FREE_GB on /home. The deadline and the GPU lock are scripts/lib_window.sh's. Do not serve a policy on this GPU while
# it trains (Xid 8 risk): serve_piper.py takes the same lock.
#
# Usage:   bash scripts/queue_piper_sausage.sh --deadline 2026-12-07T13:00:00+01:00 [--est-train 12.5] [--preflight-only]
# Status:  the last line of results/piper_queue/sausage/<launch>/queue.log is "QUEUE DONE ok", "QUEUE STOPPED (deadline)"
#          or "QUEUE DONE FAILED: <steps>" (exit 0, 0, 1).
set -u
USAGE="usage: queue_piper_sausage.sh --deadline ISO [--est-train H] [--preflight-only]"
DEADLINE=""; EST_TRAIN=12.5; PREFLIGHT_ONLY=0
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
LOGDIR="${QUEUE_LOG_ROOT:-$RES/piper_queue/sausage}/queue_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOGDIR"
QUEUE_LOG="$LOGDIR/queue.log"
FAILED=""; STOPPED=0
PY="$(pwd)/.venv/bin/python"
STAGE=36200
FACTOR=2
STEPS=$((STAGE * FACTOR))
MIN_FREE_GB=20
GRAPE=new_grape_plus_trim2_ho10_336
CARROT=carrot_pot_trim2_ho10_336
SAUSAGE=sausage_pan_lid_trim2_ho10_336
N_TRAIN=109
SRC=$RES/piper_cl/piper_grape_carrot__gpm_projected_adam_e99__seed0
SRC_SHA=61737b22e00b586ee1bdde52c4eb8ce500de13ce55e17000b9cef4760a70ab6a
GPM=$RES/piper_cl/piper_grape_carrot_sausage__gpm_projected_adam_e99__seed0
ALONE=$RES/piper_sausage/shift8/single__piper__${SAUSAGE}__seed0
FLAGS=(--augment-daylight 0.3 --augment-shadow 0.5 --augment-shadow-maps datasets/piper/shadow_maps/table2_train.npz
       --augment-shadow-map-share 0.5 --augment-shift-px 8)
GPM_ARGS=(--curriculum piper_grape_carrot_sausage --method gpm_e99 --embodiment agilex_piper_table2_336
          --policy flowpolicy_base_t1300 --seed 0 --amp --steps-per-task "$STAGE" --no-eval --no-t1-check
          --probe-every 1000 --resume-run "$SRC" --start-stage 2 --resume-sha256 "$SRC_SHA" "${FLAGS[@]}"
          --results-root "$RES/piper_cl")

preflight() {
    local ok=1
    if [ "${QUEUE_DRY_RUN:-0}" != "1" ]; then
        [ -z "$(git status --porcelain)" ] || { echo "dirty tree"; git status --porcelain; ok=0; }
        [ -f "datasets/piper/cache/$SAUSAGE.h5" ] || { echo "no cache for $SAUSAGE"; ok=0; }
        local sha
        sha=$(sha256sum "$SRC/checkpoints/stage1.pt" | cut -d' ' -f1)
        [ "$sha" = "$SRC_SHA" ] || { echo "stage1.pt is $sha, pinned $SRC_SHA"; ok=0; }
        [ "$(free_gb /home/oguzhan)" -ge "$MIN_FREE_GB" ] || { echo "less than $MIN_FREE_GB GB free"; ok=0; }
        if [ ! -e "$GPM/checkpoints/stage2.pt" ]; then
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
    bounded train_alone "$ALONE/checkpoints/final.pt" "$EST_TRAIN" 72000 "$PY" scripts/gate0.py --tasks "piper/$SAUSAGE" \
        --embodiment agilex_piper_table2_336 --policy flowpolicy_base_t1300 --n-demos "$N_TRAIN" --no-eval \
        --train-steps "$STEPS" --amp --seed 0 --checkpoint-every 15000 --results-root "$RES/piper_sausage/shift8" "${FLAGS[@]}"
}

checks_alone() {
    local ck=$ALONE/checkpoints/final.pt
    [ -e "$ck" ] || [ "${QUEUE_DRY_RUN:-0}" = "1" ] || return 0
    [ $STOPPED = 1 ] && return 3
    bounded offline_alone "$ALONE/offline_check.json" 0.5 2700 "$PY" scripts/hw/piper_offline_check.py \
        --task "$SAUSAGE" --checkpoint "$ck" --out "$ALONE/offline_check.json" || [ $STOPPED = 0 ] || return 3
    bounded relight_alone "$ALONE/relight_check.json" 0.5 2700 "$PY" scripts/hw/piper_relight_check.py \
        --checkpoint "$ck" --eval-task "$SAUSAGE" --out "$ALONE/relight_check.json" || [ $STOPPED = 0 ] || return 3
    bounded start_alone "$ALONE/start_check.json" 0.5 2700 "$PY" scripts/hw/piper_start_check.py \
        --checkpoint "$ck" --task "$SAUSAGE" --out "$ALONE/start_check.json"
}

train_gpm() {
    [ $STOPPED = 1 ] && return 3
    disk_ok train_gpm || return 1
    clear_partial "$GPM" "$GPM/checkpoints/stage2.pt"
    bounded train_gpm "$GPM/checkpoints/stage2.pt" "$EST_TRAIN" 72000 "$PY" scripts/run_continual.py "${GPM_ARGS[@]}"
}

checks_gpm() {
    local ck=$GPM/checkpoints/stage2.pt
    [ -e "$ck" ] || [ "${QUEUE_DRY_RUN:-0}" = "1" ] || return 0
    local name task kind
    for name in sausage:$SAUSAGE grape:$GRAPE carrot:$CARROT; do
        task=${name#*:}; name=${name%%:*}
        for kind in offline relight start; do
            [ "$kind" = start ] && [ "$name" = carrot ] && continue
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
    [ -e "$GPM/checkpoints/stage2.pt" ] || [ "${QUEUE_DRY_RUN:-0}" = "1" ] || return 0
    [ $STOPPED = 1 ] && return 3
    bounded release_pair "$GPM/release_check/pair.json" 1.5 7200 "$PY" scripts/hw/piper_release_check.py pair \
        --stage2 "$GPM/checkpoints/stage2.pt" --out "$GPM/release_check/pair.json"
}

note "QUEUE START piper_sausage deadline $DEADLINE at $(git rev-parse --short HEAD)$(git diff --quiet HEAD && echo '' || echo ' (DIRTY)') free $(free_gb /home/oguzhan) GB"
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

train_alone; checks_alone
train_gpm; checks_gpm
pair_check

# One retry per failed training (its checks follow), if it fits; a failed check alone is rerun once too.
if [ $STOPPED = 0 ] && [ -n "$FAILED" ]; then
    first_pass="$FAILED"; FAILED=""
    case " $first_pass " in *" train_alone "*) note "retry train_alone"; train_alone; checks_alone ;; esac
    case " $first_pass " in *" train_gpm "*) note "retry train_gpm"; train_gpm; checks_gpm; pair_check ;; esac
    case " $first_pass " in *" offline_alone "*|*" relight_alone "*|*" start_alone "*) checks_alone ;; esac
    case " $first_pass " in *_gpm_*) checks_gpm ;; esac
    case " $first_pass " in *" release_pair "*) pair_check ;; esac
fi
if [ $STOPPED = 1 ]; then note "QUEUE STOPPED (deadline)${FAILED:+ with failures:$FAILED}"; [ -z "$FAILED" ]; exit $?; fi
if [ -n "$FAILED" ]; then note "QUEUE DONE FAILED:$FAILED"; exit 1; fi
note "QUEUE DONE ok"
