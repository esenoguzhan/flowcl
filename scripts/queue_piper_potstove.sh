#!/usr/bin/env bash
# Piper, the pot_stove task (Tue 8 Dec 2026): pot_stove (registry pot_stove_trim2_ho10_336: 109 trained, 10 held out, 109
# left out), trained three ways with the shift8 recipe (daylight 0.3, shadows 0.5 with the table2 maps at share 0.5, 8 px
# shift, AMP) at STAGE = 36,200 steps per stage (shift8's ~100 passes over pot_stove's 23,572 frames is 36,900):
#   1. pot_stove alone (gate0);
#   2. forward: the GPM e999 run (grape -> carrot -> sausage) continued on pot_stove: run_continual resumed at stage 3 from
#      piper_grape_carrot_sausage__gpm_projected_adam_e999__seed0 (its stage2.pt pinned by SHA-256) into
#      piper_grape_carrot_sausage_potstove; then the offline and relight checks of the four tasks, grape's start check and
#      the release pair check (e999 stage2.pt -> stage3.pt, "after pot_stove");
#   3. reverse: pot_stove -> sausage (2 x STAGE) -> carrot -> grape under GPM e999, stage 0 adopted from (1)'s final.pt
#      (--init-stage0-checkpoint), every later task normalised with pot_stove's stats. It starts only after the stats gate:
#      scripts/hw/piper_stats_fit.py --verify must find a passing report for exactly (1)'s current final.pt, the three
#      later tasks and their caches as they are now (a failed or stale report reruns the check; a failure skips the
#      reverse run). It is admitted only if its remaining training plus its checks fit before the deadline. Then: offline
#      checks of every task learned so far on stage1-3.pt (the forgetting matrix), relight on stage3.pt for all four,
#      grape's start check, and carrot's release pair check stage2.pt -> stage3.pt ("after grape"; grape is not learned
#      before stage 3).
# Recovery of the reverse run: a run directory without stage3.pt is not thrown away. Its stage checkpoints are found
# through the resume chain (scripts/hw/piper_stage_checkpoint.py); if stage 0 is still (1)'s current final.pt, the latest
# stage that run_continual --check-resume-only accepts is resumed (the directory moved aside to interrupted/, the resume
# written into the canonical directory), so only the remaining stages are trained again. Every stage checkpoint the checks
# read is located through the chain too, so a recovered run is checked the same way.
# A step whose output exists is skipped, so a relaunch continues; a partial alone or forward directory is moved aside
# (kept). A failed training is retried once at the end if it still fits. The deadline and the GPU lock are
# scripts/lib_window.sh's. Do not serve a policy on this GPU while it trains (Xid 8 risk): serve_piper.py takes the lock.
#
# Usage:   bash scripts/queue_piper_potstove.sh --deadline 2026-12-10T13:00:00+01:00 [--est-train 6.5] [--preflight-only]
# Status:  the last line of results/piper_queue/potstove/<launch>/queue.log is "QUEUE DONE ok", "QUEUE STOPPED (deadline)"
#          or "QUEUE DONE FAILED: <steps>" (exit 0, 0, 1). "QUEUE DONE ok" means every step ran and exited 0, not that the
#          results read well: the pair check exits 0 when it reads "deferral worse".
# Testing: as lib_window.sh (QUEUE_DRY_RUN=1, QUEUE_FAIL_STEP=<name>, QUEUE_NOW); in a dry run the stats check writes
#          "passed <sha>" or "failed <sha>" (QUEUE_FAIL_STEP=stats_fit) and a run_continual step creates the files the real
#          one would (stage checkpoints, resume.json, the stage-0 record), so the gate and the recovery are exercised.
set -u
USAGE="usage: queue_piper_potstove.sh --deadline ISO [--est-train H] [--preflight-only]"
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
LOGDIR="${QUEUE_LOG_ROOT:-$RES/piper_queue/potstove}/queue_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOGDIR"
QUEUE_LOG="$LOGDIR/queue.log"
FAILED=""; STOPPED=0
DRY=${QUEUE_DRY_RUN:-0}
PY="$(pwd)/.venv/bin/python"
HELPER=(scripts/hw/piper_stage_checkpoint.py)
STAGE=36200
MIN_FREE_GB=30
GRAPE=new_grape_plus_trim2_ho10_336
CARROT=carrot_pot_trim2_ho10_336
SAUSAGE=sausage_pan_lid_trim2_ho10_336
POT=pot_stove_trim2_ho10_336
N_TRAIN=109
SRC=$RES/piper_cl/piper_grape_carrot_sausage__gpm_projected_adam_e999__seed0
SRC_SHA=3da1c3e86bf97c31bb03687552bb515b3dc33b04a40dc1935051f00556c076ca
ALONE=$RES/piper_potstove/shift8/single__piper__${POT}__seed0
FWD=$RES/piper_cl/piper_grape_carrot_sausage_potstove__gpm_projected_adam_e999__seed0
REV=$RES/piper_cl/piper_potstove_sausage_carrot_grape__gpm_projected_adam_e999__seed0
FWD_STATS=$RES/piper_potstove/stats_fit_fwd.json      # pot_stove under grape's stats (e999 stage2.pt)
REV_STATS=$RES/piper_potstove/stats_fit_rev.json      # sausage, carrot, grape under pot_stove's stats (alone final.pt)
# Reverse run: training hours per stage (stage 0 adopted), memory capture after each stage, and its checks.
REV_EST=(0 11.5 6 6)
REV_CAPTURE=0.2
REV_CHECKS=1.2
FLAGS=(--augment-daylight 0.3 --augment-shadow 0.5 --augment-shadow-maps datasets/piper/shadow_maps/table2_train.npz
       --augment-shadow-map-share 0.5 --augment-shift-px 8)
RECIPE=(--method gpm_e999 --embodiment agilex_piper_table2_336 --policy flowpolicy_base_t1300 --seed 0 --amp
        --steps-per-task "$STAGE" --no-eval --no-t1-check --probe-every 1000 "${FLAGS[@]}")
FWD_ARGS=(--curriculum piper_grape_carrot_sausage_potstove "${RECIPE[@]}" --resume-run "$SRC" --start-stage 3
          --resume-sha256 "$SRC_SHA" --results-root "$RES/piper_cl")
REV_BASE=(--curriculum piper_potstove_sausage_carrot_grape "${RECIPE[@]}")

sha_of() { sha256sum "$1" | cut -d' ' -f1; }

preflight() {
    local ok=1
    if [ "$DRY" != "1" ]; then
        [ -z "$(git status --porcelain)" ] || { echo "dirty tree"; git status --porcelain; ok=0; }
        local t
        for t in $POT $SAUSAGE $CARROT $GRAPE; do
            [ -f "datasets/piper/cache/$t.h5" ] || { echo "no cache for $t"; ok=0; }
        done
        [ "$(sha_of "$SRC/checkpoints/stage2.pt")" = "$SRC_SHA" ] || { echo "stage2.pt is not the pinned $SRC_SHA"; ok=0; }
        [ "$(free_gb /home/oguzhan)" -ge "$MIN_FREE_GB" ] || { echo "less than $MIN_FREE_GB GB free"; ok=0; }
        if [ ! -e "$FWD/checkpoints/stage3.pt" ]; then
            "$PY" scripts/run_continual.py "${FWD_ARGS[@]}" --check-resume-only > "$LOGDIR/check_resume.log" 2>&1 \
                || { echo "the forward resume would be refused (see $LOGDIR/check_resume.log)"; ok=0; }
            # pot_stove must fit grape's frozen stats (the forward run normalises it with them)
            if ! "$PY" scripts/hw/piper_stats_fit.py --verify "$FWD_STATS" --checkpoint "$SRC/checkpoints/stage2.pt" \
                    --tasks $POT > "$LOGDIR/stats_fit_fwd.log" 2>&1; then
                "$PY" scripts/hw/piper_stats_fit.py --checkpoint "$SRC/checkpoints/stage2.pt" --tasks $POT \
                    --out "$FWD_STATS" >> "$LOGDIR/stats_fit_fwd.log" 2>&1 \
                    || { echo "pot_stove does not fit grape's stats (see $LOGDIR/stats_fit_fwd.log)"; ok=0; }
            fi
        fi
    fi
    [ $ok = 1 ]
}

disk_ok() {
    [ "$DRY" = "1" ] && return 0
    local free
    free=$(free_gb /home/oguzhan)
    if [ "$free" -lt "$MIN_FREE_GB" ]; then note "refuse $1: ${free} GB free < ${MIN_FREE_GB}"; FAILED="$FAILED $1"; return 1; fi
}

# a run directory without its final checkpoint is partial: keep it, out of the way
clear_partial() {
    local dir=$1 final=$2
    if [ -e "$dir" ] && [ ! -e "$final" ]; then move_aside "$dir" "$(dirname "$dir")/interrupted"; fi
}

hours() { awk "BEGIN { printf \"%.2f\", $* }"; }

train_alone() {
    [ $STOPPED = 1 ] && return 3
    disk_ok train_alone || return 1
    clear_partial "$ALONE" "$ALONE/checkpoints/final.pt"
    bounded train_alone "$ALONE/checkpoints/final.pt" "$EST_TRAIN" 36000 "$PY" scripts/gate0.py --tasks "piper/$POT" \
        --embodiment agilex_piper_table2_336 --policy flowpolicy_base_t1300 --n-demos "$N_TRAIN" --no-eval \
        --train-steps "$STAGE" --amp --seed 0 --checkpoint-every 15000 --results-root "$RES/piper_potstove/shift8" \
        "${FLAGS[@]}"
}

checks_alone() {
    local ck=$ALONE/checkpoints/final.pt
    [ -e "$ck" ] || return 0
    [ $STOPPED = 1 ] && return 3
    bounded offline_alone "$ALONE/offline_check.json" 0.5 2700 "$PY" scripts/hw/piper_offline_check.py \
        --task "$POT" --checkpoint "$ck" --out "$ALONE/offline_check.json" || [ $STOPPED = 0 ] || return 3
    bounded relight_alone "$ALONE/relight_check.json" 0.5 2700 "$PY" scripts/hw/piper_relight_check.py \
        --checkpoint "$ck" --eval-task "$POT" --out "$ALONE/relight_check.json"
}

train_fwd() {
    [ $STOPPED = 1 ] && return 3
    disk_ok train_fwd || return 1
    clear_partial "$FWD" "$FWD/checkpoints/stage3.pt"
    bounded train_fwd "$FWD/checkpoints/stage3.pt" "$EST_TRAIN" 36000 "$PY" scripts/run_continual.py "${FWD_ARGS[@]}"
}

# check_task KIND NAME TASK CK OUT: one offline, relight or start check
check_task() {
    local kind=$1 name=$2 task=$3 ck=$4 out=$5
    case $kind in
        offline) bounded "$name" "$out" 0.5 2700 "$PY" scripts/hw/piper_offline_check.py --task "$task" \
                     --checkpoint "$ck" --out "$out" ;;
        relight) bounded "$name" "$out" 0.5 2700 "$PY" scripts/hw/piper_relight_check.py --checkpoint "$ck" \
                     --eval-task "$task" --out "$out" ;;
        start) bounded "$name" "$out" 0.5 2700 "$PY" scripts/hw/piper_start_check.py --checkpoint "$ck" \
                   --task "$task" --out "$out" ;;
    esac
}

checks_fwd() {
    local ck=$FWD/checkpoints/stage3.pt
    [ -e "$ck" ] || return 0
    local name task kind
    for name in pot:$POT sausage:$SAUSAGE grape:$GRAPE carrot:$CARROT; do
        task=${name#*:}; name=${name%%:*}
        for kind in offline relight start; do
            [ "$kind" = start ] && [ "$name" != grape ] && continue
            [ $STOPPED = 1 ] && return 3
            check_task "$kind" "${kind}_fwd_$name" "$task" "$ck" "$FWD/${kind}_check_${name}.json"
        done
    done
}

pair_fwd() {
    [ -e "$FWD/checkpoints/stage3.pt" ] || return 0
    [ $STOPPED = 1 ] && return 3
    bounded release_pair_fwd "$FWD/release_check/pair.json" 1.5 7200 "$PY" scripts/hw/piper_release_check.py pair \
        --stage1 "$SRC/checkpoints/stage2.pt" --stage2 "$FWD/checkpoints/stage3.pt" --comparison "after pot_stove" \
        --out "$FWD/release_check/pair.json"
}

# ---- the reverse run -------------------------------------------------------------------------------------------------

stats_verify() {
    local ck=$ALONE/checkpoints/final.pt
    if [ "$DRY" = "1" ]; then
        [ -f "$REV_STATS" ] && grep -qx "passed $(sha_of "$ck")" "$REV_STATS"
    else
        "$PY" scripts/hw/piper_stats_fit.py --verify "$REV_STATS" --checkpoint "$ck" --tasks $SAUSAGE $CARROT $GRAPE \
            >> "$LOGDIR/stats_gate.log" 2>&1
    fi
}

# stats_gate: 0 only with a valid passing report for the current alone final.pt; reruns the check otherwise.
stats_gate() {
    local ck=$ALONE/checkpoints/final.pt
    if [ ! -e "$ck" ]; then note "SKIP the reverse run: no pot_stove-alone checkpoint yet"; return 1; fi
    if stats_verify; then note "stats gate: a valid pass ($REV_STATS)"; return 0; fi
    [ $STOPPED = 1 ] && return 3
    if ! fits 0.25; then note "STOP before stats_fit: 0.25 h does not fit before the deadline"; STOPPED=1; return 3; fi
    note "START stats_fit (sausage, carrot and grape under the stats of $ck)"
    local rc
    if [ "$DRY" = "1" ]; then
        mkdir -p "$(dirname "$REV_STATS")"
        if [ "${QUEUE_FAIL_STEP:-}" = "stats_fit" ]; then rc=1; echo "failed $(sha_of "$ck")" > "$REV_STATS"
        else rc=0; echo "passed $(sha_of "$ck")" > "$REV_STATS"; fi
    else
        "$PY" scripts/hw/piper_stats_fit.py --checkpoint "$ck" --tasks $SAUSAGE $CARROT $GRAPE --out "$REV_STATS" \
            > "$LOGDIR/stats_fit.log" 2>&1
        rc=$?
    fi
    note "END stats_fit rc=$rc"
    if stats_verify; then note "stats gate: passed"; return 0; fi
    note "stats gate FAILED: the later tasks do not fit pot_stove's stats ($REV_STATS); the reverse run is skipped"
    FAILED="$FAILED stats_gate"
    return 1
}

# resume_ok OWNER K: run_continual accepts a resume from OWNER's stageK.pt (written to a scratch root, nothing created)
resume_ok() {
    local owner=$1 k=$2
    if [ "$DRY" = "1" ]; then [ "${QUEUE_FAIL_STEP:-}" != "resume_check_$k" ]; return; fi
    "$PY" scripts/run_continual.py "${REV_BASE[@]}" --results-root "$RES/piper_cl/.resume_check" --resume-run "$owner" \
        --start-stage $((k + 1)) --resume-sha256 "$(sha_of "$owner/checkpoints/stage$k.pt")" --check-resume-only \
        >> "$LOGDIR/rev_resume_check.log" 2>&1
}

# rev_need FROM: hours for stages FROM..3 with their memory captures (and stage 0's, when FROM = 0), plus the checks
rev_need() {
    local from=$1 h=0 k
    for k in 0 1 2 3; do
        [ "$k" -ge "$from" ] && h=$(hours "$h + ${REV_EST[$k]} + $REV_CAPTURE")
    done
    hours "$h + $REV_CHECKS"
}

# dry_rev FROM SRC SRCSHA: in a dry run, the files run_continual would write
dry_rev() {
    local from=$1 src=$2 srcsha=$3 k
    mkdir -p "$REV/checkpoints" "$REV/train"
    for k in 0 1 2 3; do [ "$k" -ge "$from" ] && touch "$REV/checkpoints/stage$k.pt"; done
    if [ "$from" -eq 0 ]; then
        printf '{"init_checkpoint": {"sha256": "%s"}}\n' "$(sha_of "$ALONE/checkpoints/final.pt")" > "$REV/train/stage0_record.json"
    else
        printf '{"run": "%s", "start_stage": %d, "sha256": "%s"}\n' "$src" "$from" "$srcsha" > "$REV/resume.json"
    fi
}

train_rev() {
    [ $STOPPED = 1 ] && return 3
    local final=$REV/checkpoints/stage3.pt
    if [ -e "$final" ]; then note "SKIP train_rev (done: $final)"; return 0; fi
    disk_ok train_rev || return 1
    local alone_sha k=-1 src="" srcsha="" kk owner init
    alone_sha=$(sha_of "$ALONE/checkpoints/final.pt")
    if [ -e "$REV" ]; then
        init=$("$PY" "${HELPER[@]}" init-sha "$REV" 2>/dev/null) || init=""
        if [ "$init" = "$alone_sha" ]; then
            while read -r kk owner; do
                [ -n "$kk" ] && [ "$kk" -lt 3 ] || continue
                if resume_ok "$owner" "$kk"; then k=$kk; src=$owner; break; fi
                note "train_rev: a resume from $owner stage$kk.pt is refused; trying an earlier stage"
            done < <("$PY" "${HELPER[@]}" available "$REV" 4 2>/dev/null)
        else
            note "train_rev: $REV's stage 0 is not the current pot_stove-alone final.pt (${init:-no record}); starting fresh"
        fi
    fi
    local from=$((k + 1)) need train_h cap
    need=$(rev_need "$from")
    train_h=$(hours "$need - $REV_CHECKS")
    if ! fits "$need"; then
        note "STOP before train_rev: ${need} h (stages ${from}-3 with their checks) does not fit before the deadline"
        STOPPED=1
        return 3
    fi
    cap=$(awk -v h="$need" 'BEGIN { printf "%d", h * 1.3 * 3600 }')
    if [ -e "$REV" ]; then
        local target
        target="$(dirname "$REV")/interrupted/$(basename "$REV").$(date +%Y%m%d_%H%M%S)"
        while [ -e "$target" ]; do target="$target.x"; done         # two recoveries within a second
        mkdir -p "$(dirname "$target")"
        mv "$REV" "$target" && note "MOVED partial $REV -> $target"
        [ "$src" = "$REV" ] && src=$target
    fi
    if [ "$from" -eq 0 ]; then
        note "train_rev: fresh, stage 0 adopted from $ALONE/checkpoints/final.pt ($need h with checks)"
        bounded train_rev "$final" "$train_h" "$cap" "$PY" scripts/run_continual.py "${REV_BASE[@]}" \
            --init-stage0-checkpoint "$ALONE/checkpoints/final.pt" --results-root "$RES/piper_cl"
    else
        srcsha=$(sha_of "$src/checkpoints/stage$k.pt")
        note "train_rev: recovered, resuming $src at stage $from ($need h with checks)"
        bounded train_rev "$final" "$train_h" "$cap" "$PY" scripts/run_continual.py "${REV_BASE[@]}" \
            --resume-run "$src" --start-stage "$from" --resume-sha256 "$srcsha" --results-root "$RES/piper_cl"
    fi
    local rc=$?
    [ "$DRY" = "1" ] && [ $rc -eq 0 ] && dry_rev "$from" "$src" "$srcsha"
    return $rc
}

# rev_ck K: stage K's checkpoint of the reverse run, wherever the resume chain keeps it
rev_ck() { "$PY" "${HELPER[@]}" path "$REV" "$1" 2>> "$LOGDIR/rev_paths.log"; }

checks_rev() {
    [ -e "$REV/checkpoints/stage3.pt" ] || return 0
    local k ck name task kind
    for k in 0 1 2 3; do
        if ! rev_ck "$k" > /dev/null; then note "rev_artifacts: no stage$k.pt through $REV's resume chain"; FAILED="$FAILED rev_artifacts"; return 1; fi
    done
    for k in 1 2 3; do
        ck=$(rev_ck "$k")
        for name in pot:$POT sausage:$SAUSAGE carrot:$CARROT grape:$GRAPE; do
            task=${name#*:}; name=${name%%:*}
            case "$k:$name" in 1:carrot|1:grape|2:grape) continue ;; esac   # not learned yet at that stage
            [ $STOPPED = 1 ] && return 3
            check_task offline "offline_rev_s${k}_$name" "$task" "$ck" "$REV/offline_check_s${k}_${name}.json"
        done
    done
    ck=$(rev_ck 3)
    for name in pot:$POT sausage:$SAUSAGE carrot:$CARROT grape:$GRAPE; do
        task=${name#*:}; name=${name%%:*}
        [ $STOPPED = 1 ] && return 3
        check_task relight "relight_rev_$name" "$task" "$ck" "$REV/relight_check_${name}.json"
    done
    [ $STOPPED = 1 ] && return 3
    check_task start start_rev_grape "$GRAPE" "$ck" "$REV/start_check_grape.json"
    [ $STOPPED = 1 ] && return 3
    bounded release_pair_rev "$REV/release_check/pair_carrot.json" 0.5 3600 "$PY" scripts/hw/piper_release_check.py pair \
        --tasks carrot --stage1 "$(rev_ck 2)" --stage2 "$ck" --comparison "after grape" \
        --out "$REV/release_check/pair_carrot.json"
}

rev_chain() {
    stats_gate || return $?
    train_rev || return $?
    checks_rev
}

note "QUEUE START piper_potstove deadline $DEADLINE at $(git rev-parse --short HEAD)$(git diff --quiet HEAD && echo '' || echo ' (DIRTY)') free $(free_gb /home/oguzhan) GB"
if ! preflight > "$LOGDIR/preflight.log" 2>&1; then
    note "STOP: the preflight refused the launch (see $LOGDIR/preflight.log)"
    note "QUEUE DONE FAILED: preflight"
    exit 1
fi
note "preflight ok"
[ $PREFLIGHT_ONLY = 1 ] && { note "QUEUE DONE ok (preflight only)"; exit 0; }
gpu_lock || { note "QUEUE DONE FAILED: gpu_lock"; exit 1; }
if [ "$DRY" != "1" ]; then
    nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,clocks.sm,utilization.gpu,memory.used,pstate \
        --format=csv -l 60 >> "$LOGDIR/gpu.csv" 2>&1 &
    GPU_LOG_PID=$!
    trap 'kill "$GPU_LOG_PID" 2>/dev/null' EXIT
fi

train_alone
train_fwd
checks_alone
checks_fwd
pair_fwd
rev_chain

# One retry per failed training (its checks follow), if it fits; a failed check alone is rerun once too. The reverse
# chain reruns whenever it is not complete: after an alone retry its gate sees the new checkpoint, after a failed
# training it recovers from the last stage.
if [ $STOPPED = 0 ] && [ -n "$FAILED" ]; then
    first_pass="$FAILED"; FAILED=""
    case " $first_pass " in *" train_alone "*) note "retry train_alone"; train_alone; checks_alone ;; esac
    case " $first_pass " in *" train_fwd "*) note "retry train_fwd"; train_fwd; checks_fwd; pair_fwd ;; esac
    case " $first_pass " in *" offline_alone "*|*" relight_alone "*) checks_alone ;; esac
    case " $first_pass " in *_fwd_*) checks_fwd ;; esac
    case " $first_pass " in *" release_pair_fwd "*) pair_fwd ;; esac
    case " $first_pass " in *" train_alone "*|*" stats_gate "*|*" train_rev "*|*_rev_*|*" release_pair_rev "*|*" rev_artifacts "*)
        [ $STOPPED = 0 ] && { note "retry the reverse chain"; rev_chain; } ;; esac
fi
if [ $STOPPED = 1 ]; then note "QUEUE STOPPED (deadline)${FAILED:+ with failures:$FAILED}"; [ -z "$FAILED" ]; exit $?; fi
if [ -n "$FAILED" ]; then note "QUEUE DONE FAILED:$FAILED"; exit 1; fi
note "QUEUE DONE ok"
