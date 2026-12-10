#!/usr/bin/env bash
# Piper, the three tasks of the forward GPM e999 run (grape -> carrot -> sausage) in the opposite order (Thu 10 Dec 2026):
# sausage -> carrot -> grape under GPM e999 (curriculum piper_sausage_carrot_grape), STAGE = 36,200 steps per trained
# stage. Stage 0 is adopted from the sausage-only model's final.pt (--init-stage0-checkpoint, pinned by SHA-256), so every
# later task is normalised with sausage's stats. The reverse half of scripts/queue_piper_potstove.sh, cut to three tasks:
#   1. the stats gate: scripts/hw/piper_stats_fit.py --verify must find a passing report for exactly the sausage final.pt,
#      carrot and grape (full registry names) and their caches as they are now; a failed or stale report reruns the
#      check, and a failure skips the training;
#   2. the run, admitted only if its remaining training plus its checks fit before the deadline;
#   3. its checks: offline checks of every task learned so far on stage1-2.pt (the forgetting matrix; stage 0's is the
#      sausage-alone run's own offline_check.json), relight on stage2.pt for all three, grape's start check, and carrot's
#      release pair check stage1.pt -> stage2.pt ("after grape"; grape is not learned before stage 2).
# Recovery: a run directory without stage2.pt is not thrown away. Its stage checkpoints are found through the resume chain
# (scripts/hw/piper_stage_checkpoint.py); if stage 0 is still the pinned sausage final.pt, the latest stage that
# run_continual --check-resume-only accepts is resumed (the directory moved aside to interrupted/, the resume written into
# the canonical directory), so only the remaining stages are trained again. Every stage checkpoint the checks read is
# located through the chain too. A step whose output exists is skipped, so a relaunch continues. A failed step is retried
# once at the end if it still fits. The deadline and the GPU lock are scripts/lib_window.sh's. Do not serve a policy on
# this GPU while it trains (Xid 8 risk): serve_piper.py takes the lock.
#
# Usage:   bash scripts/queue_piper_rev3.sh --deadline 2026-12-11T10:00:00+01:00 [--preflight-only]
#          (in a window: bash scripts/queue_window.sh --deadline ... --no-e3 --piper-queue rev3)
# Status:  the last line of results/piper_queue/rev3/<launch>/queue.log is "QUEUE DONE ok", "QUEUE STOPPED (deadline)"
#          or "QUEUE DONE FAILED: <steps>" (exit 0, 0, 1). A deadline stop exits 0 even when no step started, so only
#          "QUEUE DONE ok" means the run and its checks are there; it does not mean the results read well.
# Testing: as lib_window.sh (QUEUE_DRY_RUN=1, QUEUE_FAIL_STEP=<name>, QUEUE_NOW). In a dry run the stats check writes
#          "passed <sha>" or "failed <sha>" (QUEUE_FAIL_STEP=stats_fit) and logs the command it would run to
#          stats_fit.log, and a run_continual step creates the files the real one would (stage checkpoints, resume.json,
#          the stage-0 record). Dry runs write placeholder checkpoints: run them only with QUEUE_RESULTS_ROOT elsewhere.
set -u
USAGE="usage: queue_piper_rev3.sh --deadline ISO [--preflight-only]"
DEADLINE=""; PREFLIGHT_ONLY=0
while [ $# -gt 0 ]; do
    case "$1" in
        --deadline) DEADLINE="${2:-}"; shift 2 || { echo "$USAGE" >&2; exit 2; } ;;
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
LOGDIR="${QUEUE_LOG_ROOT:-$RES/piper_queue/rev3}/queue_$(date +%Y%m%d_%H%M%S)"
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
ALONE_CK=$RES/piper_sausage/shift8/single__piper__${SAUSAGE}__seed0/checkpoints/final.pt
ALONE_SHA=020c935e7d3cbde0472abec74c2de5e046dd6079327ca6bae17eefdd41680d03
REV=$RES/piper_cl/piper_sausage_carrot_grape__gpm_projected_adam_e999__seed0
REV_STATS=$RES/piper_sausage/stats_fit_rev3.json    # carrot and grape under sausage's stats (sausage alone final.pt)
# Training hours per stage (stage 0 adopted), memory capture after each stage, and the checks.
REV_EST=(0 6 6)
REV_CAPTURE=0.2
REV_CHECKS=0.8
FLAGS=(--augment-daylight 0.3 --augment-shadow 0.5 --augment-shadow-maps datasets/piper/shadow_maps/table2_train.npz
       --augment-shadow-map-share 0.5 --augment-shift-px 8)
RECIPE=(--method gpm_e999 --embodiment agilex_piper_table2_336 --policy flowpolicy_base_t1300 --seed 0 --amp
        --steps-per-task "$STAGE" --no-eval --no-t1-check --probe-every 1000 "${FLAGS[@]}")
REV_BASE=(--curriculum piper_sausage_carrot_grape "${RECIPE[@]}")

sha_of() { sha256sum "$1" | cut -d' ' -f1; }

preflight() {
    local ok=1
    if [ "$DRY" != "1" ]; then
        [ -z "$(git status --porcelain)" ] || { echo "dirty tree"; git status --porcelain; ok=0; }
        local t
        for t in $SAUSAGE $CARROT $GRAPE; do
            [ -f "datasets/piper/cache/$t.h5" ] || { echo "no cache for $t"; ok=0; }
        done
        if [ ! -f "$ALONE_CK" ]; then echo "no sausage-alone checkpoint $ALONE_CK"; ok=0
        elif [ "$(sha_of "$ALONE_CK")" != "$ALONE_SHA" ]; then echo "$ALONE_CK is not the pinned $ALONE_SHA"; ok=0; fi
        [ "$(free_gb /home/oguzhan)" -ge "$MIN_FREE_GB" ] || { echo "less than $MIN_FREE_GB GB free"; ok=0; }
    fi
    [ $ok = 1 ]
}

disk_ok() {
    [ "$DRY" = "1" ] && return 0
    local free
    free=$(free_gb /home/oguzhan)
    if [ "$free" -lt "$MIN_FREE_GB" ]; then note "refuse $1: ${free} GB free < ${MIN_FREE_GB}"; FAILED="$FAILED $1"; return 1; fi
}

hours() { awk "BEGIN { printf \"%.2f\", $* }"; }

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

# ---- the stats gate --------------------------------------------------------------------------------------------------

stats_verify() {
    local cmd=("$PY" scripts/hw/piper_stats_fit.py --verify "$REV_STATS" --checkpoint "$ALONE_CK" --tasks $CARROT $GRAPE)
    if [ "$DRY" = "1" ]; then
        echo "${cmd[*]}" >> "$LOGDIR/stats_verify.log"
        [ -f "$REV_STATS" ] && grep -qx "passed $(sha_of "$ALONE_CK")" "$REV_STATS"
    else
        "${cmd[@]}" >> "$LOGDIR/stats_gate.log" 2>&1
    fi
}

# stats_gate: 0 only with a valid passing report for the sausage final.pt; reruns the check otherwise.
stats_gate() {
    if [ ! -e "$ALONE_CK" ]; then
        note "SKIP the run: no sausage-alone checkpoint at $ALONE_CK"
        FAILED="$FAILED stats_gate"
        return 1
    fi
    if stats_verify; then note "stats gate: a valid pass ($REV_STATS)"; return 0; fi
    [ $STOPPED = 1 ] && return 3
    if ! fits 0.25; then note "STOP before stats_fit: 0.25 h does not fit before the deadline"; STOPPED=1; return 3; fi
    note "START stats_fit (carrot and grape under the stats of $ALONE_CK)"
    local rc cmd=("$PY" scripts/hw/piper_stats_fit.py --checkpoint "$ALONE_CK" --tasks $CARROT $GRAPE --out "$REV_STATS")
    if [ "$DRY" = "1" ]; then
        echo "${cmd[*]}" > "$LOGDIR/stats_fit.log"
        mkdir -p "$(dirname "$REV_STATS")"
        if [ "${QUEUE_FAIL_STEP:-}" = "stats_fit" ]; then rc=1; echo "failed $(sha_of "$ALONE_CK")" > "$REV_STATS"
        else rc=0; echo "passed $(sha_of "$ALONE_CK")" > "$REV_STATS"; fi
    else
        "${cmd[@]}" > "$LOGDIR/stats_fit.log" 2>&1
        rc=$?
    fi
    note "END stats_fit rc=$rc"
    if stats_verify; then note "stats gate: passed"; return 0; fi
    note "stats gate FAILED: carrot or grape does not fit sausage's stats ($REV_STATS); the run is skipped"
    FAILED="$FAILED stats_gate"
    return 1
}

# ---- the run ---------------------------------------------------------------------------------------------------------

# resume_ok OWNER K: run_continual accepts a resume from OWNER's stageK.pt (written to a scratch root, nothing created)
resume_ok() {
    local owner=$1 k=$2
    if [ "$DRY" = "1" ]; then [ "${QUEUE_FAIL_STEP:-}" != "resume_check_$k" ]; return; fi
    "$PY" scripts/run_continual.py "${REV_BASE[@]}" --results-root "$RES/piper_cl/.resume_check" --resume-run "$owner" \
        --start-stage $((k + 1)) --resume-sha256 "$(sha_of "$owner/checkpoints/stage$k.pt")" --check-resume-only \
        >> "$LOGDIR/rev_resume_check.log" 2>&1
}

# rev_need FROM: hours for stages FROM..2 with their memory captures (and stage 0's, when FROM = 0), plus the checks
rev_need() {
    local from=$1 h=0 k
    for k in 0 1 2; do
        [ "$k" -ge "$from" ] && h=$(hours "$h + ${REV_EST[$k]} + $REV_CAPTURE")
    done
    hours "$h + $REV_CHECKS"
}

# dry_rev FROM SRC SRCSHA: in a dry run, the files run_continual would write
dry_rev() {
    local from=$1 src=$2 srcsha=$3 k
    mkdir -p "$REV/checkpoints" "$REV/train"
    for k in 0 1 2; do [ "$k" -ge "$from" ] && touch "$REV/checkpoints/stage$k.pt"; done
    if [ "$from" -eq 0 ]; then
        printf '{"init_checkpoint": {"sha256": "%s"}}\n' "$(sha_of "$ALONE_CK")" > "$REV/train/stage0_record.json"
    else
        printf '{"run": "%s", "start_stage": %d, "sha256": "%s"}\n' "$src" "$from" "$srcsha" > "$REV/resume.json"
    fi
}

train_rev() {
    [ $STOPPED = 1 ] && return 3
    local final=$REV/checkpoints/stage2.pt
    if [ -e "$final" ]; then note "SKIP train_rev (done: $final)"; return 0; fi
    disk_ok train_rev || return 1
    local alone_sha k=-1 src="" srcsha="" kk owner init
    alone_sha=$(sha_of "$ALONE_CK")
    if [ -e "$REV" ]; then
        init=$("$PY" "${HELPER[@]}" init-sha "$REV" 2>/dev/null) || init=""
        if [ "$init" = "$alone_sha" ]; then
            while read -r kk owner; do
                [ -n "$kk" ] && [ "$kk" -lt 2 ] || continue
                if resume_ok "$owner" "$kk"; then k=$kk; src=$owner; break; fi
                note "train_rev: a resume from $owner stage$kk.pt is refused; trying an earlier stage"
            done < <("$PY" "${HELPER[@]}" available "$REV" 3 2>/dev/null)
        else
            note "train_rev: $REV's stage 0 is not the sausage-alone final.pt (${init:-no record}); starting fresh"
        fi
    fi
    local from=$((k + 1)) need train_h cap
    need=$(rev_need "$from")
    train_h=$(hours "$need - $REV_CHECKS")
    if ! fits "$need"; then
        note "STOP before train_rev: ${need} h (stages ${from}-2 with their checks) does not fit before the deadline"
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
        note "train_rev: fresh, stage 0 adopted from $ALONE_CK ($need h with checks)"
        bounded train_rev "$final" "$train_h" "$cap" "$PY" scripts/run_continual.py "${REV_BASE[@]}" \
            --init-stage0-checkpoint "$ALONE_CK" --results-root "$RES/piper_cl"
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

# rev_ck K: stage K's checkpoint of the run, wherever the resume chain keeps it
rev_ck() { "$PY" "${HELPER[@]}" path "$REV" "$1" 2>> "$LOGDIR/rev_paths.log"; }

checks_rev() {
    [ -e "$REV/checkpoints/stage2.pt" ] || return 0
    local k ck name task
    for k in 0 1 2; do
        if ! rev_ck "$k" > /dev/null; then note "rev_artifacts: no stage$k.pt through $REV's resume chain"; FAILED="$FAILED rev_artifacts"; return 1; fi
    done
    for k in 1 2; do
        ck=$(rev_ck "$k")
        for name in sausage:$SAUSAGE carrot:$CARROT grape:$GRAPE; do
            task=${name#*:}; name=${name%%:*}
            [ "$k:$name" = "1:grape" ] && continue                   # not learned yet at stage 1
            [ $STOPPED = 1 ] && return 3
            check_task offline "offline_rev_s${k}_$name" "$task" "$ck" "$REV/offline_check_s${k}_${name}.json"
        done
    done
    ck=$(rev_ck 2)
    for name in sausage:$SAUSAGE carrot:$CARROT grape:$GRAPE; do
        task=${name#*:}; name=${name%%:*}
        [ $STOPPED = 1 ] && return 3
        check_task relight "relight_rev_$name" "$task" "$ck" "$REV/relight_check_${name}.json"
    done
    [ $STOPPED = 1 ] && return 3
    check_task start start_rev_grape "$GRAPE" "$ck" "$REV/start_check_grape.json"
    [ $STOPPED = 1 ] && return 3
    bounded release_pair_rev "$REV/release_check/pair_carrot.json" 0.5 3600 "$PY" scripts/hw/piper_release_check.py pair \
        --tasks carrot --stage1 "$(rev_ck 1)" --stage2 "$ck" --comparison "after grape" \
        --out "$REV/release_check/pair_carrot.json"
}

rev_chain() {
    stats_gate || return $?
    train_rev || return $?
    checks_rev
}

note "QUEUE START piper_rev3 deadline $DEADLINE at $(git rev-parse --short HEAD)$(git diff --quiet HEAD && echo '' || echo ' (DIRTY)') free $(free_gb /home/oguzhan) GB"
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

rev_chain

# One retry of the chain if any of it failed and it still fits: the gate reruns its check, a failed training recovers
# from its last stage, and checks already written are skipped.
if [ $STOPPED = 0 ] && [ -n "$FAILED" ]; then
    first_pass="$FAILED"; FAILED=""
    case " $first_pass " in *" stats_gate "*|*" train_rev "*|*_rev_*|*" release_pair_rev "*|*" rev_artifacts "*)
        note "retry the chain"; rev_chain ;; esac
fi
if [ $STOPPED = 1 ]; then note "QUEUE STOPPED (deadline)${FAILED:+ with failures:$FAILED}"; [ -z "$FAILED" ]; exit $?; fi
if [ -n "$FAILED" ]; then note "QUEUE DONE FAILED:$FAILED"; exit 1; fi
note "QUEUE DONE ok"
