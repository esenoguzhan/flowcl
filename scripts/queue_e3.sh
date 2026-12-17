#!/usr/bin/env bash
# E3, the 8-task evaluation (docs/thesis_plan.md), trained from scratch on this machine (env B, ThinkStation-2), in pieces
# that fit GPU windows around arm sessions (planned Thu 3 Dec 2026). Each arm is a 4-task seq_hetero run in results/envB/,
# resumed at stage 4 into seq_hetero_t8 (E3's design: every arm keeps seq_hetero's seed namespace, so all arms pair). The
# smoke scripts/queue_e3_smoke.sh showed on env B that the stage-4 resume equals an uninterrupted T4->T5 transition.
# Existing complete env-B 4-task runs (seq_ft, GPM and e99, seeds 0-1) are reused; gamma's runs are not.
#
# Per seed S, in order (a step whose output exists is skipped):
#   seq_ft 4-task -> seq_ft 8;  gpm 4-task;  e999 4-task -> e999 8;  ne90 4-task -> ne90 8;  gpm 8;
#   e99 4-task -> e99 8;  replay 4-task -> replay 8
# Then, after every seed's runs above, per seed: the joint reference (one policy trained on all eight tasks together,
#   30,000 steps per task; run_continual --joint-reference, rollouts in the seed's E3 namespace), then per seed:
#   ne70 4-task -> ne70 8.
# (Order of Thu 17 Dec 2026: e999 added, the threshold of the GPM runs on the Piper arm, and run first; the joint
#  reference added; ne70 moved last.)
#   4-task runs: --curriculum seq_hetero --amp --seed S (gpm: T1 pairing against seq_ft; e99, e999, ne90, ne70: T1 pairing and
#     identity against GPM at stages 0-1; replay: T1 pairing and identity against seq_ft at stage 0), each followed by a
#     strict 4-task report against seq_ft (configs/analysis/sequence_report_envb.yaml) -> results/envB/reports4/;
#   8-task runs: --resume-run <4-task run> --start-stage 4 --resume-sha256 <its stage3.pt> --no-eval-unseen
#     --probe-every 1000, after --check-resume-only; each arm's strict 8-task report against seq_ft 8
#     (configs/analysis/sequence_report_t8_envb.yaml) -> results/envB/e3/<arm>_seed<S>/report.json.
# Reports are separate steps keyed on their own output: a report runs whenever its run and its reference are complete
# and it is missing, so a relaunch fills them in without retraining (a pass over every seed runs first).
# Dependencies: no seq_ft 4-task -> none of that seed's other 4-task runs; no GPM 4-task -> no e99/e999/ne90/ne70 4-task;
# no 4-task run -> no resume. An identity failure (bitwise within env B) stops the queue: it would recur.
# A partial run directory (no result.json) found before its step is moved to results/envB/interrupted/ and redone.
# Deadline and GPU lock: scripts/lib_window.sh. Workers run as .venv/bin/python directly so the timeout signals them.
#
# Usage:   bash scripts/queue_e3.sh --deadline ISO [--seeds "0 1 2"] [--est-4task 5.0] [--est-resume 6.5] [--preflight-only]
# Status:  the last line of results/logs/queue_<time>_e3/queue.log is "QUEUE DONE ok", "QUEUE STOPPED (deadline)" or
#          "QUEUE DONE FAILED: <steps>" (exit 0, 0, 1).
# Testing: QUEUE_DRY_RUN=1, QUEUE_FAIL_STEP=<step>, QUEUE_IDENTITY_FAIL=<step>, QUEUE_NOW, QUEUE_LOG_ROOT,
#          QUEUE_RESULTS_ROOT (stands for results/envB).
set -u
USAGE="usage: queue_e3.sh --deadline ISO [--seeds \"0 1 2\"] [--est-4task H] [--est-resume H] [--preflight-only]"
DEADLINE=""; SEEDS="0 1 2"; EST4=5.0; EST8=6.5; EST_JOINT=8.0; PREFLIGHT_ONLY=0
while [ $# -gt 0 ]; do
    case "$1" in
        --deadline) DEADLINE="${2:-}"; shift 2 || { echo "$USAGE" >&2; exit 2; } ;;
        --seeds) SEEDS="${2:-}"; shift 2 || { echo "$USAGE" >&2; exit 2; } ;;
        --est-4task) EST4="${2:-}"; shift 2 || { echo "$USAGE" >&2; exit 2; } ;;
        --est-resume) EST8="${2:-}"; shift 2 || { echo "$USAGE" >&2; exit 2; } ;;
        --preflight-only) PREFLIGHT_ONLY=1; shift ;;
        *) echo "unknown argument '$1'; $USAGE" >&2; exit 2 ;;
    esac
done
[ -n "$DEADLINE" ] || { echo "$USAGE" >&2; exit 2; }
for S in $SEEDS; do case "$S" in 0|1|2) ;; *) echo "seeds are 0, 1, 2; got '$S'" >&2; exit 2 ;; esac; done
cd "$(dirname "$0")/.." || exit 1
# shellcheck source=scripts/lib_window.sh
. scripts/lib_window.sh
deadline_init "$DEADLINE" || exit 2
export MUJOCO_GL=egl

RES=${QUEUE_RESULTS_ROOT:-results/envB}
LOGDIR="${QUEUE_LOG_ROOT:-results/logs}/queue_$(date +%Y%m%d_%H%M%S)_e3"
mkdir -p "$LOGDIR"
QUEUE_LOG="$LOGDIR/queue.log"
FAILED=""; STOPPED=0; HALT=0; HALT_OPEN=0
PY="$(pwd)/.venv/bin/python"
MIN_FREE_GB=20
ARMS="seq_ft gpm_e999 gpm_ne90 gpm gpm_e99 replay gpm_ne70"

label() {
    case "$1" in
        seq_ft) echo seq_ft ;; gpm) echo gpm_projected_adam ;; gpm_e99) echo gpm_projected_adam_e99 ;;
        gpm_e999) echo gpm_projected_adam_e999 ;;
        gpm_ne90) echo gpm_projected_adam_ne90 ;; gpm_ne70) echo gpm_projected_adam_ne70 ;; replay) echo replay ;;
    esac
}
four() { echo "$RES/seq_hetero__$(label "$1")__seed$2"; }
eight() { echo "$RES/seq_hetero_t8__$(label "$1")__seed$2"; }
done_run() { [ -e "$1/result.json" ]; }
# scripts/main_eval.py writes both: closed.json (an optional arm left unfinished on the record) and opened.json (the
# results are open, so nothing may be trained any more).
closed_arm() { [ -e "$RES/e3/closed.json" ] && grep -q "\"method\": \"$1\"" "$RES/e3/closed.json"; }
results_open() { [ -e "$RES/e3/opened.json" ]; }
refuse_open() { results_open && { note "refuse $1: E3's results are open ($RES/e3/opened.json)"; FAILED="$FAILED $1"; HALT_OPEN=1; }; }

preflight() {
    local ok=1 f
    [ -z "$(git status --porcelain)" ] || { echo "dirty tree"; git status --porcelain; ok=0; }
    local torch_v
    torch_v=$("$PY" -c 'import torch; print(torch.__version__)') || ok=0
    [ "$torch_v" = "2.9.1+cu128" ] || { echo "torch $torch_v, expected 2.9.1+cu128 (env B)"; ok=0; }
    grep -q "$(pwd)/benchmark" ~/.libero/config.yaml || { echo "~/.libero/config.yaml does not point at $(pwd)"; ok=0; }
    for f in libero_10/STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy_demo.hdf5 \
             libero_90/KITCHEN_SCENE6_close_the_microwave_demo.hdf5 \
             libero_10/KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it_demo.hdf5 \
             libero_90/KITCHEN_SCENE10_put_the_chocolate_pudding_in_the_top_drawer_of_the_cabinet_and_close_it_demo.hdf5; do
        [ -f "benchmark/LIBERO/libero/datasets/$f" ] || { echo "missing T5-T8 demos: $f"; ok=0; }
    done
    [ "$(free_gb "$(pwd)/results")" -ge 40 ] || { echo "less than 40 GB free"; ok=0; }
    local S m d
    for S in $SEEDS; do for m in $ARMS; do
        d=$(four "$m" "$S")
        if done_run "$d"; then echo "source $d stage3.pt $(sha256sum "$d/checkpoints/stage3.pt" | cut -d' ' -f1)"; fi
    done; done
    [ $ok = 1 ]
}

identity_failed() {   # STEP RUN_DIR
    if [ "${QUEUE_DRY_RUN:-0}" = "1" ]; then [ "${QUEUE_IDENTITY_FAIL:-}" = "$1" ]; return; fi
    local f
    for f in "$2/identity_stage0.json" "$2/identity_stage1.json"; do
        [ -e "$f" ] && grep -q '"passed": false' "$f" && { note "IDENTITY FAILED: $f"; return 0; }
    done
    return 1
}

ready_for_training() {   # NAME RUN_DIR: the results still closed, disk, and a partial directory moved aside
    refuse_open "$1" && return 1
    if [ "${QUEUE_DRY_RUN:-0}" != "1" ] && [ "$(free_gb "$(pwd)/results")" -lt "$MIN_FREE_GB" ]; then
        note "refuse $1: less than $MIN_FREE_GB GB free"; FAILED="$FAILED $1"; return 1
    fi
    if [ -e "$2" ] && ! done_run "$2"; then move_aside "$2" "$RES/interrupted"; fi
}

train4() {   # ARM SEED
    local m=$1 S=$2 name="four_${1}_s$2" run args
    run=$(four "$m" "$S")
    done_run "$run" && { note "SKIP $name (done: $run/result.json)"; return 0; }
    closed_arm "$m" && { note "SKIP $name (closed on the record: $RES/e3/closed.json)"; return 0; }
    if [ "$m" != seq_ft ] && ! done_run "$(four seq_ft "$S")"; then
        note "SKIP $name: no seq_ft 4-task run for seed $S"; FAILED="$FAILED $name(skipped)"; return 1
    fi
    args=(--curriculum seq_hetero --amp --seed "$S" --method "$m" --results-root "$RES")
    case $m in
        seq_ft) ;;
        gpm) args+=(--t1-reference-run "$(four seq_ft "$S")") ;;
        gpm_e99|gpm_e999|gpm_ne90|gpm_ne70)
            done_run "$(four gpm "$S")" || { note "SKIP $name: no GPM 4-task run for seed $S"; FAILED="$FAILED $name(skipped)"; return 1; }
            args+=(--t1-reference-run "$(four seq_ft "$S")" --identity-reference-run "$(four gpm "$S")" --identity-stages 0 1) ;;
        replay) args+=(--t1-reference-run "$(four seq_ft "$S")" --identity-reference-run "$(four seq_ft "$S")" --identity-stages 0) ;;
    esac
    ready_for_training "$name" "$run" || return 1
    bounded "$name" "$run/result.json" "$EST4" 36000 "$PY" scripts/run_continual.py "${args[@]}"
    local rc=$?
    if [ $rc -ne 0 ] && [ $rc -ne 3 ] && identity_failed "$name" "$run"; then
        HALT=1; note "HALT: identity failure in $name; every later step is skipped"
    fi
    return $rc
}

train8() {   # ARM SEED
    local m=$1 S=$2 name="eight_${1}_s$2" src run sha args
    src=$(four "$m" "$S"); run=$(eight "$m" "$S")
    done_run "$run" && { note "SKIP $name (done: $run/result.json)"; return 0; }
    closed_arm "$m" && { note "SKIP $name (closed on the record: $RES/e3/closed.json)"; return 0; }
    done_run "$src" || { note "SKIP $name: no 4-task run $src"; FAILED="$FAILED $name(skipped)"; return 1; }
    if [ "${QUEUE_DRY_RUN:-0}" = "1" ]; then sha=DRYRUN; else sha=$(sha256sum "$src/checkpoints/stage3.pt" | cut -d' ' -f1); fi
    args=(--curriculum seq_hetero_t8 --amp --seed "$S" --method "$m" --resume-run "$src" --start-stage 4
          --resume-sha256 "$sha" --no-eval-unseen --probe-every 1000 --results-root "$RES")
    ready_for_training "$name" "$run" || return 1
    if ! fits "$EST8"; then note "STOP before $name: ${EST8} h does not fit before the deadline"; STOPPED=1; return 3; fi
    if [ "${QUEUE_DRY_RUN:-0}" != "1" ]; then
        note "CHECK $name: --check-resume-only"
        "$PY" scripts/run_continual.py "${args[@]}" --check-resume-only > "$LOGDIR/${name}_check.log" 2>&1 \
            || { note "END ${name}_check rc=1 (the resume would be refused)"; FAILED="$FAILED ${name}_check"; return 1; }
    fi
    bounded "$name" "$run/result.json" "$EST8" 43200 "$PY" scripts/run_continual.py "${args[@]}"
}

joint8() {   # SEED: one policy on the union of the eight tasks; reference.json is written last
    local S=$1 name="joint_s$1" run="$RES/joint__seq_hetero_t8__seed$1"
    [ -e "$run/reference.json" ] && { note "SKIP $name (done: $run/reference.json)"; return 0; }
    refuse_open "$name" && return 1
    if [ "${QUEUE_DRY_RUN:-0}" != "1" ] && [ "$(free_gb "$(pwd)/results")" -lt "$MIN_FREE_GB" ]; then
        note "refuse $name: less than $MIN_FREE_GB GB free"; FAILED="$FAILED $name"; return 1
    fi
    move_aside "$run" "$RES/interrupted"
    bounded "$name" "$run/reference.json" "$EST_JOINT" 43200 "$PY" scripts/run_continual.py --curriculum seq_hetero_t8 \
        --amp --seed "$S" --joint-reference --joint-eval-namespace "seq_hetero__seq_ft__seed$S" --results-root "$RES"
}

report4() {   # ARM SEED (not seq_ft)
    local m=$1 S=$2 out
    out=$RES/reports4/$(label "$m")_seed$S.json
    [ -e "$out" ] && return 0
    done_run "$(four "$m" "$S")" && done_run "$(four seq_ft "$S")" || return 0
    bounded "report4_${m}_s$S" "$out" 0 3600 "$PY" scripts/sequence_report.py --method-run "$(four "$m" "$S")" \
        --reference-run "$(four seq_ft "$S")" --out "$out" --strict-provenance \
        --config configs/analysis/sequence_report_envb.yaml
}

report8() {   # ARM SEED (not seq_ft)
    local m=$1 S=$2 out
    out=$RES/e3/$(label "$m")_seed$S/report.json
    [ -e "$out" ] && return 0
    done_run "$(eight "$m" "$S")" && done_run "$(eight seq_ft "$S")" || return 0
    bounded "report8_${m}_s$S" "$out" 0 3600 "$PY" scripts/sequence_report.py --method-run "$(eight "$m" "$S")" \
        --reference-run "$(eight seq_ft "$S")" --out "$out" --strict-provenance \
        --config configs/analysis/sequence_report_t8_envb.yaml
}

fill_reports() {   # SEED: every missing report whose run and reference exist
    local m
    for m in $ARMS; do
        [ "$m" = seq_ft ] && continue
        [ $STOPPED = 1 ] && return
        report4 "$m" "$1"
        report8 "$m" "$1"
    done
}

note "QUEUE START e3 seeds '$SEEDS' deadline $DEADLINE git $(git rev-parse HEAD) status '$(git status --porcelain | wc -l) changes' free $(free_gb "$(pwd)/results") GB"
if results_open; then
    note "STOP: E3's results are open ($RES/e3/opened.json); nothing is trained after that"
    note "QUEUE DONE FAILED: results open"; exit 1
fi
if [ "${QUEUE_DRY_RUN:-0}" != "1" ]; then
    if ! preflight > "$LOGDIR/preflight.log" 2>&1; then
        note "STOP: the preflight refused the launch (see $LOGDIR/preflight.log)"; note "QUEUE DONE FAILED: preflight"; exit 1
    fi
    note "preflight ok (sources' SHA-256 in $LOGDIR/preflight.log)"
    [ $PREFLIGHT_ONLY = 1 ] && { note "QUEUE DONE ok (preflight only)"; exit 0; }
fi
gpu_lock || { note "QUEUE DONE FAILED: gpu_lock"; exit 1; }
if [ "${QUEUE_DRY_RUN:-0}" != "1" ]; then
    nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,clocks.sm,utilization.gpu,memory.used,pstate \
        --format=csv -l 60 >> "$LOGDIR/gpu.csv" 2>&1 &
    GPU_LOG_PID=$!
    trap 'kill "$GPU_LOG_PID" 2>/dev/null' EXIT
fi

for S in $SEEDS; do fill_reports "$S"; done
run_specs() {   # SEED SPEC...: each "4 ARM" or "8 ARM" in order; returns 1 when the queue must end
    local S=$1 spec stage arm; shift
    for spec in "$@"; do
        [ $HALT = 1 ] || [ $HALT_OPEN = 1 ] || [ $STOPPED = 1 ] && return 1
        read -r stage arm <<< "$spec"
        if [ "$stage" = 4 ]; then train4 "$arm" "$S"; else train8 "$arm" "$S"; fi
        [ $STOPPED = 1 ] && return 1
        fill_reports "$S"
    done
    return 0
}

for S in $SEEDS; do
    run_specs "$S" "4 seq_ft" "8 seq_ft" "4 gpm" "4 gpm_e999" "8 gpm_e999" "4 gpm_ne90" "8 gpm_ne90" "8 gpm" \
        "4 gpm_e99" "8 gpm_e99" "4 replay" "8 replay" || break
done
for S in $SEEDS; do
    [ $HALT = 1 ] || [ $HALT_OPEN = 1 ] || [ $STOPPED = 1 ] && break
    joint8 "$S"
done
for S in $SEEDS; do
    run_specs "$S" "4 gpm_ne70" "8 gpm_ne70" || break
done

if [ $HALT = 1 ]; then note "QUEUE DONE FAILED:$FAILED (halted: identity)"; exit 1; fi
if [ $STOPPED = 1 ]; then note "QUEUE STOPPED (deadline)${FAILED:+ with failures:$FAILED}"; [ -z "$FAILED" ]; exit $?; fi
if [ -n "$FAILED" ]; then note "QUEUE DONE FAILED:$FAILED"; exit 1; fi
note "QUEUE DONE ok"
