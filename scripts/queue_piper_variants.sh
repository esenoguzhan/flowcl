#!/usr/bin/env bash
# Piper, three replay-free GPM variants of the sausage stage (planned Sat 5 Dec 2026). After the e99 sausage stage
# (piper_grape_carrot_sausage__gpm_projected_adam_e99__seed0) carrot's release is deferred on its held-out demos, and the
# carrot memory check found a general leak through the ~1 % of carrot's input energy the 0.99 threshold leaves free.
# Each variant resumes the grape -> carrot e99 run at stage 2 (its stage1.pt pinned by SHA-256, the inherited namespace,
# the same text-cache warm-up), so its stage-2 training is e99's but for one setting, in this order:
#   e999  carrot's memory rebuilt at eps_later 0.999 (run_continual --rebuild-memory), sausage at 2 x 36,200 steps;
#   1x    e99 unchanged, the sausage stage at 1 x 36,200 steps (curriculum piper_grape_carrot_sausage_1x);
#   e995  carrot's memory rebuilt at 0.995, sausage at 2 x 36,200.
# Per variant: the training, the eight checks of the e99 run (sausage offline/relight/start, grape offline/relight/start,
# carrot offline/relight), then the release pair check twice: against the grape -> carrot stage 1 (pair.json) and
# against e99's stage 2 (pair_vs_e99.json, "than e99").
#
# Gates and admission:
#   * a threshold variant trains only with a passing capture check for this commit: results/piper_cl/rebuild_checks/
#     <run id>.json written by run_continual --rebuild-memory --rebuild-check-only (passed, git_sha = HEAD, the pinned
#     stage1.pt and memory_task1.pt, its eps); otherwise it is skipped ("skipped: no valid capture check"), the others go on;
#   * a training starts only if its estimate plus its checks' (EST_CHECKS) fits before the deadline; else it is skipped;
#   * a failed training is retried once at the end under the same admission, so a retry never displaces a later variant;
#     a check that failed is rerun once at the end.
# A step whose output exists is skipped, so a relaunch resumes; a partial run directory is moved aside first. Each
# training needs MIN_FREE_GB on /home. The deadline and the GPU lock are scripts/lib_window.sh's.
#
# Usage:   bash scripts/queue_piper_variants.sh --deadline 2026-12-07T13:00:00+01:00 [--est-long 12.5] [--est-short 6.5]
#                [--est-checks 3.0] [--preflight-only]
# Status:  per variant "STATUS <v>: completed | failed (...) | skipped (...)", then the last line of
#          results/piper_queue/variants/<launch>/queue.log: "QUEUE DONE ok" (every variant not skipped completed with all
#          its checks), "QUEUE STOPPED (deadline)" or "QUEUE DONE FAILED: <steps>" (exit 0, 0, 1).
set -u
USAGE="usage: queue_piper_variants.sh --deadline ISO [--est-long H] [--est-short H] [--est-checks H] [--preflight-only]"
DEADLINE=""; EST_LONG=12.5; EST_SHORT=6.5; EST_CHECKS=3.0; PREFLIGHT_ONLY=0
while [ $# -gt 0 ]; do
    case "$1" in
        --deadline) DEADLINE="${2:-}"; shift 2 || { echo "$USAGE" >&2; exit 2; } ;;
        --est-long) EST_LONG="${2:-}"; shift 2 || { echo "$USAGE" >&2; exit 2; } ;;
        --est-short) EST_SHORT="${2:-}"; shift 2 || { echo "$USAGE" >&2; exit 2; } ;;
        --est-checks) EST_CHECKS="${2:-}"; shift 2 || { echo "$USAGE" >&2; exit 2; } ;;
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
LOGDIR="${QUEUE_LOG_ROOT:-$RES/piper_queue/variants}/queue_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOGDIR"
QUEUE_LOG="$LOGDIR/queue.log"
FAILED=""; STOPPED=0
PY="$(pwd)/.venv/bin/python"
STAGE=36200
MIN_FREE_GB=20
GRAPE=new_grape_plus_trim2_ho10_336
CARROT=carrot_pot_trim2_ho10_336
SAUSAGE=sausage_pan_lid_trim2_ho10_336
SRC=$RES/piper_cl/piper_grape_carrot__gpm_projected_adam_e99__seed0
SRC_SHA=61737b22e00b586ee1bdde52c4eb8ce500de13ce55e17000b9cef4760a70ab6a
SRC_MEM_SHA=8ec499a5623e8d253d3133665dbada60300466b3f24c4fc4730911c7dd68ba70
E99_CK=$RES/piper_cl/piper_grape_carrot_sausage__gpm_projected_adam_e99__seed0/checkpoints/stage2.pt
FLAGS=(--augment-daylight 0.3 --augment-shadow 0.5 --augment-shadow-maps datasets/piper/shadow_maps/table2_train.npz
       --augment-shadow-map-share 0.5 --augment-shift-px 8)
COMMON=(--embodiment agilex_piper_table2_336 --policy flowpolicy_base_t1300 --seed 0 --amp --steps-per-task "$STAGE"
        --no-eval --no-t1-check --probe-every 1000 --resume-run "$SRC" --start-stage 2 --resume-sha256 "$SRC_SHA"
        "${FLAGS[@]}" --results-root "$RES/piper_cl")

VARIANTS=(e999 1x e995)
declare -A METHOD=([e999]=gpm_e999 [1x]=gpm_e99 [e995]=gpm_e995)
declare -A CURR=([e999]=piper_grape_carrot_sausage [1x]=piper_grape_carrot_sausage_1x [e995]=piper_grape_carrot_sausage)
declare -A EPS=([e999]=0.999 [1x]="" [e995]=0.995)
declare -A EST=([e999]=$EST_LONG [1x]=$EST_SHORT [e995]=$EST_LONG)
declare -A RUNID=([e999]=piper_grape_carrot_sausage__gpm_projected_adam_e999__seed0
                  [1x]=piper_grape_carrot_sausage_1x__gpm_projected_adam_e99__seed0
                  [e995]=piper_grape_carrot_sausage__gpm_projected_adam_e995__seed0)
declare -A STATUS=()
GATE_WHY=""

v_args() {   # VARIANT -> V_ARGS
    V_ARGS=(--curriculum "${CURR[$1]}" --method "${METHOD[$1]}" "${COMMON[@]}")
    if [ -n "${EPS[$1]}" ]; then V_ARGS+=(--rebuild-memory); fi
}

run_dir() { echo "$RES/piper_cl/${RUNID[$1]}"; }

# capture_ok VARIANT: a threshold variant's capture check passed for this commit, the pinned source and its threshold.
capture_ok() {
    local v=$1
    GATE_WHY=""
    [ -n "${EPS[$v]}" ] || return 0
    local report=$RES/piper_cl/rebuild_checks/${RUNID[$v]}.json
    if [ ! -f "$report" ]; then GATE_WHY="no report $report"; return 1; fi
    GATE_WHY=$(python3 - "$report" "$(git rev-parse HEAD)" "$SRC_SHA" "$SRC_MEM_SHA" "${EPS[$v]}" <<'EOF'
import json, sys
path, head, src, mem, eps = sys.argv[1:6]
try:
    r = json.load(open(path))
except Exception as e:  # an unreadable report is no check
    print(f"unreadable report: {e}")
    raise SystemExit
why = []
if r.get("passed") is not True:
    why.append("the check failed")
if r.get("git_sha") != head:
    why.append(f"commit {r.get('git_sha')} is not HEAD {head}")
if r.get("source_checkpoint_sha256") != src:
    why.append("another source checkpoint")
if (r.get("plan") or {}).get("source_memory_sha256") != mem:
    why.append("another source memory")
try:
    same_eps = abs(float(r.get("eps")) - float(eps)) <= 1e-12
except (TypeError, ValueError):
    same_eps = False
if not same_eps:
    why.append(f"threshold {r.get('eps')} is not {eps}")
print("; ".join(why))
EOF
)
    [ -z "$GATE_WHY" ]
}

preflight() {
    local ok=1
    [ "${QUEUE_DRY_RUN:-0}" = "1" ] && return 0
    [ -z "$(git status --porcelain)" ] || { echo "dirty tree"; git status --porcelain; ok=0; }
    [ -f "datasets/piper/cache/$SAUSAGE.h5" ] || { echo "no cache for $SAUSAGE"; ok=0; }
    [ -f "$E99_CK" ] || { echo "no e99 stage 2 ($E99_CK) for the pair against e99"; ok=0; }
    local sha
    sha=$(sha256sum "$SRC/checkpoints/stage1.pt" | cut -d' ' -f1)
    [ "$sha" = "$SRC_SHA" ] || { echo "stage1.pt is $sha, pinned $SRC_SHA"; ok=0; }
    sha=$(sha256sum "$SRC/method/memory_task1.pt" | cut -d' ' -f1)
    [ "$sha" = "$SRC_MEM_SHA" ] || { echo "memory_task1.pt is $sha, pinned $SRC_MEM_SHA"; ok=0; }
    [ "$(free_gb /home/oguzhan)" -ge "$MIN_FREE_GB" ] || { echo "less than $MIN_FREE_GB GB free"; ok=0; }
    local v
    for v in "${VARIANTS[@]}"; do
        [ -e "$(run_dir "$v")/checkpoints/stage2.pt" ] && continue
        v_args "$v"
        "$PY" scripts/run_continual.py "${V_ARGS[@]}" --check-resume-only > "$LOGDIR/check_resume_$v.log" 2>&1 \
            || { echo "the $v resume would be refused (see $LOGDIR/check_resume_$v.log)"; ok=0; }
        if capture_ok "$v"; then echo "$v: capture check ok"; else echo "$v: no valid capture check ($GATE_WHY): it will be skipped"; fi
    done
    [ $ok = 1 ]
}

disk_ok() {
    [ "${QUEUE_DRY_RUN:-0}" = "1" ] && return 0
    local free
    free=$(free_gb /home/oguzhan)
    if [ "$free" -lt "$MIN_FREE_GB" ]; then note "refuse $1: ${free} GB free < ${MIN_FREE_GB}"; FAILED="$FAILED $1"; return 1; fi
}

clear_partial() {
    local dir=$1 final=$2
    if [ -e "$dir" ] && [ ! -e "$final" ]; then move_aside "$dir" "$(dirname "$dir")/interrupted"; fi
}

# admit VARIANT: the gate and the admission (training + checks before the deadline); sets STATUS on a skip.
admit() {
    local v=$1 need
    if ! capture_ok "$v"; then
        STATUS[$v]="skipped (no valid capture check: $GATE_WHY)"
        note "SKIP train_$v: no valid capture check: $GATE_WHY"
        return 1
    fi
    need=$(awk -v a="${EST[$v]}" -v b="$EST_CHECKS" 'BEGIN { print a + b }')
    if ! fits "$need"; then
        STATUS[$v]="skipped (training and checks, ${need} h, do not fit before the deadline)"
        note "SKIP train_$v: ${need} h with its checks does not fit before the deadline"
        return 1
    fi
}

train_variant() {
    local v=$1 dir ck
    dir=$(run_dir "$v"); ck=$dir/checkpoints/stage2.pt
    if [ -e "$ck" ]; then note "SKIP train_$v (done: $ck)"; return 0; fi
    [ $STOPPED = 1 ] && return 3
    admit "$v" || return 2
    disk_ok "train_$v" || return 1
    clear_partial "$dir" "$ck"
    v_args "$v"
    bounded "train_$v" "$ck" "${EST[$v]}" 72000 "$PY" scripts/run_continual.py "${V_ARGS[@]}"
}

checks_variant() {
    local v=$1 dir ck
    dir=$(run_dir "$v"); ck=$dir/checkpoints/stage2.pt
    [ -e "$ck" ] || return 0
    local name task kind out
    for name in sausage:$SAUSAGE grape:$GRAPE carrot:$CARROT; do
        task=${name#*:}; name=${name%%:*}
        for kind in offline relight start; do
            [ "$kind" = start ] && [ "$name" = carrot ] && continue
            [ $STOPPED = 1 ] && return 3
            out=$dir/${kind}_check_${name}.json
            case $kind in
                offline) bounded "offline_${v}_$name" "$out" 0.25 2700 "$PY" scripts/hw/piper_offline_check.py \
                             --task "$task" --checkpoint "$ck" --out "$out" ;;
                relight) bounded "relight_${v}_$name" "$out" 0.25 2700 "$PY" scripts/hw/piper_relight_check.py \
                             --checkpoint "$ck" --eval-task "$task" --out "$out" ;;
                start) bounded "start_${v}_$name" "$out" 0.25 2700 "$PY" scripts/hw/piper_start_check.py \
                           --checkpoint "$ck" --task "$task" --out "$out" ;;
            esac
        done
    done
    [ $STOPPED = 1 ] && return 3
    bounded "pair_$v" "$dir/release_check/pair.json" 0.5 7200 "$PY" scripts/hw/piper_release_check.py pair \
        --stage2 "$ck" --out "$dir/release_check/pair.json"
    [ $STOPPED = 1 ] && return 3
    bounded "pair_e99_$v" "$dir/release_check/pair_vs_e99.json" 0.5 7200 "$PY" scripts/hw/piper_release_check.py pair \
        --stage1 "$E99_CK" --stage2 "$ck" --comparison "than e99" --out "$dir/release_check/pair_vs_e99.json"
}

# outputs_missing VARIANT: the outputs a completed variant has, missing ones listed.
outputs_missing() {
    local dir f missing=""
    dir=$(run_dir "$1")
    for f in checkpoints/stage2.pt offline_check_sausage.json relight_check_sausage.json start_check_sausage.json \
             offline_check_grape.json relight_check_grape.json start_check_grape.json offline_check_carrot.json \
             relight_check_carrot.json release_check/pair.json release_check/pair_vs_e99.json; do
        [ -e "$dir/$f" ] || missing="$missing $f"
    done
    echo "$missing"
}

note "QUEUE START piper_variants deadline $DEADLINE at $(git rev-parse --short HEAD)$(git diff --quiet HEAD && echo '' || echo ' (DIRTY)') free $(free_gb /home/oguzhan) GB"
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

for v in "${VARIANTS[@]}"; do
    train_variant "$v"; checks_variant "$v"
done

# One retry per failed training (same admission, so it never displaces a variant), then any failed check once more.
if [ $STOPPED = 0 ] && [ -n "$FAILED" ]; then
    first_pass="$FAILED"; FAILED=""
    for v in "${VARIANTS[@]}"; do
        case " $first_pass " in *" train_$v "*)
            if admit "$v"; then note "retry train_$v"; train_variant "$v"; checks_variant "$v"
            else unset "STATUS[$v]"; FAILED="$FAILED train_$v"; note "no retry of train_$v: it does not fit"; fi ;;
        esac
    done
    for v in "${VARIANTS[@]}"; do
        case " $first_pass " in *"_${v}_"*|*" pair_$v "*|*" pair_e99_$v "*) checks_variant "$v" ;; esac
    done
fi

incomplete=""
for v in "${VARIANTS[@]}"; do
    if [ -n "${STATUS[$v]:-}" ]; then
        note "STATUS $v: ${STATUS[$v]}"
        continue
    fi
    missing=$(outputs_missing "$v")
    if [ -z "$missing" ]; then
        note "STATUS $v: completed ($(run_dir "$v"))"
    else
        note "STATUS $v: failed (missing:$missing)"
        incomplete="$incomplete $v"
    fi
done
if [ $STOPPED = 1 ]; then note "QUEUE STOPPED (deadline)${FAILED:+ with failures:$FAILED}"; [ -z "$FAILED" ]; exit $?; fi
if [ -n "$FAILED" ] || [ -n "$incomplete" ]; then note "QUEUE DONE FAILED:${FAILED:-}${incomplete:+ incomplete:$incomplete}"; exit 1; fi
note "QUEUE DONE ok"
