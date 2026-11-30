#!/usr/bin/env bash
# Piper, Mon 30 Nov 2026: the carrot task (~/piper_datasets/carrot_pot, registry carrot_pot_trim2_ho10_336, 103 trained,
# 10 held out, episode 83 left out), trained two ways with the shift8 recipe (daylight 0.3, shadows 0.5 with the table2
# maps at share 0.5, 8 px shift, AMP), both at STEPS = round(45,000 x 23,111 / 28,710, -2) = 36,200 (shift8's ~100 passes):
#   1. the F1 grape model (plus45_shift8, held-out variant) continued on carrot under GPM e99: run_continual with the
#      grape checkpoint adopted as stage 0 (--init-stage0-checkpoint; GPM memory on grape's 114 training demos), carrot as
#      stage 1, the grape probe loss every 1000 steps; then grape (offline, relight, start with --task) and carrot
#      (offline, relight) checks on stage1.pt;
#   2. carrot alone (gate0), with its offline and relight checks.
# A step whose output exists is skipped, so a relaunch resumes. A failed training is retried once at the end, its run
# directory first moved aside (*.failedN, kept). Each training needs MIN_FREE_GB on /home. The checks of a training run
# only once its checkpoint exists. Last: scripts/hw/piper_cl_summary.py writes the offline comparison.
# About 6.6 h + 5.6 h + checks. Do not serve a policy on this GPU while it trains (Xid 8 risk).
#
# Launch:  DBUS_SESSION_BUS_ADDRESS=unix:path=/nonexistent/bus tmux new-session -d -s piper_carrot \
#            "bash scripts/queue_piper_carrot.sh; exec bash"
# Status:  the last line of results/piper_queue/carrot/queue.log is "QUEUE DONE ok" or "QUEUE DONE FAILED: <steps>".
set -u
cd "$(dirname "$0")/.." || exit 1
LOG=results/piper_queue/carrot
mkdir -p "$LOG"
PY=.venv/bin/python
STEPS=36200
MIN_FREE_GB=10
GRAPE=new_grape_plus_trim2_ho10_336
CARROT=carrot_pot_trim2_ho10_336
SHIFT8=results/piper_weekend/plus45_shift8/single__piper__${GRAPE}__seed0
GPM=results/piper_cl/piper_grape_carrot__gpm_projected_adam_e99__seed0
ALONE=results/piper_carrot/shift8/single__piper__${CARROT}__seed0
FLAGS=(--augment-daylight 0.3 --augment-shadow 0.5 --augment-shadow-maps datasets/piper/shadow_maps/table2_train.npz
       --augment-shadow-map-share 0.5 --augment-shift-px 8)
FAILED=()

nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,clocks.sm,clocks.mem,utilization.gpu,memory.used,pstate,clocks_throttle_reasons.active \
  --format=csv -l 60 >> "$LOG/gpu.csv" 2>&1 &
GPU_LOG_PID=$!
trap 'kill "$GPU_LOG_PID" 2>/dev/null' EXIT

say() { echo "[queue] $(date -Is) $*" | tee -a "$LOG/queue.log"; }

step() {  # name done_file timeout cmd...
  local name=$1 done_file=$2 limit=$3; shift 3
  if [ -e "$done_file" ]; then say "skip $name (done: $done_file)"; return 0; fi
  say "start $name (timeout $limit): $*"
  timeout --signal=INT --kill-after=120 "$limit" "$@" > "$LOG/$name.log" 2>&1
  local rc=$?  # captured before $(date) can overwrite $?
  if [ "$rc" -eq 0 ] && [ ! -e "$done_file" ]; then rc=99; fi  # exited 0 but wrote nothing
  say "end $name rc=$rc"
  [ "$rc" -eq 0 ] || FAILED+=("$name")
  return "$rc"
}

disk_ok() {
  local free
  free=$(df --output=avail -BG /home/oguzhan | tail -1 | tr -dc '0-9')
  if [ "$free" -lt "$MIN_FREE_GB" ]; then say "refuse $1: ${free} GB free on /home < ${MIN_FREE_GB}"; FAILED+=("$1"); return 1; fi
}

move_aside() {  # a failed attempt's run directory, kept
  local dir=$1 n=1
  [ -e "$dir" ] || return 0
  while [ -e "$dir.failed$n" ]; do n=$((n + 1)); done
  mv "$dir" "$dir.failed$n" && say "moved $dir aside to $dir.failed$n"
}

train_gpm() {
  disk_ok train_gpm || return 1
  step train_gpm "$GPM/checkpoints/stage1.pt" 12h $PY scripts/run_continual.py --curriculum piper_grape_carrot \
    --method gpm_e99 --embodiment agilex_piper_table2_336 --policy flowpolicy_base_t1300 --seed 0 --amp \
    --steps-per-task "$STEPS" --no-eval --no-t1-check --probe-every 1000 \
    --init-stage0-checkpoint "$SHIFT8/checkpoints/final.pt" "${FLAGS[@]}" --results-root results/piper_cl
}

checks_gpm() {
  local ckpt=$GPM/checkpoints/stage1.pt
  [ -e "$ckpt" ] || return 0
  step offline_gpm_grape "$GPM/offline_check_grape.json" 45m $PY scripts/hw/piper_offline_check.py \
    --task "$GRAPE" --checkpoint "$ckpt" --out "$GPM/offline_check_grape.json"
  step relight_gpm_grape "$GPM/relight_check_grape.json" 45m $PY scripts/hw/piper_relight_check.py \
    --checkpoint "$ckpt" --out "$GPM/relight_check_grape.json"
  step start_gpm_grape "$GPM/start_check_grape.json" 45m $PY scripts/hw/piper_start_check.py \
    --checkpoint "$ckpt" --task "$GRAPE" --out "$GPM/start_check_grape.json"
  step offline_gpm_carrot "$GPM/offline_check_carrot.json" 45m $PY scripts/hw/piper_offline_check.py \
    --task "$CARROT" --checkpoint "$ckpt" --out "$GPM/offline_check_carrot.json"
  step relight_gpm_carrot "$GPM/relight_check_carrot.json" 45m $PY scripts/hw/piper_relight_check.py \
    --checkpoint "$ckpt" --eval-task "$CARROT" --out "$GPM/relight_check_carrot.json"
}

train_alone() {
  disk_ok train_alone || return 1
  step train_alone "$ALONE/checkpoints/final.pt" 10h $PY scripts/gate0.py --tasks "piper/$CARROT" \
    --embodiment agilex_piper_table2_336 --policy flowpolicy_base_t1300 --n-demos 103 --no-eval \
    --train-steps "$STEPS" --amp --seed 0 --checkpoint-every 15000 --results-root results/piper_carrot/shift8 \
    "${FLAGS[@]}"
}

checks_alone() {
  local ckpt=$ALONE/checkpoints/final.pt
  [ -e "$ckpt" ] || return 0
  step offline_alone "$ALONE/offline_check.json" 45m $PY scripts/hw/piper_offline_check.py \
    --task "$CARROT" --checkpoint "$ckpt"
  step relight_alone "$ALONE/relight_check.json" 45m $PY scripts/hw/piper_relight_check.py \
    --checkpoint "$ckpt" --eval-task "$CARROT"
}

say "queue start at $(git rev-parse --short HEAD)$(git diff --quiet HEAD && echo '' || echo ' (DIRTY)')"
train_gpm; checks_gpm
train_alone; checks_alone

# One retry per failed training (its checks follow); a failed check alone is rerun once too.
first_pass=("${FAILED[@]}")
FAILED=()
for name in "${first_pass[@]}"; do
  case "$name" in
    train_gpm) say "retry train_gpm"; [ -e "$GPM/checkpoints/stage1.pt" ] || move_aside "$GPM"; train_gpm; checks_gpm ;;
    train_alone) say "retry train_alone"; [ -e "$ALONE/checkpoints/final.pt" ] || move_aside "$ALONE"; train_alone; checks_alone ;;
  esac
done
recheck_gpm=0; recheck_alone=0
for name in "${first_pass[@]}"; do
  case "$name" in
    *_gpm_*) recheck_gpm=1 ;;
    offline_alone|relight_alone) recheck_alone=1 ;;
  esac
done
[ "$recheck_gpm" -eq 1 ] && checks_gpm
[ "$recheck_alone" -eq 1 ] && checks_alone

$PY scripts/hw/piper_cl_summary.py > "$LOG/summary.log" 2>&1 || say "summary failed (see $LOG/summary.log)"
if [ "${#FAILED[@]}" -gt 0 ]; then
  say "QUEUE DONE FAILED: ${FAILED[*]}"
else
  say "QUEUE DONE ok"
fi
