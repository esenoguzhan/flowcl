#!/usr/bin/env bash
# Piper, the forward three-task design's two baselines over the weekend of 11-14 Dec 2026, for the arm on Mon 14 Dec:
#   * seq_ft, the unprotected control of GPM e999's forward run (grape -> carrot -> sausage), on e999's exact path: the
#     two-task run piper_grape_carrot from the adopted F1 grape model, then a resume onto piper_grape_carrot_sausage at
#     stage 2. It inherits the seed namespace piper_grape_carrot__seq_ft__seed0, so its batches, flow times and noise
#     are e999's. It is a whole-method control: GPM also freezes what seq_ft trains.
#   * LoRA on the same three-task path (configs/method/lora.yaml, rank 16, lr 3e-5; the registered LIBERO selection;
#     sequential merged LoRA): the two-task run piper_grape_carrot from the adopted grape model (lora_carrot: the frozen
#     grape model with carrot's adapters trained and merged), then a resume onto piper_grape_carrot_sausage at stage 2
#     (lora_b: fresh adapters for sausage on that model, merged). One model after the three tasks, as e999 and seq_ft
#     (added 14 Dec: the user wants LoRA over the three tasks, not only per task). Same namespace as e999.
#   * per-task LoRA for sausage: the two-task run piper_grape_sausage from the grape model (namespace
#     piper_grape_sausage__seq_ft__seed0), one task's model of a per-task adapter deployment.
#   * replay at LIBERO's 20 % share (configs/method/replay_p20.yaml; added 14 Dec, the replay reference, not exemplar-free):
#     replay_a, piper_grape_carrot from the adopted grape model (grape's first 23 demos buffered at the adoption), then
#     replay_b, a resume onto piper_grape_carrot_sausage at stage 2 (grape's 23 and carrot's 21 demos replayed). Same
#     namespace as e999; replay's batches come from its own generators after stage 0.
# Every run adopts the F1 grape model as stage 0 (pinned by SHA-256) with its frozen stats, at e999's recipe and
# budgets (carrot 36,200 steps, sausage 72,400). Steps, in order:
#   1. the stats gate: scripts/hw/piper_stats_fit.py --verify must find a passing report for exactly the grape final.pt,
#      carrot and sausage (else the check reruns; a failure skips every run);
#   2. seqft_a, its stage-1 checks (e99's stage-1 set: offline and relight on grape and carrot, grape's start), seqft_b,
#      its stage-2 checks (e999's set: offline and relight on all three, start on grape and sausage, the release pair
#      check stage1 -> stage2 "after sausage");
#   3. lora_carrot, its checks (carrot's, then grape's: offline, relight, start), lora_b, its stage-2 checks (e999's set,
#      the release pair lora_carrot -> lora_b); 4. lora_sausage and its checks on sausage; 5. replay_a, its stage-1
#      checks (seqft_a's set), replay_b, its stage-2 checks (seqft_b's set, the release pair replay_a -> replay_b).
# A run is admitted only if its training plus its checks fit before the deadline (seqft_a: both halves).
# Validated completion: a step is skipped only if scripts/hw/piper_queue_outputs.py accepts its output: the stage
# checkpoint loads (load_checkpoint on CPU) as the right stage and task, every method artifact it names is there with its
# SHA-256 (replay: one buffer per task trained so far), train/stageK_record.json gives that stage, task and step count,
# and a stage-2 run was resumed from its parent's current stage1.pt (config.yaml's provenance); a report must parse as
# non-empty JSON. An invalid output (a write cut short by a stall or a
# reboot) is moved aside (a run directory to <results>/piper_cl/interrupted/, a report to <file>.invalid.<time>) and its
# step reruns. After each run its seed namespace is checked (pairing_<step>). A failed step is retried once at the end if
# it still fits. The deadline and the GPU lock are scripts/lib_window.sh's. Do not serve a policy on this GPU while it
# trains (Xid 8 risk): serve_piper.py takes the lock.
#
# Usage:   bash scripts/queue_piper_baselines.sh --deadline 2026-12-14T13:00:00+01:00 [--preflight-only]
#          (in a window: bash scripts/queue_window.sh --deadline ... --no-e3 --piper-queue baselines)
# Status:  the last line of results/piper_queue/baselines/<launch>/queue.log is "QUEUE DONE ok", "QUEUE STOPPED
#          (deadline)" or "QUEUE DONE FAILED: <steps>" (exit 0, 0, 1). Ready for the arm:
#          .venv/bin/python scripts/hw/piper_queue_outputs.py ready <window.log>
# Testing: as lib_window.sh (QUEUE_DRY_RUN=1, QUEUE_FAIL_STEP, QUEUE_FAIL_ONCE, QUEUE_NOW). In a dry run a training step
#          writes the files run_continual would (a "dry-ckpt" placeholder checkpoint, the stage record, config.yaml's
#          namespace, a stage 2's parent SHA-256) and a check writes a placeholder report; QUEUE_DRY_TRUNCATE=<step>
#          leaves that step's checkpoint cut short, QUEUE_DRY_BAD_NAMESPACE=<step> writes another namespace,
#          QUEUE_DRY_BAD_PARENT=<step> another parent. Dry runs write placeholder checkpoints:
#          run them only with QUEUE_RESULTS_ROOT elsewhere.
set -u
USAGE="usage: queue_piper_baselines.sh --deadline ISO [--preflight-only]"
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
LOGDIR="${QUEUE_LOG_ROOT:-$RES/piper_queue/baselines}/queue_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOGDIR"
QUEUE_LOG="$LOGDIR/queue.log"
FAILED=""; STOPPED=0
DRY=${QUEUE_DRY_RUN:-0}
PY="$(pwd)/.venv/bin/python"
OUTPUTS=(scripts/hw/piper_queue_outputs.py)
STAGE=36200
MIN_FREE_GB=15                 # the window refuses below 20 GB; seq_ft and LoRA write about 9 GB, replay about 23 GB
GRAPE=new_grape_plus_trim2_ho10_336
CARROT=carrot_pot_trim2_ho10_336
SAUSAGE=sausage_pan_lid_trim2_ho10_336
GRAPE_CK=$RES/piper_weekend/plus45_shift8/single__piper__${GRAPE}__seed0/checkpoints/final.pt
GRAPE_SHA=8d57cfa56a38ae463c13d48a3aeee58f9696172d3aca2defa466a24a87fd1836
STATS=$RES/piper_baselines/stats_fit_fwd3.json     # carrot and sausage under the grape model's stats
CL=$RES/piper_cl
SEQ_A=$CL/piper_grape_carrot__seq_ft__seed0
SEQ_B=$CL/piper_grape_carrot_sausage__seq_ft__seed0
LORA_C=$CL/piper_grape_carrot__lora__seed0
LORA_S=$CL/piper_grape_sausage__lora__seed0
LORA_B=$CL/piper_grape_carrot_sausage__lora__seed0
REPLAY_A=$CL/piper_grape_carrot__replay_p20__seed0
REPLAY_B=$CL/piper_grape_carrot_sausage__replay_p20__seed0
FWD_NS=piper_grape_carrot__seq_ft__seed0
SAUS_NS=piper_grape_sausage__seq_ft__seed0
# Seconds per training step (the smoke's measured times x 1.2) and the checks' hours.
# Smoke 11 Dec, 300-step stages on ThinkStation-2: seq_ft 0.55 s/step, LoRA 0.68 (its adapters add work); the full runs
# took 0.550 and 0.673. Replay smoke 14 Dec: 0.565 (its batches are built in the main process).
SEQFT_S_PER_STEP=0.66
LORA_S_PER_STEP=0.81
SEQFT_A_CHECKS=0.3
SEQFT_B_CHECKS=0.6
LORA_CHECKS=0.3
LORA_B_CHECKS=0.6
REPLAY_S_PER_STEP=0.68         # smoke 14 Dec: 0.565 s/step at stages 1 and 2 (300/600 steps) x 1.2
REPLAY_A_CHECKS=0.3
REPLAY_B_CHECKS=0.6
FLAGS=(--augment-daylight 0.3 --augment-shadow 0.5 --augment-shadow-maps datasets/piper/shadow_maps/table2_train.npz
       --augment-shadow-map-share 0.5 --augment-shift-px 8)
RECIPE=(--embodiment agilex_piper_table2_336 --policy flowpolicy_base_t1300 --seed 0 --amp --steps-per-task "$STAGE"
        --no-eval --no-t1-check --probe-every 1000 "${FLAGS[@]}")

sha_of() { sha256sum "$1" | cut -d' ' -f1; }
hours() { awk "BEGIN { printf \"%.2f\", $* }"; }
est() { hours "$1 * $2 / 3600"; }                    # est STEPS S_PER_STEP

preflight() {
    local ok=1
    if [ "$DRY" != "1" ]; then
        [ -z "$(git status --porcelain)" ] || { echo "dirty tree"; git status --porcelain; ok=0; }
        local t
        for t in $GRAPE $CARROT $SAUSAGE; do
            [ -f "datasets/piper/cache/$t.h5" ] || { echo "no cache for $t"; ok=0; }
        done
        [ "$(free_gb /home/oguzhan)" -ge "$MIN_FREE_GB" ] || { echo "less than $MIN_FREE_GB GB free"; ok=0; }
    fi
    if [ ! -f "$GRAPE_CK" ]; then echo "no grape checkpoint $GRAPE_CK"; ok=0
    elif [ "$DRY" != "1" ] && [ "$(sha_of "$GRAPE_CK")" != "$GRAPE_SHA" ]; then echo "$GRAPE_CK is not the pinned $GRAPE_SHA"; ok=0
    elif [ "$DRY" = "1" ] && [ -n "${QUEUE_GRAPE_SHA:-}" ] && [ "$(sha_of "$GRAPE_CK")" != "$QUEUE_GRAPE_SHA" ]; then
        echo "$GRAPE_CK is not the pinned $QUEUE_GRAPE_SHA"; ok=0
    fi
    [ $ok = 1 ]
}

disk_ok() {
    [ "$DRY" = "1" ] && return 0
    local free
    free=$(free_gb /home/oguzhan)
    if [ "$free" -lt "$MIN_FREE_GB" ]; then note "refuse $1: ${free} GB free < ${MIN_FREE_GB}"; FAILED="$FAILED $1"; return 1; fi
}

# ---- validated outputs -----------------------------------------------------------------------------------------------

# valid_run DIR STAGE TASK STEPS [PARENT]: 0 valid, 10 there but invalid, 11 nothing there (piper_queue_outputs.py run;
# PARENT: the stage1.pt a stage 2 must have been resumed from); any other status is a crash of the check itself, which
# never moves an output aside
valid_run() {
    local dry=() parent=()
    [ "$DRY" = "1" ] && dry=(--dry)
    [ -n "${5:-}" ] && parent=(--parent "$5")
    "$PY" "${OUTPUTS[@]}" run --dir "$1" --stage "$2" --task "piper/$3" --steps "$4" "${dry[@]}" "${parent[@]}" \
        >> "$LOGDIR/validate.log" 2>&1
}

valid_report() { "$PY" "${OUTPUTS[@]}" report "$1" >> "$LOGDIR/validate.log" 2>&1; }

# unique PATH: PATH, or PATH.x... if it exists (two moves within a second)
unique() { local p=$1; while [ -e "$p" ]; do p="$p.x"; done; echo "$p"; }

quarantine_run() {
    local dir=$1 why=$2 target
    target=$(unique "$CL/interrupted/$(basename "$dir").$(date +%Y%m%d_%H%M%S)")
    mkdir -p "$CL/interrupted"
    mv "$dir" "$target" && note "MOVED $why $dir -> $target"
}

quarantine_file() {
    local f=$1 target
    target=$(unique "$f.invalid.$(date +%Y%m%d_%H%M%S)")
    mv "$f" "$target" && note "MOVED invalid $f -> $target"
}

# ---- the stats gate --------------------------------------------------------------------------------------------------

stats_verify() {
    local cmd=("$PY" scripts/hw/piper_stats_fit.py --verify "$STATS" --checkpoint "$GRAPE_CK" --tasks $CARROT $SAUSAGE)
    if [ "$DRY" = "1" ]; then
        echo "${cmd[*]}" >> "$LOGDIR/stats_verify.log"
        [ -f "$STATS" ] && grep -qx "passed $(sha_of "$GRAPE_CK")" "$STATS"
    else
        "${cmd[@]}" >> "$LOGDIR/stats_gate.log" 2>&1
    fi
}

# stats_gate: 0 only with a valid passing report for the grape final.pt; reruns the check otherwise.
stats_gate() {
    if stats_verify; then note "stats gate: a valid pass ($STATS)"; return 0; fi
    [ $STOPPED = 1 ] && return 3
    if ! fits 0.25; then note "STOP before stats_fit: 0.25 h does not fit before the deadline"; STOPPED=1; return 3; fi
    note "START stats_fit (carrot and sausage under the stats of $GRAPE_CK)"
    local rc cmd=("$PY" scripts/hw/piper_stats_fit.py --checkpoint "$GRAPE_CK" --tasks $CARROT $SAUSAGE --out "$STATS")
    if [ "$DRY" = "1" ]; then
        echo "${cmd[*]}" > "$LOGDIR/stats_fit.log"
        mkdir -p "$(dirname "$STATS")"
        if [ "${QUEUE_FAIL_STEP:-}" = "stats_fit" ]; then rc=1; echo "failed $(sha_of "$GRAPE_CK")" > "$STATS"
        else rc=0; echo "passed $(sha_of "$GRAPE_CK")" > "$STATS"; fi
    else
        "${cmd[@]}" > "$LOGDIR/stats_fit.log" 2>&1
        rc=$?
    fi
    note "END stats_fit rc=$rc"
    if stats_verify; then note "stats gate: passed"; return 0; fi
    note "stats gate FAILED: carrot or sausage does not fit the grape model's stats ($STATS); no run is trained"
    FAILED="$FAILED stats_gate"
    return 1
}

# ---- training --------------------------------------------------------------------------------------------------------

# dry_files NAME DIR STAGE TASK STEPS NS PARENT: in a dry run, the files run_continual would write
dry_files() {
    local name=$1 dir=$2 stage=$3 task=$4 steps=$5 ns=$6 parent=$7
    mkdir -p "$dir/checkpoints" "$dir/train"
    if [ "${QUEUE_DRY_TRUNCATE:-}" = "$name" ]; then printf 'dry-' > "$dir/checkpoints/stage$stage.pt"
    else printf 'dry-ckpt' > "$dir/checkpoints/stage$stage.pt"; fi
    printf '{"stage": %d, "task_key": "piper/%s", "steps": %d}\n' "$stage" "$task" "$steps" > "$dir/train/stage${stage}_record.json"
    [ "${QUEUE_DRY_BAD_NAMESPACE:-}" = "$name" ] && ns="another_namespace"
    printf 'seed_namespace_run_id: %s\n' "$ns" > "$dir/config.yaml"
    if [ -n "$parent" ]; then
        local psha
        psha=$(sha_of "$parent")
        [ "${QUEUE_DRY_BAD_PARENT:-}" = "$name" ] && psha=another_parent
        printf 'provenance:\n  resume:\n    sha256: %s\n' "$psha" >> "$dir/config.yaml"
    fi
}

# train NAME DIR STAGE TASK STEPS NS PARENT NEED_H TRAIN_H CMD...: skip a valid run (PARENT: "" or the stage1.pt a
# stage 2 resumes); else admit (NEED_H: training and its checks), move any partial or invalid run aside, train, and
# accept the result only if it validates.
train() {
    local name=$1 dir=$2 stage=$3 task=$4 steps=$5 ns=$6 parent=$7 need=$8 train_h=$9; shift 9
    [ $STOPPED = 1 ] && return 3
    valid_run "$dir" "$stage" "$task" "$steps" "$parent"
    local v=$?
    if [ $v -eq 0 ]; then note "SKIP $name (done and valid: $dir stage$stage)"; return 0; fi
    if [ $v -ne 10 ] && [ $v -ne 11 ]; then
        note "$name: the output check itself failed (status $v, see validate.log); nothing moved, not trained"
        FAILED="$FAILED $name"
        return 1
    fi
    disk_ok "$name" || return 1
    if ! fits "$need"; then
        note "STOP before $name: ${need} h (training and its checks) does not fit before the deadline"
        STOPPED=1
        return 3
    fi
    if [ -e "$dir" ]; then
        if [ $v -eq 10 ]; then quarantine_run "$dir" "invalid (see validate.log)"; else quarantine_run "$dir" partial; fi
    fi
    local cap
    cap=$(awk -v h="$need" 'BEGIN { printf "%d", h * 1.3 * 3600 }')
    note "$name: training $train_h h, $need h with its checks"
    bounded "$name" "$dir/checkpoints/stage$stage.pt" "$train_h" "$cap" "$@"
    local rc=$?
    [ "$DRY" = "1" ] && [ $rc -eq 0 ] && dry_files "$name" "$dir" "$stage" "$task" "$steps" "$ns" "$parent"
    if [ $rc -eq 0 ] && ! valid_run "$dir" "$stage" "$task" "$steps" "$parent"; then
        note "$name exited 0 but its output does not validate (see $LOGDIR/validate.log)"
        FAILED="$FAILED $name"
        return 1
    fi
    return $rc
}

# pairing NAME DIR NS: the run's seed namespace is the one its comparison needs
pairing() {
    if "$PY" "${OUTPUTS[@]}" namespace --dir "$2" --expect "$3" >> "$LOGDIR/validate.log" 2>&1; then
        note "pairing $1: seed namespace $3"
    else
        note "pairing $1 FAILED: $2's seed namespace is not $3 (see validate.log)"
        FAILED="$FAILED pairing_$1"
    fi
}

# ---- checks ----------------------------------------------------------------------------------------------------------

# check KIND NAME TASK CK OUT [STAGE1]: one offline, relight, start or release pair check (pair: STAGE1 -> CK), its
# report validated first
check() {
    local kind=$1 name=$2 task=$3 ck=$4 out=$5 stage1=${6:-}
    [ $STOPPED = 1 ] && return 3
    local rc
    if [ -e "$out" ]; then
        valid_report "$out"
        rc=$?
        if [ $rc -eq 10 ]; then quarantine_file "$out"
        elif [ $rc -ne 0 ]; then
            note "$name: the report check itself failed (status $rc, see validate.log); nothing moved"
            FAILED="$FAILED $name"
            return 1
        fi
    fi
    case $kind in
        offline) bounded "$name" "$out" 0.5 2700 "$PY" scripts/hw/piper_offline_check.py --task "$task" \
                     --checkpoint "$ck" --out "$out" ;;
        relight) bounded "$name" "$out" 0.5 2700 "$PY" scripts/hw/piper_relight_check.py --checkpoint "$ck" \
                     --eval-task "$task" --out "$out" ;;
        start) bounded "$name" "$out" 0.5 2700 "$PY" scripts/hw/piper_start_check.py --checkpoint "$ck" \
                   --task "$task" --out "$out" ;;
        pair) bounded "$name" "$out" 0.5 3600 "$PY" scripts/hw/piper_release_check.py pair --stage1 "$stage1" \
                  --stage2 "$ck" --comparison "after sausage" --out "$out" ;;
    esac
    rc=$?
    [ "$DRY" = "1" ] && [ $rc -eq 0 ] && [ ! -s "$out" ] && echo '{"dry": true}' > "$out"
    if [ $rc -eq 0 ] && ! valid_report "$out"; then
        note "$name exited 0 but $out does not validate"
        FAILED="$FAILED $name"
        return 1
    fi
    [ $STOPPED = 1 ] && return 3
    return $rc
}

checks_seqft_a() {
    local ck=$SEQ_A/checkpoints/stage1.pt name task
    for name in grape:$GRAPE carrot:$CARROT; do
        task=${name#*:}; name=${name%%:*}
        check offline "offline_seqft_s1_$name" "$task" "$ck" "$SEQ_A/offline_check_$name.json"
    done
    for name in grape:$GRAPE carrot:$CARROT; do
        task=${name#*:}; name=${name%%:*}
        check relight "relight_seqft_s1_$name" "$task" "$ck" "$SEQ_A/relight_check_$name.json"
    done
    check start start_seqft_s1_grape "$GRAPE" "$ck" "$SEQ_A/start_check_grape.json"
}

checks_seqft_b() {
    local ck=$SEQ_B/checkpoints/stage2.pt name task
    for name in grape:$GRAPE carrot:$CARROT sausage:$SAUSAGE; do
        task=${name#*:}; name=${name%%:*}
        check offline "offline_seqft_s2_$name" "$task" "$ck" "$SEQ_B/offline_check_$name.json"
    done
    for name in grape:$GRAPE carrot:$CARROT sausage:$SAUSAGE; do
        task=${name#*:}; name=${name%%:*}
        check relight "relight_seqft_s2_$name" "$task" "$ck" "$SEQ_B/relight_check_$name.json"
    done
    for name in grape:$GRAPE sausage:$SAUSAGE; do
        task=${name#*:}; name=${name%%:*}
        check start "start_seqft_s2_$name" "$task" "$ck" "$SEQ_B/start_check_$name.json"
    done
    check pair release_pair_seqft "" "$ck" "$SEQ_B/release_check/pair.json" "$SEQ_A/checkpoints/stage1.pt"
}

checks_lora() {   # checks_lora NAME TASK DIR
    local name=$1 task=$2 dir=$3 kind
    for kind in offline relight start; do
        check $kind "${kind}_lora_$name" "$task" "$dir/checkpoints/stage1.pt" "$dir/${kind}_check_$name.json"
    done
}

# grape on lora_carrot's stage1.pt, as seqft_a's: the three-task LoRA chain's stage 1 (its carrot checks are checks_lora's)
checks_lora_s1_grape() {
    local ck=$LORA_C/checkpoints/stage1.pt kind
    for kind in offline relight start; do
        check $kind "${kind}_lora_s1_grape" "$GRAPE" "$ck" "$LORA_C/${kind}_check_grape.json"
    done
}

checks_lora_b() {
    local ck=$LORA_B/checkpoints/stage2.pt name task
    for name in grape:$GRAPE carrot:$CARROT sausage:$SAUSAGE; do
        task=${name#*:}; name=${name%%:*}
        check offline "offline_lora_s2_$name" "$task" "$ck" "$LORA_B/offline_check_$name.json"
    done
    for name in grape:$GRAPE carrot:$CARROT sausage:$SAUSAGE; do
        task=${name#*:}; name=${name%%:*}
        check relight "relight_lora_s2_$name" "$task" "$ck" "$LORA_B/relight_check_$name.json"
    done
    for name in grape:$GRAPE sausage:$SAUSAGE; do
        task=${name#*:}; name=${name%%:*}
        check start "start_lora_s2_$name" "$task" "$ck" "$LORA_B/start_check_$name.json"
    done
    check pair release_pair_lora "" "$ck" "$LORA_B/release_check/pair.json" "$LORA_C/checkpoints/stage1.pt"
}

checks_replay_a() {
    local ck=$REPLAY_A/checkpoints/stage1.pt name task
    for name in grape:$GRAPE carrot:$CARROT; do
        task=${name#*:}; name=${name%%:*}
        check offline "offline_replay_s1_$name" "$task" "$ck" "$REPLAY_A/offline_check_$name.json"
    done
    for name in grape:$GRAPE carrot:$CARROT; do
        task=${name#*:}; name=${name%%:*}
        check relight "relight_replay_s1_$name" "$task" "$ck" "$REPLAY_A/relight_check_$name.json"
    done
    check start start_replay_s1_grape "$GRAPE" "$ck" "$REPLAY_A/start_check_grape.json"
}

checks_replay_b() {
    local ck=$REPLAY_B/checkpoints/stage2.pt name task
    for name in grape:$GRAPE carrot:$CARROT sausage:$SAUSAGE; do
        task=${name#*:}; name=${name%%:*}
        check offline "offline_replay_s2_$name" "$task" "$ck" "$REPLAY_B/offline_check_$name.json"
    done
    for name in grape:$GRAPE carrot:$CARROT sausage:$SAUSAGE; do
        task=${name#*:}; name=${name%%:*}
        check relight "relight_replay_s2_$name" "$task" "$ck" "$REPLAY_B/relight_check_$name.json"
    done
    for name in grape:$GRAPE sausage:$SAUSAGE; do
        task=${name#*:}; name=${name%%:*}
        check start "start_replay_s2_$name" "$task" "$ck" "$REPLAY_B/start_check_$name.json"
    done
    check pair release_pair_replay "" "$ck" "$REPLAY_B/release_check/pair.json" "$REPLAY_A/checkpoints/stage1.pt"
}

# ---- the chains ------------------------------------------------------------------------------------------------------

seqft_chain() {
    local a b v
    a=$(est $STAGE $SEQFT_S_PER_STEP); b=$(est $((2 * STAGE)) $SEQFT_S_PER_STEP)
    # seqft_b is a resume of seqft_a's stage1.pt: if seqft_a is to be trained again, its old seqft_b goes too, so the
    # stage-1 and stage-2 checks always come from one chain.
    valid_run "$SEQ_A" 1 "$CARROT" "$STAGE"
    v=$?
    if { [ $v -eq 10 ] || [ $v -eq 11 ]; } && [ -e "$SEQ_B" ] && [ $STOPPED = 0 ]; then
        quarantine_run "$SEQ_B" "stale (seqft_a is trained again)"
    fi
    train seqft_a "$SEQ_A" 1 "$CARROT" "$STAGE" "$FWD_NS" "" "$(hours "$a + $SEQFT_A_CHECKS + $b + $SEQFT_B_CHECKS")" "$a" \
        "$PY" scripts/run_continual.py --curriculum piper_grape_carrot --method seq_ft "${RECIPE[@]}" \
        --init-stage0-checkpoint "$GRAPE_CK" --results-root "$CL" || return $?
    pairing seqft_a "$SEQ_A" "$FWD_NS"
    checks_seqft_a || [ $STOPPED = 0 ] || return 3
    local src_sha=""
    [ -e "$SEQ_A/checkpoints/stage1.pt" ] && src_sha=$(sha_of "$SEQ_A/checkpoints/stage1.pt")
    train seqft_b "$SEQ_B" 2 "$SAUSAGE" "$((2 * STAGE))" "$FWD_NS" "$SEQ_A/checkpoints/stage1.pt" "$(hours "$b + $SEQFT_B_CHECKS")" "$b" \
        "$PY" scripts/run_continual.py --curriculum piper_grape_carrot_sausage --method seq_ft "${RECIPE[@]}" \
        --resume-run "$SEQ_A" --start-stage 2 --resume-sha256 "$src_sha" --results-root "$CL" || return $?
    pairing seqft_b "$SEQ_B" "$FWD_NS"
    checks_seqft_b
}

lora_chain() {   # lora_chain NAME TASK DIR CURRICULUM STEPS NS
    local name=$1 task=$2 dir=$3 curriculum=$4 steps=$5 ns=$6 t
    t=$(est "$steps" $LORA_S_PER_STEP)
    train "lora_$name" "$dir" 1 "$task" "$steps" "$ns" "" "$(hours "$t + $LORA_CHECKS")" "$t" \
        "$PY" scripts/run_continual.py --curriculum "$curriculum" --method lora "${RECIPE[@]}" \
        --init-stage0-checkpoint "$GRAPE_CK" --results-root "$CL" || return $?
    pairing "lora_$name" "$dir" "$ns"
    checks_lora "$name" "$task" "$dir"
}

# The three-task LoRA chain: lora_carrot (lora_chain), grape's checks on it, then lora_b resumes its stage1.pt.
lora_fwd_chain() {
    local b v
    b=$(est $((2 * STAGE)) $LORA_S_PER_STEP)
    # As seqft_b: if lora_carrot is to be trained again, its old lora_b goes too (one chain's checkpoints and checks).
    valid_run "$LORA_C" 1 "$CARROT" "$STAGE"
    v=$?
    if { [ $v -eq 10 ] || [ $v -eq 11 ]; } && [ -e "$LORA_B" ] && [ $STOPPED = 0 ]; then
        quarantine_run "$LORA_B" "stale (lora_carrot is trained again)"
    fi
    lora_chain carrot "$CARROT" "$LORA_C" piper_grape_carrot "$STAGE" "$FWD_NS"
    [ $STOPPED = 1 ] && return 3
    valid_run "$LORA_C" 1 "$CARROT" "$STAGE" || return 1      # lora_carrot failed (in FAILED): no stage 2 on it
    checks_lora_s1_grape || [ $STOPPED = 0 ] || return 3
    local src_sha
    src_sha=$(sha_of "$LORA_C/checkpoints/stage1.pt")
    train lora_b "$LORA_B" 2 "$SAUSAGE" "$((2 * STAGE))" "$FWD_NS" "$LORA_C/checkpoints/stage1.pt" "$(hours "$b + $LORA_B_CHECKS")" "$b" \
        "$PY" scripts/run_continual.py --curriculum piper_grape_carrot_sausage --method lora "${RECIPE[@]}" \
        --resume-run "$LORA_C" --start-stage 2 --resume-sha256 "$src_sha" --results-root "$CL" || return $?
    pairing lora_b "$LORA_B" "$FWD_NS"
    checks_lora_b
}

# replay at 20 %, as seqft_chain: replay_a from the adopted grape model, admitted only with both halves and their checks,
# then replay_b resumes its stage1.pt (and its buffers, restored by SHA-256) at stage 2.
replay_chain() {
    local a b v
    a=$(est $STAGE $REPLAY_S_PER_STEP); b=$(est $((2 * STAGE)) $REPLAY_S_PER_STEP)
    valid_run "$REPLAY_A" 1 "$CARROT" "$STAGE"
    v=$?
    if { [ $v -eq 10 ] || [ $v -eq 11 ]; } && [ -e "$REPLAY_B" ] && [ $STOPPED = 0 ]; then
        quarantine_run "$REPLAY_B" "stale (replay_a is trained again)"
    fi
    train replay_a "$REPLAY_A" 1 "$CARROT" "$STAGE" "$FWD_NS" "" \
        "$(hours "$a + $REPLAY_A_CHECKS + $b + $REPLAY_B_CHECKS")" "$a" \
        "$PY" scripts/run_continual.py --curriculum piper_grape_carrot --method replay_p20 "${RECIPE[@]}" \
        --init-stage0-checkpoint "$GRAPE_CK" --results-root "$CL" || return $?
    pairing replay_a "$REPLAY_A" "$FWD_NS"
    checks_replay_a || [ $STOPPED = 0 ] || return 3
    local src_sha=""
    [ -e "$REPLAY_A/checkpoints/stage1.pt" ] && src_sha=$(sha_of "$REPLAY_A/checkpoints/stage1.pt")
    train replay_b "$REPLAY_B" 2 "$SAUSAGE" "$((2 * STAGE))" "$FWD_NS" "$REPLAY_A/checkpoints/stage1.pt" \
        "$(hours "$b + $REPLAY_B_CHECKS")" "$b" \
        "$PY" scripts/run_continual.py --curriculum piper_grape_carrot_sausage --method replay_p20 "${RECIPE[@]}" \
        --resume-run "$REPLAY_A" --start-stage 2 --resume-sha256 "$src_sha" --results-root "$CL" || return $?
    pairing replay_b "$REPLAY_B" "$FWD_NS"
    checks_replay_b
}

all_chains() {
    stats_gate || return $?
    seqft_chain
    [ $STOPPED = 1 ] && return 3
    lora_fwd_chain
    [ $STOPPED = 1 ] && return 3
    lora_chain sausage "$SAUSAGE" "$LORA_S" piper_grape_sausage "$((2 * STAGE))" "$SAUS_NS"
    [ $STOPPED = 1 ] && return 3
    replay_chain
}

note "QUEUE START piper_baselines deadline $DEADLINE at $(git rev-parse --short HEAD)$(git diff --quiet HEAD && echo '' || echo ' (DIRTY)') free $(free_gb /home/oguzhan) GB"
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

all_chains

# One retry of every chain if anything failed and it still fits: valid outputs are skipped, invalid ones moved aside.
if [ $STOPPED = 0 ] && [ -n "$FAILED" ]; then
    first_pass="$FAILED"; FAILED=""
    note "retry after:$first_pass"
    all_chains
fi
if [ $STOPPED = 1 ]; then note "QUEUE STOPPED (deadline)${FAILED:+ with failures:$FAILED}"; [ -z "$FAILED" ]; exit $?; fi
if [ -n "$FAILED" ]; then note "QUEUE DONE FAILED:$FAILED"; exit 1; fi
note "QUEUE DONE ok"
