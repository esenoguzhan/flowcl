# Shared helpers of the GPU-window queues (scripts/queue_window.sh, queue_piper_sausage.sh, queue_e3.sh). Sourced, not run.
#
# A window has one absolute deadline (ISO 8601 with offset, e.g. 2026-12-07T13:00:00+01:00) by which the GPU must be idle:
#   * a step starts only if now + its estimate + START_MARGIN_S <= deadline (else the queue stops: "QUEUE STOPPED (deadline)");
#   * a running worker is started directly (no uv wrapper) under timeout, so it is signalled itself at deadline - STOP_MARGIN_S;
#     a run cut there is moved aside at the next launch and redone.
# One exclusive GPU lock (flock on results/gpu_window/gpu.lock) is held by whoever uses the GPU: the window (its child queues
# inherit it and set GPU_LOCK_HELD=1), a standalone queue, the E3 smoke, the policy server. The kernel releases it on exit.
# Testing: QUEUE_DRY_RUN=1 (commands logged, a step's done file created on success), QUEUE_FAIL_STEP=<name> (fails every
# time), QUEUE_FAIL_ONCE=<name> (fails the first time in a launch, then succeeds, as a retry would),
# QUEUE_NOW=<epoch seconds> (a fixed clock), QUEUE_LOG_ROOT.

START_MARGIN_S=900
STOP_MARGIN_S=600

now_s() { if [ -n "${QUEUE_NOW:-}" ]; then echo "$QUEUE_NOW"; else date +%s; fi; }

# deadline_init ISO: sets DEADLINE_S; fails on a bad or past deadline.
deadline_init() {
    DEADLINE_S=$(date -d "$1" +%s 2>/dev/null) || { echo "bad deadline '$1'" >&2; return 2; }
    if [ "$DEADLINE_S" -le "$(now_s)" ]; then echo "the deadline $1 has passed" >&2; return 2; fi
}

# fits HOURS: a step of this estimate can start now.
fits() {
    local est_s
    est_s=$(awk -v h="$1" 'BEGIN { printf "%d", h * 3600 }')
    [ $(( $(now_s) + est_s + START_MARGIN_S )) -le "$DEADLINE_S" ]
}

# budget_s CAP_S: the worker's timeout, the smaller of its cap and the time to deadline - STOP_MARGIN_S (>= 1).
budget_s() {
    local left=$(( DEADLINE_S - STOP_MARGIN_S - $(now_s) ))
    [ "$left" -lt "$1" ] || left=$1
    [ "$left" -ge 1 ] || left=1
    echo "$left"
}

# gpu_lock: take the exclusive GPU lock on fd 9 unless a parent holds it.
gpu_lock() {
    [ "${GPU_LOCK_HELD:-0}" = "1" ] && return 0
    local f=${GPU_LOCK_FILE:-results/gpu_window/gpu.lock}
    mkdir -p "$(dirname "$f")"
    exec 9>"$f"
    flock -n 9 || { echo "the GPU lock is held ($f): another window, smoke or policy server" >&2; return 1; }
    export GPU_LOCK_HELD=1
}

# free_gb DIR
free_gb() { df -BG --output=avail "$1" | tail -1 | tr -dc '0-9'; }

# gpu_idle: no compute process on the GPU.
gpu_idle() {
    [ "${QUEUE_DRY_RUN:-0}" = "1" ] && return 0
    local pids
    pids=$(timeout 30 nvidia-smi --query-compute-apps=pid --format=csv,noheader) || return 1
    [ -z "$pids" ]
}

# move_aside DIR DEST_DIR: a partial run directory (no result.json, or no final checkpoint) is kept, out of the way.
move_aside() {
    local dir=$1 dest=$2
    [ -e "$dir" ] || return 0
    mkdir -p "$dest"
    local target
    target="$dest/$(basename "$dir").$(date +%Y%m%d_%H%M%S)"
    mv "$dir" "$target" && note "MOVED partial $dir -> $target"
}

# bounded NAME DONE_FILE EST_HOURS CAP_S CMD...: skip when DONE_FILE exists; stop the queue (rc 3, STOPPED=1) when the
# estimate does not fit before the deadline; else run CMD under the deadline's timeout. rc 124 = cut at the deadline.
bounded() {
    local name=$1 done_file=$2 est=$3 cap=$4; shift 4
    if [ -e "$done_file" ]; then note "SKIP $name (done: $done_file)"; return 0; fi
    if ! fits "$est"; then
        note "STOP before $name: ${est} h does not fit before the deadline"
        STOPPED=1
        return 3
    fi
    local limit
    limit=$(budget_s "$cap")
    note "START $name (timeout ${limit} s): $*"
    local rc
    if [ "${QUEUE_DRY_RUN:-0}" = "1" ]; then
        echo "$*" > "$LOGDIR/$name.log"
        if [ "${QUEUE_FAIL_STEP:-}" = "$name" ] || { [ "${QUEUE_FAIL_ONCE:-}" = "$name" ] && [ ! -e "$LOGDIR/.failed_once_$name" ] \
                && touch "$LOGDIR/.failed_once_$name"; }; then rc=1
        else rc=0; mkdir -p "$(dirname "$done_file")"; touch "$done_file"; fi
    else
        timeout --signal=INT --kill-after=120 "$limit" "$@" > "$LOGDIR/$name.log" 2>&1
        rc=$?
        if [ "$rc" -eq 0 ] && [ ! -e "$done_file" ]; then rc=99; fi   # exited 0 but wrote nothing
    fi
    [ "$rc" -eq 124 ] && note "CUT $name at the deadline"
    note "END $name rc=$rc"
    [ "$rc" -eq 0 ] || FAILED="$FAILED $name"
    return "$rc"
}

note() { echo "$(date '+%F %T') $*" | tee -a "$QUEUE_LOG"; }
