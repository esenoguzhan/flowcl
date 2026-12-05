#!/usr/bin/env bash
# Relaunch an interrupted GPU window after a reboot (crontab: @reboot sleep 120 && bash ~/flowcl/scripts/queue_relaunch.sh).
# Only when results/gpu_window/ACTIVE exists (a window was running), its deadline is still ahead, and it has been relaunched
# fewer than MAX times; then the same window (same deadline, same flags: --no-e3, --piper-queue) starts in tmux, takes the GPU lock itself, moves
# any partial run aside, and skips every finished step. Logs to results/gpu_window/relaunch.log.
set -u
MAX=2
cd "$(dirname "$0")/.." || exit 1
WIN=${QUEUE_WIN_DIR:-results/gpu_window}
LOG=$WIN/relaunch.log
mkdir -p "$WIN"
say() { echo "$(date -Is) $*" >> "$LOG"; }
[ -f "$WIN/ACTIVE" ] || { say "no ACTIVE window: nothing to relaunch"; exit 0; }
deadline=$(sed -n 's/^deadline=//p' "$WIN/ACTIVE")
no_e3=$(sed -n 's/^no_e3=//p' "$WIN/ACTIVE")
piper=$(sed -n 's/^piper=//p' "$WIN/ACTIVE")
n=$(sed -n 's/^relaunch=//p' "$WIN/ACTIVE")
dl_s=$(date -d "$deadline" +%s 2>/dev/null) || { say "bad deadline '$deadline'"; exit 1; }
if [ "$dl_s" -le "$(date +%s)" ]; then say "deadline $deadline passed: not relaunched"; rm -f "$WIN/ACTIVE"; exit 0; fi
if [ "${n:-0}" -ge "$MAX" ]; then say "already relaunched $n times: not again"; exit 0; fi
flags=(--deadline "$deadline" --relaunch $(( ${n:-0} + 1 )))
[ "$no_e3" = 1 ] && flags+=(--no-e3)
[ -n "$piper" ] && flags+=(--piper-queue "$piper")
session="gpu_window_$(date +%m%d_%H%M)_r$(( ${n:-0} + 1 ))"
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"
tmux new-session -d -s "$session" "bash scripts/queue_window.sh ${flags[*]}; exec bash" \
    && say "relaunched as tmux $session: ${flags[*]}" || say "tmux failed"
