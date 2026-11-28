#!/usr/bin/env bash
# The Piper weekend queue, Fri 27 to Mon 30 Nov 2026: see scripts/queue_piper_weekend.py and
# flowcl/experiments/piper_weekend.py.
#   tmux new-session -d -s piper_weekend "bash scripts/queue_piper_weekend.sh; exec bash"
cd "$(dirname "$0")/.." || exit 1
exec .venv/bin/python scripts/queue_piper_weekend.py "$@"
