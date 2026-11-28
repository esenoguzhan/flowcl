"""The Piper weekend queue, Fri 27 to Mon 30 Nov 2026 (flowcl/experiments/piper_weekend.py has the runs, the
scheduling and the final-recipe rule; plan: new_grape with the 27 Nov targeted demos and the levers tested before
the arm session of Mon 30 Nov 13:00).

    tmux new-session -d -s piper_weekend "bash scripts/queue_piper_weekend.sh; exec bash"
    .venv/bin/python scripts/queue_piper_weekend.py --dry-run [--start 2026-11-27T21:00:00+01:00]
        [--cutoff ...] [--inject-fail relight_plus45_dino4:1 ...]

Status: the last line of results/piper_queue/weekend/queue.log is "QUEUE DONE ok" or "QUEUE DONE FAILED: <jobs>";
the final recipe and its inputs are in results/piper_weekend/final_choice.json.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flowcl.experiments import piper_weekend as W  # noqa: E402

CUTOFF = "2026-11-30T12:30:00+01:00"  # 30 min before the arm session, to load its server
LOG_DIR = Path("results/piper_queue/weekend")
TIMING = LOG_DIR / "smoke_timing.json"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cutoff", default=CUTOFF, help="no job may end after this (ISO time)")
    p.add_argument("--dry-run", action="store_true", help="simulate: a clock that advances by each estimate")
    p.add_argument("--start", default=None, help="the dry run's start time (default: now)")
    p.add_argument("--inject-fail", action="append", default=[], metavar="JOB[:ATTEMPT]",
                   help="dry run: this job fails on this attempt (default 1)")
    args = p.parse_args()

    repo = Path(__file__).resolve().parents[1]
    cutoff = dt.datetime.fromisoformat(args.cutoff).timestamp()
    timing = dict(W.DEFAULT_S_PER_STEP)
    if (repo / TIMING).is_file():
        timing.update(json.loads((repo / TIMING).read_text())["s_per_step"])

    if args.dry_run:
        start = dt.datetime.fromisoformat(args.start).timestamp() if args.start else dt.datetime.now().timestamp()
        clock = W.SimClock(start)
        fail: dict[str, set[int]] = {}
        for spec in args.inject_fail:
            name, _, attempt = spec.partition(":")
            fail.setdefault(name, set()).add(int(attempt or 1))
        runner = W.sim_runner(clock, fail)

        def log(msg: str) -> None:
            print(f"[dry] {dt.datetime.fromtimestamp(clock.now()).isoformat(timespec='minutes')} {msg}", flush=True)

        q = W.Queue(cutoff=cutoff, clock=clock, runner=runner, log=log)
        report = W.weekend(q, timing, choose=W.choose_from_disk)  # reads the checks on disk; writes nothing
        failed = q.failed()
        log("QUEUE DONE " + ("ok" if not failed else "FAILED: " + " ".join(failed)))
        return

    import os
    os.chdir(repo)
    log_dir = repo / LOG_DIR
    log_dir.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        line = f"[queue] {dt.datetime.now().isoformat(timespec='seconds')} {msg}"
        print(line, flush=True)
        with open(log_dir / "queue.log", "a") as f:
            f.write(line + "\n")

    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip())
    log(f"git {sha}{' DIRTY' if dirty else ''}; cutoff {args.cutoff}; s/step {timing}")
    gpu = subprocess.Popen(
        ["nvidia-smi", "--query-gpu=timestamp,temperature.gpu,power.draw,clocks.sm,clocks.mem,utilization.gpu,"
         "memory.used,pstate,clocks_throttle_reasons.active", "--format=csv", "-l", "60"],
        stdout=open(log_dir / "gpu.csv", "a"), stderr=subprocess.STDOUT)
    try:
        from flowcl.data.piper_adapter import verify_cache
        from flowcl.data.piper_tasks import cache_path, get_task
        for t in (W.HO_TASK, W.ALL_TASK, "new_grape_trim2_ho10_336"):
            verify_cache(cache_path(t), get_task(t))
            log(f"cache {t} ok")
        maps = repo / W.MAPS
        if not maps.is_file():
            log(f"missing {W.MAPS}")
            sys.exit(1)

        def choose() -> dict:
            return W.choose_from_disk(W.ROOT, W.B_RUN)

        def write_choice(report: dict) -> None:
            W.ROOT.mkdir(parents=True, exist_ok=True)
            (W.ROOT / "final_choice.json").write_text(json.dumps(report, indent=1) + "\n")

        q = W.Queue(cutoff=cutoff, clock=W.Clock(), runner=W.subprocess_runner(log_dir, log=log), log=log,
                    free_gb=W.free_gb)
        W.weekend(q, timing, choose=choose, write_choice=write_choice)
        for name in (*W.HELD_OUT_RUNS, "plus_all"):
            for check in ("offline", "relight", "start"):
                job = f"{check}_{name}"
                logs = [f for f in (log_dir / f"{job}.log", *log_dir.glob(f"{job}.attempt*.log")) if f.is_file()]
                f = max(logs, key=lambda p: p.stat().st_mtime) if logs else None  # the latest attempt's
                if f is not None:
                    for line in f.read_text().splitlines():
                        if any(s in line for s in ("[offline_check] held_out", "[relight] clean", "[relight] front",
                                                   "[start_check] sun", "[start_check] transition",
                                                   "[start_check] demo_light")):
                            log(f"{name} {line}")
        failed = q.failed()
        log("QUEUE DONE " + ("ok" if not failed else "FAILED: " + " ".join(failed)))
    finally:
        gpu.terminate()


if __name__ == "__main__":
    main()
