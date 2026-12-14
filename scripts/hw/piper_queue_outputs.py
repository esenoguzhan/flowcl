"""Is a queue's output complete and the one it should be? Used by scripts/queue_piper_baselines.sh (11 Dec 2026) before it
skips a step, so a file cut short by a stall or a reboot is never taken as done.

    run --dir RUN --stage K --task TASK_KEY --steps N [--dry] [--parent CKPT]
                                                                the run's stage-K checkpoint and record
    report FILE                                                 a check's JSON report
    namespace --dir RUN --expect ID                             the run's seed namespace (its pairing)
    ready WINDOW_LOG [--results-root results] [--runs NAME ...] the queue's runs (or the named ones), for the arm

``run``: ``checkpoints/stageK.pt`` loads with :func:`flowcl.train.checkpoint.load_checkpoint` on CPU (format, embodiment,
stats and every weight) and says stage K and TASK_KEY; ``train/stageK_record.json`` (written after the stage's training)
says the same stage, task and N steps. ``--dry`` (the queues' dry runs): the checkpoint is a placeholder holding
``dry-ckpt``; the record is checked as in a real run.

Also in ``run`` (14 Dec 2026): every method artifact the checkpoint names (``method_artifacts``) is there with its
SHA-256, and for replay the buffer is complete (one buffer per task trained so far, each with its file named), as a
resume needs it; not in ``--dry``. ``--parent CKPT``: the run was resumed from exactly that checkpoint (config.yaml's
``provenance.resume.sha256``), checked in ``--dry`` too, so a stage 2 left over from another stage 1 is not taken as done.

Exit status: 0 valid; 10 there but not valid (the reason on stderr); 11 nothing there. Any other status (1, a crash;
2, bad arguments) says nothing about the output: the queue then fails the step and moves nothing aside.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

DRY_CKPT = b"dry-ckpt"
VALID, INVALID, MISSING = 0, 10, 11

GRAPE = "piper/new_grape_plus_trim2_ho10_336"
CARROT = "piper/carrot_pot_trim2_ho10_336"
SAUSAGE = "piper/sausage_pan_lid_trim2_ho10_336"
FORWARD_NAMESPACE = "piper_grape_carrot__seq_ft__seed0"

# The weekend queue's runs (under results/piper_cl): (run, stage, task, steps, seed namespace) and the reports each
# folder must hold once its checks ran. Kept in step with scripts/queue_piper_baselines.sh (tests/test_e3_queue.py).
BASELINE_RUNS = {
    "piper_grape_carrot__seq_ft__seed0": (1, CARROT, 36200, FORWARD_NAMESPACE),
    "piper_grape_carrot_sausage__seq_ft__seed0": (2, SAUSAGE, 72400, FORWARD_NAMESPACE),
    "piper_grape_carrot__lora__seed0": (1, CARROT, 36200, FORWARD_NAMESPACE),
    "piper_grape_sausage__lora__seed0": (1, SAUSAGE, 72400, "piper_grape_sausage__seq_ft__seed0"),
    "piper_grape_carrot_sausage__lora__seed0": (2, SAUSAGE, 72400, FORWARD_NAMESPACE),
    "piper_grape_carrot__replay_p20__seed0": (1, CARROT, 36200, FORWARD_NAMESPACE),
    "piper_grape_carrot_sausage__replay_p20__seed0": (2, SAUSAGE, 72400, FORWARD_NAMESPACE),
}
# A stage-2 run and the run whose stage1.pt it resumed.
BASELINE_PARENTS = {
    "piper_grape_carrot_sausage__seq_ft__seed0": "piper_grape_carrot__seq_ft__seed0",
    "piper_grape_carrot_sausage__lora__seed0": "piper_grape_carrot__lora__seed0",
    "piper_grape_carrot_sausage__replay_p20__seed0": "piper_grape_carrot__replay_p20__seed0",
}
_STAGE1_REPORTS = ["offline_check_grape.json", "offline_check_carrot.json", "relight_check_grape.json",
                   "relight_check_carrot.json", "start_check_grape.json"]
_STAGE2_REPORTS = ["offline_check_grape.json", "offline_check_carrot.json", "offline_check_sausage.json",
                   "relight_check_grape.json", "relight_check_carrot.json", "relight_check_sausage.json",
                   "start_check_grape.json", "start_check_sausage.json", "release_check/pair.json"]
BASELINE_REPORTS = {
    "piper_grape_carrot__seq_ft__seed0": [
        "offline_check_grape.json", "offline_check_carrot.json", "relight_check_grape.json",
        "relight_check_carrot.json", "start_check_grape.json"],
    "piper_grape_carrot_sausage__seq_ft__seed0": [
        "offline_check_grape.json", "offline_check_carrot.json", "offline_check_sausage.json",
        "relight_check_grape.json", "relight_check_carrot.json", "relight_check_sausage.json",
        "start_check_grape.json", "start_check_sausage.json", "release_check/pair.json"],
    "piper_grape_carrot__lora__seed0": [
        "offline_check_carrot.json", "relight_check_carrot.json", "start_check_carrot.json",
        "offline_check_grape.json", "relight_check_grape.json", "start_check_grape.json"],
    "piper_grape_sausage__lora__seed0": ["offline_check_sausage.json", "relight_check_sausage.json",
                                         "start_check_sausage.json"],
    "piper_grape_carrot_sausage__lora__seed0": [
        "offline_check_grape.json", "offline_check_carrot.json", "offline_check_sausage.json",
        "relight_check_grape.json", "relight_check_carrot.json", "relight_check_sausage.json",
        "start_check_grape.json", "start_check_sausage.json", "release_check/pair.json"],
    "piper_grape_carrot__replay_p20__seed0": _STAGE1_REPORTS,
    "piper_grape_carrot_sausage__replay_p20__seed0": _STAGE2_REPORTS,
}


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def check_artifacts(run: Path, extra: dict, stage: int, task: str) -> tuple[int, str]:
    """The method artifacts a stage checkpoint names are there with their SHA-256; for replay, the buffer is complete."""
    named = {}
    for art in extra.get("method_artifacts") or []:
        path = run / art["path"]
        if not path.is_file():
            return INVALID, f"{run.name}: no method artifact {art['path']}"
        if sha256_of(path) != art["sha256"]:
            return INVALID, f"{run.name}: {art['path']} does not match its recorded SHA-256"
        named[art["path"]] = art["sha256"]
    if extra.get("method_registry_name") == "replay":
        buffer = (extra.get("method_state") or {}).get("buffer") or {}
        by_idx = {int(info["task_idx"]): key for key, info in buffer.items()}
        if sorted(by_idx) != list(range(stage + 1)) or len(by_idx) != len(buffer):
            return INVALID, f"{run.name}: replay buffers tasks {sorted(by_idx)}, not 0..{stage}"
        if by_idx[stage] != task:
            return INVALID, f"{run.name}: replay's stage-{stage} buffer is {by_idx[stage]}, not {task}"
        missing = [f"method/replay_task{k}.pt" for k in range(stage + 1) if f"method/replay_task{k}.pt" not in named]
        if missing:
            return INVALID, f"{run.name}: the checkpoint names no {missing}"
    return VALID, f"{run.name}: {len(named)} method artifacts"


def check_parent(run: Path, parent: Path) -> tuple[int, str]:
    """The run was resumed from exactly ``parent`` (config.yaml's provenance.resume.sha256)."""
    import yaml

    conf = run / "config.yaml"
    if not conf.is_file():
        return INVALID, f"no {conf}"
    if not Path(parent).is_file():
        return INVALID, f"{run.name}: its parent {parent} is not there"
    got = (((yaml.safe_load(conf.read_text()) or {}).get("provenance") or {}).get("resume") or {}).get("sha256")
    want = sha256_of(Path(parent))
    if got != want:
        return INVALID, f"{run.name} was resumed from {got}, not {parent} ({want})"
    return VALID, f"{run.name}: resumed from {parent}"


def check_run(run: Path, stage: int, task: str, steps: int, dry: bool = False,
              parent: Path | None = None) -> tuple[int, str]:
    ck, record = run / "checkpoints" / f"stage{stage}.pt", run / "train" / f"stage{stage}_record.json"
    if not ck.exists() and not record.exists():
        return MISSING, f"no stage{stage}.pt and no stage{stage}_record.json in {run}"
    if not ck.is_file():
        return INVALID, f"no {ck}"
    if dry:
        if ck.read_bytes() != DRY_CKPT:
            return INVALID, f"{ck} is not a complete dry placeholder"
    else:
        from flowcl.train.checkpoint import load_checkpoint   # outside the try: a broken environment is a crash (1)
        try:
            payload = load_checkpoint(ck, device="cpu").payload
        except Exception as e:  # noqa: BLE001 - any failure to load is a broken checkpoint
            return INVALID, f"{ck} does not load: {type(e).__name__}: {e}"
        if payload.get("stage") != stage or payload.get("task_key") != task:
            return INVALID, f"{ck} is stage {payload.get('stage')} of {payload.get('task_key')}, not {stage} of {task}"
        status, why = check_artifacts(run, payload.get("extra") or {}, stage, task)
        if status != VALID:
            return status, why
    try:
        rec = json.loads(record.read_text())
    except (OSError, ValueError) as e:
        return INVALID, f"{record} is unreadable: {type(e).__name__}"
    got = (rec.get("stage"), rec.get("task_key"), rec.get("steps"))
    if got != (stage, task, steps):
        return INVALID, f"{record} says stage, task, steps = {got}, expected {(stage, task, steps)}"
    if parent is not None:
        status, why = check_parent(run, parent)
        if status != VALID:
            return status, why
    return VALID, f"{run.name} stage {stage}: {task}, {steps} steps"


def check_report(path: Path) -> tuple[int, str]:
    if not path.exists():
        return MISSING, f"no {path}"
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        return INVALID, f"{path} is not JSON: {type(e).__name__}"
    if not data:
        return INVALID, f"{path} is empty"
    return VALID, str(path)


def check_namespace(run: Path, expect: str) -> tuple[int, str]:
    conf = run / "config.yaml"
    if not conf.exists():
        return MISSING, f"no {conf}"
    import yaml
    got = (yaml.safe_load(conf.read_text()) or {}).get("seed_namespace_run_id")
    if got != expect:
        return INVALID, f"{run.name}'s seed namespace is {got!r}, not {expect!r}"
    return VALID, f"{run.name}: {got}"


def ready(window_log: Path, results: Path, runs: list[str] | None = None) -> list[str]:
    """Problems that keep the queue's models off the arm (empty = ready).

    ``runs`` (14 Dec 2026): only those runs, and the queue may also have stopped at the deadline without a failure
    (e.g. replay refused after LoRA); otherwise every run and "QUEUE DONE ok".
    """
    unknown = sorted(set(runs or []) - set(BASELINE_RUNS))
    if unknown:
        return [f"unknown runs {unknown}"]
    problems = []
    done = [line for line in window_log.read_text().splitlines() if "WINDOW DONE" in line]
    if not done:
        problems.append("no WINDOW DONE line")
    elif "gpu_idle=yes" not in done[-1]:
        problems.append(f"window: {done[-1].split('WINDOW DONE')[1].strip()}")
    queues = sorted((results / "piper_queue" / "baselines").glob("queue_*/queue.log"))
    qlog = next((q for q in reversed(queues) if "(preflight only)" not in q.read_text()), None)
    if qlog is None:
        problems.append("no baselines queue log")
    else:
        last = qlog.read_text().rstrip().splitlines()[-1]
        stopped_clean = "QUEUE STOPPED (deadline)" in last and "with failures" not in last
        if "QUEUE DONE ok" not in last and not (runs and stopped_clean):
            problems.append(f"queue: {last} ({qlog})")
    for name in runs or BASELINE_RUNS:
        stage, task, steps, namespace = BASELINE_RUNS[name]
        run = results / "piper_cl" / name
        parent = (results / "piper_cl" / BASELINE_PARENTS[name] / "checkpoints" / "stage1.pt"
                  if name in BASELINE_PARENTS else None)
        for status, why in (check_run(run, stage, task, steps, parent=parent), check_namespace(run, namespace),
                            *(check_report(run / r) for r in BASELINE_REPORTS[name])):
            if status != VALID:
                problems.append(why)
    return problems


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--dir", type=Path, required=True)
    r.add_argument("--stage", type=int, required=True)
    r.add_argument("--task", required=True)
    r.add_argument("--steps", type=int, required=True)
    r.add_argument("--dry", action="store_true")
    r.add_argument("--parent", type=Path, default=None)
    rep = sub.add_parser("report")
    rep.add_argument("file", type=Path)
    ns = sub.add_parser("namespace")
    ns.add_argument("--dir", type=Path, required=True)
    ns.add_argument("--expect", required=True)
    rd = sub.add_parser("ready")
    rd.add_argument("window_log", type=Path)
    rd.add_argument("--results-root", type=Path, default=Path("results"))
    rd.add_argument("--runs", nargs="+", default=None)
    args = p.parse_args()
    if args.cmd == "ready":
        problems = ready(args.window_log, args.results_root, args.runs)
        if problems:
            print("NOT READY:")
            for problem in problems:
                print("  -", problem)
            return 1
        names = args.runs or list(BASELINE_RUNS)
        print(f"READY: {len(names)} runs load, their records, artifacts, parents, namespaces and reports are as expected:",
              " ".join(names))
        return 0
    if args.cmd == "run":
        status, why = check_run(args.dir, args.stage, args.task, args.steps, args.dry, args.parent)
    elif args.cmd == "report":
        status, why = check_report(args.file)
    else:
        status, why = check_namespace(args.dir, args.expect)
    print(why, file=sys.stderr if status else sys.stdout)
    return status


if __name__ == "__main__":
    sys.exit(main())
