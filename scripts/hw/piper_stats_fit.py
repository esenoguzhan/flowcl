"""Do other Piper tasks' recordings fit a checkpoint's frozen normalisation?

A continual run normalises every later task with stage 0's stats (§3.3). Before such a run trains on them, each later
task's training demos are normalised with the checkpoint's stats and must pass the stop rules fixed for the carrot
stage (runs/2026-12-01_piper_carrot_gpm.md §1): no NaN, the gripper in metres (raw values within -0.005..0.12 m), and
every state and action dimension's 1st and 99th percentile within +-10 in normalised units.

    .venv/bin/python scripts/hw/piper_stats_fit.py --checkpoint CK --tasks sausage_pan_lid_trim2_ho10_336 ... --out R.json
    .venv/bin/python scripts/hw/piper_stats_fit.py --verify R.json --checkpoint CK --tasks ...

The first form writes R.json whether or not the check passes, and exits 0 only on a pass (1 on a fail). It records the
checkpoint's sha256, the tasks and a fingerprint of each task's cache (its attributes and every episode's state and
action, so a rebuilt cache with other content differs). ``--verify`` rereads R.json and exits 0 only if it passed for
exactly this checkpoint (sha256 recomputed), exactly these tasks and caches whose fingerprints match now: a queue gates
on it, so a failed report, a retrained checkpoint or a rebuilt cache never counts as a pass.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from flowcl.data.piper_tasks import cache_path, get_task  # noqa: E402
from flowcl.data.stats import NormalizationStats  # noqa: E402
from flowcl.utils.run import file_sha256  # noqa: E402

LIMIT = 10.0
GRIPPER_M = (-0.005, 0.12)


def checkpoint_stats(path: Path) -> NormalizationStats:
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=False)
    return NormalizationStats.from_dict(payload["stats"])


def read_cache(path: Path) -> tuple[dict, list[tuple[np.ndarray, np.ndarray]]]:
    """The cache's attributes and every episode's (state, action), in cache order; images are not read."""
    import h5py

    with h5py.File(path, "r") as f:
        attrs = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in f.attrs.items()}
        episodes = [(np.asarray(f["episodes"][n]["state"], dtype=np.float32),
                     np.asarray(f["episodes"][n]["action"], dtype=np.float32)) for n in sorted(f["episodes"])]
    return attrs, episodes


def cache_fingerprint(attrs: dict, episodes: list[tuple[np.ndarray, np.ndarray]]) -> str:
    h = hashlib.sha256(json.dumps(attrs, sort_keys=True, default=str).encode("utf-8"))
    for state, action in episodes:
        for a in (state, action):
            h.update(str(a.shape).encode("utf-8"))
            h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def task_fit(stats: NormalizationStats, task_name: str) -> dict:
    task = get_task(task_name)
    path = cache_path(task.name)
    attrs, episodes = read_cache(path)
    if not attrs.get("complete"):
        raise ValueError(f"{path} is incomplete")
    train = episodes[: task.n_train]
    state = np.concatenate([s for s, _ in train]); action = np.concatenate([a for _, a in train])
    ns, na = stats.normalize_state(state), stats.normalize_action(action)
    out = {"task": task.name, "cache": str(path), "fingerprint": cache_fingerprint(attrs, episodes),
           "n_train": task.n_train, "frames": int(len(state)), "nan": bool(np.isnan(ns).any() or np.isnan(na).any())}
    grip = np.concatenate([state[:, 6], action[:, 6]])
    out["gripper_m"] = [float(grip.min()), float(grip.max())]
    out["gripper_in_metres"] = bool(GRIPPER_M[0] <= grip.min() and grip.max() <= GRIPPER_M[1])
    for name, x in (("state", ns), ("action", na)):
        p1, p99 = np.percentile(x, 1, axis=0), np.percentile(x, 99, axis=0)
        out[name] = {"p1": [round(float(v), 3) for v in p1], "p99": [round(float(v), 3) for v in p99],
                     "max_abs_p": round(float(max(np.abs(p1).max(), np.abs(p99).max())), 3)}
    out["passed"] = bool(not out["nan"] and out["gripper_in_metres"]
                         and out["state"]["max_abs_p"] <= LIMIT and out["action"]["max_abs_p"] <= LIMIT)
    return out


def run_check(args) -> int:
    stats = checkpoint_stats(args.checkpoint)
    rows = [task_fit(stats, t) for t in args.tasks]
    report = {"checkpoint": str(args.checkpoint), "sha256": file_sha256(args.checkpoint),
              "stats_fitted_on": stats.fitted_on_task_id, "stats_fingerprint": stats.fingerprint(),
              "limit": LIMIT, "tasks": [r["task"] for r in rows], "per_task": rows,
              "passed": all(r["passed"] for r in rows)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    for r in rows:
        print(f"[stats_fit] {r['task']}: state max |p1,p99| {r['state']['max_abs_p']}, action {r['action']['max_abs_p']}, "
              f"gripper {r['gripper_m'][0]:.4f}..{r['gripper_m'][1]:.4f} m, nan {r['nan']} -> "
              f"{'ok' if r['passed'] else 'FAIL'}", flush=True)
    print(f"[stats_fit] under {stats.fitted_on_task_id}'s stats: {'PASSED' if report['passed'] else 'FAILED'} "
          f"-> {args.out}", flush=True)
    return 0 if report["passed"] else 1


def verify(args) -> int:
    path = args.verify
    if not path.is_file():
        print(f"[stats_fit] verify: no report {path}"); return 1
    report = json.loads(path.read_text())
    why = []
    if report.get("passed") is not True:
        why.append("the report did not pass")
    if report.get("sha256") != file_sha256(args.checkpoint):
        why.append(f"the report is for another checkpoint than {args.checkpoint}")
    if sorted(report.get("tasks") or []) != sorted(get_task(t).name for t in args.tasks):
        why.append(f"the report's tasks {report.get('tasks')} are not {args.tasks}")
    for row in report.get("per_task") or []:
        try:
            attrs, episodes = read_cache(cache_path(get_task(row["task"]).name))
        except (OSError, ValueError, KeyError) as e:
            why.append(f"{row.get('task')}: cache unreadable ({e})"); continue
        if cache_fingerprint(attrs, episodes) != row.get("fingerprint"):
            why.append(f"{row['task']}: the cache changed since the report")
    if why:
        print("[stats_fit] verify: no valid pass: " + "; ".join(why)); return 1
    print(f"[stats_fit] verify: {path} is a pass for this checkpoint, these tasks and these caches"); return 0


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--tasks", nargs="+", required=True, help="registry task names")
    p.add_argument("--out", type=Path, help="write the report here (check mode)")
    p.add_argument("--verify", type=Path, help="check an existing report instead of running the check")
    args = p.parse_args()
    if (args.out is None) == (args.verify is None):
        p.error("give exactly one of --out and --verify")
    sys.exit(verify(args) if args.verify else run_check(args))


if __name__ == "__main__":
    main()
