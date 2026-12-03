"""Checks of the E3 env-B smoke (scripts/queue_e3_smoke.sh): the T4->T5 switch against an uninterrupted control.

Under ROOT, seed 0, 200 steps per stage, 1 episode per cell:
  S/  4-task seq_hetero runs of seq_ft, gpm, replay;
  A/  each S resumed at stage 4 into seq_hetero_t8 (E3's path: the restore and the curriculum switch at T4->T5);
  C/  gpm and replay S resumed at stage 3 into seq_hetero_t8, the same seed namespace, so T4->T5 is crossed inside
      one process (the uninterrupted control).

Passes when, for gpm and replay:
  * C's stage 3 equals S's (checkpoint tensors, method state, method artifacts of stage 3);
  * A's stages 4-7 equal C's bitwise (checkpoint tensors, method state, method artifacts: GPM's memory of every task,
    the replay buffer), so A's first T5 update and everything after it match the uninterrupted transition;
and the strict 8-task reports of A's gpm and replay against A's seq_ft pass under
configs/analysis/sequence_report_t8_envb.yaml (clean_git_sha excused: the smoke runs on an uncommitted tree).
Rollout outcomes (seeds, successes, episode lengths) are compared and reported, not gated: on this GPU the wrist
camera's render of T4 varies between processes (runs/2026-11-22_allocation_rules_envb_seed0.md).

    uv run python scripts/check_e3_smoke.py --root /tmp/flowcl_e3_smoke

Exit 0 when passed; writes ROOT/checks.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flowcl.experiments import sequence_report as sr  # noqa: E402
from flowcl.experiments.smoke_compare import compare_runs  # noqa: E402
from flowcl.utils.libero_paths import repo_root  # noqa: E402

LABELS = {"seq_ft": "seq_ft", "gpm": "gpm_projected_adam", "replay": "replay"}
CONTROLLED = ("gpm", "replay")


def run_dir(root: Path, sub: str, method: str) -> Path:
    curriculum = "seq_hetero" if sub == "S" else "seq_hetero_t8"
    return Path(root) / sub / f"{curriculum}__{LABELS[method]}__seed0"


def verdict(full: dict) -> dict:
    """Tensors, method state and artifacts gate; rollout outcomes are reported."""
    stages = full.get("stages", {})
    gated = bool(stages) and all(s["checkpoint"]["passed"] and s["method_state"]["passed"] for s in stages.values()) \
        and all(v["passed"] for v in full.get("method_artifacts", {}).values())
    if "reason" in full:
        gated = False
    rollouts = all(s["evaluation"]["passed"] for s in stages.values()) if stages else None
    return {"passed": gated, "rollouts_equal": rollouts,
            "stages": {k: {"tensors_differ": s["checkpoint"]["n_different"],
                           "state_differences": len(s["method_state"]["differences"])} for k, s in stages.items()},
            "artifacts": {k: v["passed"] for k, v in full.get("method_artifacts", {}).items()},
            "reason": full.get("reason")}


# A method artifact records the run that wrote it, and a run's id names its curriculum: S's (seq_hetero__...) and C's
# (seq_hetero_t8__...) memories of task 3 differ in that label by design. Exempted after the first smoke (4 Dec 00:27),
# where it was the only difference (the bases bitwise equal); nothing else is exempted.
RUN_ID_LABELS = {".meta.method_run_id"}


def exempt_run_id(full: dict, a: Path, b: Path) -> dict:
    """Re-judge failed .pt artifacts with the run-id label set aside; the exempted differences are kept, reported."""
    import torch

    from flowcl.experiments.smoke_compare import _strip_timing, deep_differences

    for name, v in full.get("method_artifacts", {}).items():
        if v["passed"] or not name.endswith(".pt"):
            continue
        diffs = deep_differences(_strip_timing(torch.load(a / "method" / name, map_location="cpu", weights_only=False)),
                                 _strip_timing(torch.load(b / "method" / name, map_location="cpu", weights_only=False)))
        rest = [d for d in diffs if d.split(":")[0] not in RUN_ID_LABELS]
        full["method_artifacts"][name] = {"passed": not rest, "differences": rest,
                                          "exempted": [d for d in diffs if d not in rest]}
    return full


def check(root: Path) -> dict:
    out: dict = {"comparisons": {}, "reports": {}}
    for m in CONTROLLED:
        s, c = run_dir(root, "S", m), run_dir(root, "C", m)
        out["comparisons"][f"S_vs_C_stage3_{m}"] = verdict(exempt_run_id(compare_runs(s, c, stages=[3]), s, c))
        out["comparisons"][f"C_vs_A_stages4-7_{m}"] = verdict(
            compare_runs(run_dir(root, "C", m), run_dir(root, "A", m), stages=[4, 5, 6, 7]))
    config = sr.load_report_config(repo_root() / "configs" / "analysis" / "sequence_report_t8_envb.yaml")
    reference = run_dir(root, "A", "seq_ft")
    (Path(root) / "reports").mkdir(exist_ok=True)
    for m in CONTROLLED:
        report = sr.build_report(run_dir(root, "A", m), reference, config=config)
        (Path(root) / "reports" / f"A_{m}.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
        failures = sr.strict_failures(report, allow_dirty=True)
        out["reports"][f"A_{m}"] = {"passed": not failures, "failures": failures}
    out["passed"] = all(v["passed"] for v in (*out["comparisons"].values(), *out["reports"].values()))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    out = check(args.root)
    (args.root / "checks.json").write_text(json.dumps(out, indent=2, default=str) + "\n")
    print(json.dumps(out, indent=2, default=str))
    raise SystemExit(0 if out["passed"] else 1)


if __name__ == "__main__":
    main()
