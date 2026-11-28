"""Fixed sampling noise against per-request noise, replayed offline on logged rollouts of one checkpoint.

Each rollout's requests are joined to the server's own log by ``(seq, seed)`` (the server log keeps the exact
state; PiperStudio's log rounds it), and their frames are read from the rollout's ``frames/`` (the JPEGs sent),
through the server's own input path (``PiperPolicyService.policy_inputs``, video at crf 30). Every request is
sampled twice: with its logged seed, which must reproduce the logged chunk, and with one fixed seed. Per rollout,
both are scored as piper_rollout_diag.py scores a run: the disagreement between consecutive chunks at the logged
swap times (``chunk_disagreement``), the share of chunks that plan motion and their lead (``chunk_motion``), and
the gripper (chunks commanding it open past 30 mm, and changes of that between consecutive chunks). A policy that
stays still scores well on disagreement, so motion and gripper are reported beside it.

Open-loop only: the observations came from the runs with per-request noise; with fixed noise the arm would have
seen other states.

    uv run python scripts/hw/piper_noise_check.py \\
        --checkpoint results/piper_shadow/b3_mix/single__piper__new_grape_trim2_ho10_336__seed0/checkpoints/final.pt \\
        --day results/piper_rollouts/2026-11-27 \\
        --serve-log results/piper_serve/piper_shadow__b3_mix__single__piper__new_grape_trim2_ho10_336__seed0__final/requests.jsonl
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from flowcl.deploy.piper_server import PiperPolicyService  # noqa: E402
from piper_rollout_diag import chunk_disagreement, chunk_motion  # noqa: E402

OPEN_MM = 30.0


def gripper_measures(inf: list[dict]) -> dict:
    used = [r for r in inf if r.get("actions") and r.get("used", True)]
    opens = [float(np.max(np.asarray(r["actions"])[:8, 6]) * 1000.0 > OPEN_MM) for r in used]
    flips = sum(a != b for a, b in zip(opens[:-1], opens[1:]))
    return {"open_share": float(np.mean(opens)) if opens else None, "open_flips": int(flips)}


def score(inf: list[dict]) -> dict:
    d = chunk_disagreement(inf)
    per_swap = d.max(axis=1) if len(d) else np.zeros(0)
    share, lead = chunk_motion(inf)
    return {"swaps": int(len(per_swap)),
            "disagreement_p50": float(np.median(per_swap)) if len(per_swap) else None,
            "disagreement_p90": float(np.percentile(per_swap, 90)) if len(per_swap) else None,
            "moving_share": share, "lead_p50": lead, **gripper_measures(inf)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--day", type=Path, required=True)
    p.add_argument("--serve-log", type=Path, required=True)
    p.add_argument("--fixed-seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--tolerance", type=float, default=1e-3, help="max |reproduced - logged| (rad, m) allowed")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    served, crf = {}, None
    for line in args.serve_log.read_text().splitlines():
        r = json.loads(line)
        if r.get("kind") == "start":
            crf = r["metadata"].get("video_crf")  # as the server ran (the last start in the log)
        if r.get("kind") == "infer" and r.get("seed") is not None:
            served.setdefault((r["seq"], r["seed"]), []).append(r)
    service = PiperPolicyService(args.checkpoint, device=args.device, video_crf=crf)
    print(f"[noise] {args.checkpoint}: frames through video at crf {crf}", flush=True)
    ckpt = str(args.checkpoint)
    out = {"checkpoint": ckpt, "fixed_seed": args.fixed_seed, "rollouts": {}}
    matched = worst = 0
    for run in sorted(args.day.glob("*_rollout")):
        meta = json.loads((run / "meta.json").read_text())
        if meta["server_metadata"]["checkpoint"] != ckpt:
            continue
        inf = [json.loads(line) for line in (run / "inferences.jsonl").read_text().splitlines() if line.strip()]
        logged, same_seed, fixed = [], [], []
        for r in inf:
            if not r.get("actions"):
                continue
            hits = served.get((r["seq"], r["seed"]), [])
            if len(hits) != 1:
                raise SystemExit(f"{run.name} seq {r['seq']}: {len(hits)} server-log matches for (seq, seed)")
            images = {c: base64.b64encode((run / "frames" / f"{r['seq']}_{c}.jpg").read_bytes()).decode("ascii")
                      for c in service.spec.cameras}
            frames = service.policy_inputs(images)
            state = np.asarray(hits[0]["state"], np.float32)
            a_seed = service.sample(frames, state, torch.Generator().manual_seed(r["seed"]))
            a_fixed = service.sample(frames, state, torch.Generator().manual_seed(args.fixed_seed))
            worst = max(worst, float(np.abs(a_seed - np.asarray(r["actions"])).max()))
            matched += 1
            logged.append(r)
            same_seed.append(dict(r, actions=a_seed.tolist()))
            fixed.append(dict(r, actions=a_fixed.tolist()))
        out["rollouts"][run.name] = {"label": meta.get("label"), "episode": meta.get("initial_condition"),
                                     "logged": score(logged), "reproduced": score(same_seed), "fixed": score(fixed)}
        s = out["rollouts"][run.name]
        print(f"[noise] {run.name[:6]} {len(logged):3d} requests | disagreement p50 logged "
              f"{s['logged']['disagreement_p50']:.4f} fixed {s['fixed']['disagreement_p50']:.4f} | moving "
              f"{s['logged']['moving_share']:.2f} / {s['fixed']['moving_share']:.2f} | open flips "
              f"{s['logged']['open_flips']} / {s['fixed']['open_flips']}", flush=True)
    out.update(matched=matched, max_reproduction_error=worst, reproduced=worst <= args.tolerance)
    print(f"[noise] {matched} requests matched; logged chunks reproduced within {worst:.2e} "
          f"({'ok' if worst <= args.tolerance else 'NOT REPRODUCED'})", flush=True)
    path = args.out or args.checkpoint.parent.parent / "noise_check.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"[noise] wrote {path}")
    if worst > args.tolerance:
        sys.exit(1)


if __name__ == "__main__":
    main()
