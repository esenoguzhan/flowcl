"""Grape -> carrot (Piper, 1 Dec 2026): flow loss on clean windows, in-sample against held-out.

The GPM run's grape probe (train/stage1_probes.json) is a fixed batch of grape *training* windows. This script asks
how much of its rise is lost fit to the training demos: for shift8 (the run's stage 0), GPM's stage 1 and carrot
alone, the masked flow-matching error on every 2nd window of grape's and carrot's held-out episodes and of their
first and last 10 training episodes, with clean frames (no augmentation) and a fixed s and noise per window (the
same draws for every checkpoint), split by flow-time bin and by joints/gripper. Normalised units: GPM and shift8
share grape's frozen stats; carrot alone has carrot's, so its numbers compare only roughly with GPM's on carrot.
Record: docs/runs/2026-12-01_piper_carrot_gpm.md.

    .venv/bin/python scripts/hw/piper_flow_loss_diag.py \
        results/piper_cl/piper_grape_carrot__gpm_projected_adam_e99__seed0/flow_loss_diag.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from flowcl.data.dataset import ChunkedActionDataset, collate_chunks  # noqa: E402
from flowcl.data.piper_adapter import iter_cache_episodes  # noqa: E402
from flowcl.data.piper_tasks import cache_path, get_task  # noqa: E402
from flowcl.train.checkpoint import load_checkpoint  # noqa: E402
from flowcl.train.trainer import move_batch  # noqa: E402

GRAPE, CARROT = "new_grape_plus_trim2_ho10_336", "carrot_pot_trim2_ho10_336"
CKPTS = {
    "shift8": "results/piper_weekend/plus45_shift8/single__piper__new_grape_plus_trim2_ho10_336__seed0/checkpoints/final.pt",
    "gpm_stage1": "results/piper_cl/piper_grape_carrot__gpm_projected_adam_e99__seed0/checkpoints/stage1.pt",
    "carrot_alone": "results/piper_carrot/shift8/single__piper__carrot_pot_trim2_ho10_336__seed0/checkpoints/final.pt",
}
BINS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0001]
STRIDE = 2  # every 2nd tick
OUT = Path(sys.argv[1])


def episode_sets(task_name):
    task = get_task(task_name)
    return {"held_out": list(range(task.n_train, task.n_episodes)), "training_first10": list(range(10)),
            "training_last10": list(range(task.n_train - 10, task.n_train))}


@torch.no_grad()
def run(policy, spec, stats, task_name, indices, seed, device):
    eps = list(iter_cache_episodes(cache_path(task_name), spec, episode_indices=indices))
    ds = ChunkedActionDataset(eps, spec, stats, horizon=spec.action.chunk_horizon)
    n = len(ds)
    pick = list(range(0, n, STRIDE))
    gen = torch.Generator().manual_seed(seed)
    s_all = policy.s_sampler.sample(len(pick), torch.device("cpu"), generator=gen)
    noise_all = torch.randn((len(pick), spec.action.chunk_horizon, spec.d_action), generator=gen)
    sq, msk, ss = [], [], []
    for i in range(0, len(pick), 64):
        batch = collate_chunks([ds[j] for j in pick[i:i + 64]])
        b = move_batch(batch, device)
        s = s_all[i:i + 64].to(device)
        noise = noise_all[i:i + 64].to(device)
        with torch.autocast(device_type="cuda", enabled=True):
            out = policy(b, s=s, noise=noise)
        err = (out["velocity"].float() - out["target_velocity"].float()) ** 2  # (B,H,D)
        m = b["action_mask"].float()[..., None].expand_as(err)
        sq.append((err * m).cpu()); msk.append(m.cpu()); ss.append(s.float().cpu())
    sq, msk, ss = torch.cat(sq), torch.cat(msk), torch.cat(ss)

    def mean(sel_rows=None, dims=slice(None)):
        e, m = sq[..., dims], msk[..., dims]
        if sel_rows is not None:
            e, m = e[sel_rows], m[sel_rows]
        return float(e.sum() / m.sum().clamp_min(1))

    res = {"n_windows": len(pick), "all": mean(), "joints": mean(dims=slice(0, 6)), "gripper": mean(dims=slice(6, 7)),
           "by_s": {}}
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        sel = (ss >= lo) & (ss < hi)
        res["by_s"][f"{lo:.1f}-{min(hi, 1.0):.1f}"] = {"n": int(sel.sum()), "all": mean(sel),
                                                       "gripper": mean(sel, slice(6, 7))}
    return res


def main():
    device = torch.device("cuda")
    out = {"stride": STRIDE, "bins": BINS, "results": {}}
    for name, path in CKPTS.items():
        loaded = load_checkpoint(path, device="cuda")
        policy, spec, stats = loaded.policy, loaded.spec, loaded.stats
        policy.eval()
        print(f"== {name} (task {loaded.task_key if hasattr(loaded, 'task_key') else '?'})", flush=True)
        for task_name, seed in ((GRAPE, 11), (CARROT, 22)):
            if name == "carrot_alone" and task_name == GRAPE:
                continue
            for set_name, idx in episode_sets(task_name).items():
                r = run(policy, spec, stats, task_name, idx, seed, device)
                out["results"].setdefault(name, {}).setdefault(task_name, {})[set_name] = r
                print(f"  {task_name:32s} {set_name:16s} n={r['n_windows']:5d} all {r['all']:.4f} "
                      f"joints {r['joints']:.4f} gripper {r['gripper']:.4f} | by s: "
                      + " ".join(f"{k}:{v['all']:.3f}" for k, v in r["by_s"].items()), flush=True)
        del policy, loaded
        torch.cuda.empty_cache()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
