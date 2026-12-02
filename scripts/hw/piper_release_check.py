"""Why the GPM checkpoint (grape, then carrot) waits at the plate: the release, replayed offline (plan of 2 Dec).

On the arm the waits were a *deferred release*: while holding at the plate the policy kept planning to open, but the
opening started past the ticks each chunk gets to execute (the executor plays a chunk from p ~ 1 to ~ 9 and asks for
the next one at p >= 8), and the next chunk planned it late again. So the measure here is not "the chunk opens
somewhere" but whether it opens within the part that is executed:

    plans an executed opening   the chunk's gripper target, interpolated as the executor does over the request's
                                executed interval (its logged p range; elsewhere P_EXECUTED), exceeds the held
                                width + 10 mm (the fingers only move once the command passes the grape)
    onset tick                  the first of the chunk's 16 ticks past held + 10 mm

The rate limiter (0.25 m/s) can carry a high target into the next chunk, so the fingers may cross in a later request
than the one that planned the opening; an opening is credited to the request whose target first passed the threshold.

Subcommands:

    calibrate   Milestone 1, on the 20 selected grape runs (GPM 2 Dec, shift8's first run per scene 30 Nov):
                each logged chunk reproduced with its logged seed (1e-3); raw_target re-interpolated from the chunk
                at each tick's logged p; sent_target re-derived from the preceding sent command by the gripper rate
                limit; every finger opening matched to the request that planned it; no holding request planning an
                executed opening the fingers never made. Fails (exit 1) on any of these.
    replay      both checkpoints on the same logged observations of both days, shared seeds (B)
    demos       both checkpoints on grape's held-out demos, scored against the demonstrator (A)
    memory      the stage-0 GPM memory rebuilt; release inputs against it, and carrot's change on them (C)

    uv run python scripts/hw/piper_release_check.py calibrate
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from piper_session_diag import first_close, held_width  # noqa: E402

OPEN_MARGIN_M = 0.010            # the target must pass the held width by this much to move the fingers
RATE_HZ = 15.0
CONTROL_PERIOD_S = 1.0 / 200.0   # PiperStudio teleop.rate_hz
GRIPPER_SPEED_M_S = 0.25         # policy.max_gripper_speed_m_s
GRIPPER_MAX_M = 0.102            # gripper.max_mm
P_EXECUTED = (0.97, 8.9)         # median executed interval of a chunk (entry, last tick), both days
MATCH_WINDOW_S = 1.0             # the fingers must cross within this long after the planning request's last tick
GRAPE_TASK = "new_grape_plus_trim2_ho10_336"
GPM_CKPT = "results/piper_cl/piper_grape_carrot__gpm_projected_adam_e99__seed0/checkpoints/stage1.pt"
SHIFT8_CKPT = "results/piper_weekend/plus45_shift8/single__piper__new_grape_plus_trim2_ho10_336__seed0/checkpoints/final.pt"
SETS = {
    "gpm": {"day": "results/piper_rollouts/2026-12-02", "checkpoint": GPM_CKPT, "task": GRAPE_TASK,
            "serve_log": "results/piper_serve/piper_cl__piper_grape_carrot__gpm_projected_adam_e99__seed0__stage1"
                         "__grape/requests.jsonl", "runs": None},
    "shift8": {"day": "results/piper_rollouts/2026-11-30", "checkpoint": SHIFT8_CKPT, "task": None,
               "serve_log": "results/piper_serve/piper_weekend__plus45_shift8__single__piper__new_grape_plus_trim2"
                            "_ho10_336__seed0__final/requests.jsonl",
               # its first run on each held-out scene (runs/2026-11-30_piper_f1_gate.md)
               "runs": ("153550", "164519", "154240", "164829", "154905", "155506", "160000", "165022", "160610",
                        "170042")},
}
OUT_DIR = "results/piper_rollouts/2026-12-02/diag/gpm_grape"


# ---- the executor's arithmetic (PiperStudio backend/executor.py) ----------------------------------------------

def interp(chunk: np.ndarray, p: float) -> np.ndarray:
    """The target at chunk position p, linear between ticks (executor.interpolate)."""
    i = int(math.floor(p))
    if i >= len(chunk) - 1:
        return np.array(chunk[-1], dtype=np.float64)
    if i < 0:
        return np.array(chunk[0], dtype=np.float64)
    w = p - i
    return chunk[i] + (chunk[i + 1] - chunk[i]) * w


def executed_max(chunk_g: np.ndarray, p0: float, p1: float) -> float:
    """The largest gripper target over [p0, p1]: piecewise linear, so at an end or a whole tick inside."""
    ps = [p0, p1] + [float(i) for i in range(int(math.ceil(p0)), int(math.floor(p1)) + 1)]
    return float(max(float(interp(np.asarray(chunk_g, np.float64), p)) for p in ps))


def onset_tick(chunk_g: np.ndarray, threshold: float) -> int | None:
    above = np.where(np.asarray(chunk_g) > threshold)[0]
    return int(above[0]) if len(above) else None


def limit_gripper(raw: float, last: float, dt: float) -> float:
    """executor.rate_limit for the gripper, then the clamp the executor applies to the sent value."""
    step = GRIPPER_SPEED_M_S * min(dt, 2 * CONTROL_PERIOD_S)
    out = last + min(max(raw - last, -step), step)
    return min(max(out, 0.0), GRIPPER_MAX_M)


# ---- the runs ------------------------------------------------------------------------------------------------

def hold(t: np.ndarray, gripper_m: np.ndarray) -> dict | None:
    """The grasp and the hold: close tick, held width (m), and when the fingers first opened past held + 10 mm."""
    g_mm = gripper_m * 1000.0
    i_c = first_close(g_mm)
    if i_c is None:
        return None
    held = held_width(g_mm, t, i_c) / 1000.0
    opened = np.where((t > t[i_c] + 1.0) & (gripper_m > held + OPEN_MARGIN_M))[0]
    return {"close_t": float(t[i_c]), "held_m": float(held), "threshold_m": float(held + OPEN_MARGIN_M),
            "open_t": float(t[opened[0]]) if len(opened) else None}


def load_run(run: Path) -> dict:
    meta = json.loads((run / "meta.json").read_text())
    inf = [json.loads(line) for line in (run / "inferences.jsonl").read_text().splitlines() if line.strip()]
    used = [r for r in inf if r.get("actions") and r.get("used", True)]
    ticks = dict(np.load(run / "ticks.npz"))
    return {"run": run, "meta": meta, "used": used, "ticks": ticks}


def executed_range(ticks: dict, index: int) -> tuple[float, float] | None:
    """The logged p range over which used chunk ``index`` was played."""
    m = (ticks["chunk"] == index) & np.isfinite(ticks["p"])
    if not m.any():
        return None
    return float(ticks["p"][m].min()), float(ticks["p"][m].max())


def select_runs(name: str) -> list[Path]:
    s = SETS[name]
    out = []
    for run in sorted((ROOT / s["day"]).glob("*_rollout")):
        meta = json.loads((run / "meta.json").read_text())
        ic = meta.get("initial_condition") or {}
        if meta["server_metadata"]["checkpoint"] != s["checkpoint"] or ic.get("dataset") != "new_grape":
            continue
        if s["runs"] is not None and run.name[:6] not in s["runs"]:
            continue
        out.append(run)
    want = 10
    if len(out) != want:
        raise SystemExit(f"{name}: {len(out)} runs selected, expected {want}")
    return out


def served_requests(name: str) -> tuple[dict, int | None]:
    """(seq, seed) -> the server's record of it, and the video CRF the server ran with (one value required)."""
    served, crfs, crf = {}, set(), None
    for line in (ROOT / SETS[name]["serve_log"]).read_text().splitlines():
        r = json.loads(line)
        if r.get("kind") == "start":
            crf = r["metadata"].get("video_crf")
        if r.get("kind") == "infer" and r.get("seed") is not None:
            served.setdefault((r["seq"], r["seed"]), []).append(r)
            crfs.add(crf)
    if len(crfs) != 1:
        raise SystemExit(f"{name}: the server ran with several video CRFs {sorted(crfs, key=str)}")
    return served, crfs.pop()


def service(checkpoint: str, task: str | None, crf: int | None, device: str):
    from flowcl.deploy.piper_server import PiperPolicyService
    return PiperPolicyService(ROOT / checkpoint, device=device, video_crf=crf, task=task)


def request_inputs(svc, run: Path, r: dict, served: dict) -> tuple[dict, np.ndarray]:
    hits = served.get((r["seq"], r["seed"]), [])
    if len(hits) != 1:
        raise SystemExit(f"{run.name} seq {r['seq']}: {len(hits)} server-log matches for (seq, seed)")
    images = {c: base64.b64encode((run / "frames" / f"{r['seq']}_{c}.jpg").read_bytes()).decode("ascii")
              for c in svc.spec.cameras}
    return svc.policy_inputs(images), np.asarray(hits[0]["state"], np.float32)


# ---- calibrate (Milestone 1) ---------------------------------------------------------------------------------

def check_run(L: dict, reproduce=None) -> dict:
    """The hard checks and the opening match for one run; ``reproduce(r) -> chunk`` samples with the logged seed."""
    k, used = L["ticks"], L["used"]
    t, g, p, ch = k["t"], k["gripper"], k["p"], k["chunk"]
    raw, sent = k["raw_target"], k["sent_target"]
    sending = np.where(np.isfinite(raw[:, 0]))[0]

    raw_err = 0.0
    for i in sending:
        raw_err = max(raw_err, float(np.abs(interp(np.asarray(used[ch[i]]["actions"], np.float64), p[i]) - raw[i]).max()))
    sent_err, prev = 0.0, None
    for i in sending:
        if prev is not None:
            expect = limit_gripper(float(raw[i, 6]), float(sent[prev, 6]), float(t[i] - t[prev]))
            sent_err = max(sent_err, abs(expect - float(sent[i, 6])))
        prev = i
    rep_err = None
    if reproduce is not None:
        rep_err = max(float(np.abs(reproduce(r) - np.asarray(r["actions"])).max()) for r in used)

    h = hold(t, g)
    out = {"run": L["run"].name, "episode": L["meta"]["initial_condition"]["episode_index"],
           "reason": L["meta"].get("reason"), "requests": len(used), "raw_target_err": raw_err,
           "sent_target_err": sent_err, "reproduction_err": rep_err, **(h or {})}
    if h is None:
        out["problem"] = "no grasp found"
        return out
    end_t = h["open_t"] if h["open_t"] is not None else float(t[-1])
    rows, mismatches, unexecuted = [], 0, []
    for idx, r in enumerate(used):
        if not (h["close_t"] + 1.0 < r["t_obs"] < end_t):
            continue
        rng = executed_range(k, idx)
        if rng is None:
            continue
        m = ch == idx
        raw_max = float(np.nanmax(raw[m, 6]))
        chunk_g = np.asarray(r["actions"], np.float64)[:, 6]
        plan_max = executed_max(chunk_g, *rng)
        logged_open = raw_max > h["threshold_m"]
        measured_open = plan_max > h["threshold_m"]
        mismatches += logged_open != measured_open
        row = {"seq": r["seq"], "t_obs": r["t_obs"], "p": rng, "raw_max_mm": raw_max * 1000.0,
               "plan_max_mm": plan_max * 1000.0, "onset": onset_tick(chunk_g, h["threshold_m"]),
               "plans_open": measured_open}
        if logged_open:
            last_tick_t = float(t[m].max())
            crossed = h["open_t"] is not None and h["open_t"] <= last_tick_t + MATCH_WINDOW_S
            row["fingers_crossed_after_s"] = (h["open_t"] - float(t[m][raw[m, 6] > h["threshold_m"]][0])
                                              if h["open_t"] is not None else None)
            if not crossed:
                unexecuted.append(r["seq"])
        rows.append(row)
    planning = [row for row in rows if row["raw_max_mm"] > h["threshold_m"] * 1000.0]
    out.update(holding_requests=len(rows), measure_vs_logged_mismatches=mismatches,
               planned_not_executed=unexecuted,
               planning_request=planning[0]["seq"] if planning else None,
               planning_onset=planning[0]["onset"] if planning else None,
               fingers_lag_s=planning[0].get("fingers_crossed_after_s") if planning else None,
               opening_matched=(h["open_t"] is None and not planning) or (bool(planning) and not unexecuted),
               holding=rows)
    return out


def cmd_calibrate(args) -> int:
    import torch
    report, ok = {"sets": {}}, True
    for name in ("gpm", "shift8"):
        s = SETS[name]
        served, crf = served_requests(name)
        svc = None if args.no_reproduce else service(s["checkpoint"], s["task"], crf, args.device)
        rows = []
        for run in select_runs(name):
            L = load_run(run)
            reproduce = None
            if svc is not None:
                def reproduce(r, run=run):
                    frames, state = request_inputs(svc, run, r, served)
                    return svc.sample(frames, state, torch.Generator().manual_seed(r["seed"]))
            row = check_run(L, reproduce)
            rows.append(row)
            bad = [msg for cond, msg in (
                (row["raw_target_err"] > 2e-6, f"raw_target err {row['raw_target_err']:.2e}"),
                (row["sent_target_err"] > 1e-6, f"sent_target err {row['sent_target_err']:.2e}"),
                (row["reproduction_err"] is not None and row["reproduction_err"] > args.tolerance,
                 f"reproduction err {row['reproduction_err']}"),
                (not row.get("opening_matched", False), "opening not matched"),
                (bool(row.get("planned_not_executed")), f"planned, not executed: {row.get('planned_not_executed')}"),
            ) if cond]
            ok &= not bad
            repro = "skipped" if row["reproduction_err"] is None else f"{row['reproduction_err']:.1e}"
            print(f"[calibrate] {name:6s} {run.name[:6]} ep {row['episode']:3d} | {row['requests']:3d} requests, "
                  f"{row.get('holding_requests', 0):3d} holding | raw {row['raw_target_err']:.1e} sent "
                  f"{row['sent_target_err']:.1e} repro {repro} | "
                  f"planning seq {row.get('planning_request')} onset {row.get('planning_onset')} lag "
                  f"{row.get('fingers_lag_s')} | measure/log mismatches {row.get('measure_vs_logged_mismatches')}"
                  + (f" | FAIL: {'; '.join(bad)}" if bad else ""), flush=True)
        report["sets"][name] = {"checkpoint": s["checkpoint"], "serve_log": s["serve_log"], "video_crf": crf,
                                "runs": rows}
    report["pass"] = bool(ok)
    out = ROOT / OUT_DIR / "release_calibrate.json"
    out.write_text(json.dumps(report, indent=1, default=float) + "\n")
    print(f"[calibrate] {'PASS' if ok else 'FAIL'} -> {out}")
    return 0 if ok else 1


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("--device", default="cuda")
    c.add_argument("--tolerance", type=float, default=1e-3, help="max |reproduced - logged| chunk (rad, m)")
    c.add_argument("--no-reproduce", action="store_true", help="skip the GPU reproduction (log checks only)")
    args = p.parse_args()
    sys.exit({"calibrate": cmd_calibrate}[args.cmd](args))


if __name__ == "__main__":
    main()
