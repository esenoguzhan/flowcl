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


# ---- replay (B) ----------------------------------------------------------------------------------------------

PLATE_RADIUS_MM = 40.0
EQUIVALENCE = 0.05                 # |paired model difference| below this is practically zero (the "states" reading)
DEMO_SOURCE = Path("~/piper_datasets/new_grape").expanduser()


def plate_point(command_m: np.ndarray, eef_mm: np.ndarray) -> np.ndarray | None:
    """The end effector's x-y (mm) at the first command crossing of 30 mm after the grasp: the command was wider
    than 60 mm, fell to 20 mm or below (the grasp), then rose past 30 mm. Independent of how far the fingers moved."""
    g = np.asarray(command_m) * 1000.0
    wide = np.where(g > 60.0)[0]
    if not len(wide):
        return None
    shut = np.where(g[wide[0]:] <= 20.0)[0]
    if not len(shut):
        return None
    s = wide[0] + shut[0]
    up = np.where(g[s:] > 30.0)[0]
    return np.asarray(eef_mm)[s + up[0], :2] if len(up) else None


def entry_index(xy_mm: list, plate_mm: np.ndarray, radius_mm: float = PLATE_RADIUS_MM) -> int | None:
    for i, xy in enumerate(xy_mm):
        if np.hypot(*(np.asarray(xy[:2], np.float64) - plate_mm)) < radius_mm:
            return i
    return None


def demo_plates(episodes) -> dict[int, list[float]]:
    from flowcl.data.piper_adapter import _read_parquets
    t = _read_parquets(sorted((DEMO_SOURCE / "data").glob("chunk-*/file-*.parquet")))
    ep = np.asarray(t.column("episode_index").to_pylist())
    act = np.asarray(t.column("action").to_pylist(), np.float64)
    eef = np.asarray(t.column("observation.eef").to_pylist(), np.float64) * 1000.0
    out = {}
    for e in episodes:
        m = ep == e
        xy = plate_point(act[m, 6], eef[m])
        if xy is None:
            raise SystemExit(f"demo {e}: no post-grasp 30 mm command crossing")
        out[int(e)] = [float(v) for v in xy]
    return out


def bootstrap_paired(a: list[np.ndarray], b: list[np.ndarray], reps: int = 4000, seed: int = 0) -> dict:
    """Scene mean of mean(a) - mean(b), scenes weighted equally; a[i], b[i] are one scene's per-seed outcomes on
    the same observation with shared seeds, so seeds are resampled jointly. 95 % percentile interval."""
    rng = np.random.default_rng(seed)
    a = [np.asarray(x, np.float64) for x in a]
    b = [np.asarray(x, np.float64) for x in b]
    point = float(np.mean([x.mean() - y.mean() for x, y in zip(a, b)]))
    boots = []
    for _ in range(reps):
        sc = rng.integers(0, len(a), len(a))
        d = []
        for i in sc:
            s = rng.integers(0, len(a[i]), len(a[i]))
            d.append(a[i][s].mean() - b[i][s].mean())
        boots.append(np.mean(d))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"diff": point, "lo": float(lo), "hi": float(hi), "scenes": len(a)}


def bootstrap_days(x: list[np.ndarray], y: list[np.ndarray], reps: int = 4000, seed: int = 1) -> dict:
    """As bootstrap_paired, for one model on two days' observations of the same scenes (seeds resampled apart)."""
    rng = np.random.default_rng(seed)
    x = [np.asarray(v, np.float64) for v in x]
    y = [np.asarray(v, np.float64) for v in y]
    point = float(np.mean([u.mean() - v.mean() for u, v in zip(x, y)]))
    boots = []
    for _ in range(reps):
        sc = rng.integers(0, len(x), len(x))
        boots.append(np.mean([x[i][rng.integers(0, len(x[i]), len(x[i]))].mean()
                              - y[i][rng.integers(0, len(y[i]), len(y[i]))].mean() for i in sc]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"diff": point, "lo": float(lo), "hi": float(hi), "scenes": len(x)}


def score(svc, frames, state, chunk_range, threshold, seeds) -> dict:
    import torch
    opens, onsets = [], []
    for s in seeds:
        g = svc.sample(frames, state, torch.Generator().manual_seed(int(s)))[:, 6]
        opens.append(bool(executed_max(g, *chunk_range) > threshold))
        onsets.append(onset_tick(g, threshold))
    return {"opens": opens, "onsets": onsets}


def cmd_replay(args) -> int:
    models = {"shift8": (SHIFT8_CKPT, None), "gpm": (GPM_CKPT, GRAPE_TASK)}
    crfs = {name: served_requests(name)[1] for name in SETS}
    if len(set(crfs.values())) != 1:
        raise SystemExit(f"the two days ran with different video CRFs {crfs}")
    crf = crfs["gpm"]
    svcs = {m: service(ck, task, crf, args.device) for m, (ck, task) in models.items()}
    seeds = list(range(args.seeds))
    plates = demo_plates(sorted({json.loads((r / "meta.json").read_text())["initial_condition"]["episode_index"]
                                 for name in SETS for r in select_runs(name)}))
    days = {}
    for day in ("gpm", "shift8"):                     # whose rollout the observations come from
        served, _ = served_requests(day)
        scenes = {}
        for run in select_runs(day):
            L = load_run(run)
            k, used = L["ticks"], L["used"]
            ep = L["meta"]["initial_condition"]["episode_index"]
            h = hold(k["t"], k["gripper"])
            end_t = h["open_t"] if h["open_t"] is not None else float(k["t"][-1])
            holding = [(i, r) for i, r in enumerate(used)
                       if h["close_t"] + 1.0 < r["t_obs"] < end_t and executed_range(k, i) is not None]
            e = entry_index([r["end_pose"] for _, r in holding], np.asarray(plates[ep]))
            scored = holding[e:] if e is not None else []
            planning = [i for i, r in holding
                        if np.nanmax(k["raw_target"][k["chunk"] == i, 6]) > h["threshold_m"]]
            controls = []
            if planning:
                controls = [i for i in (planning[0], planning[0] + 1) if i < len(used) and executed_range(k, i)]
            rows = []
            position = {i: n for n, (i, _) in enumerate(scored)}   # 0 = the entry request
            for i in sorted(set(position) | set(controls)):
                r = used[i]
                frames, state = request_inputs(svcs["gpm"], run, r, served)
                rng = executed_range(k, i)
                row = {"seq": r["seq"], "t_obs": r["t_obs"], "z_mm": float(r["end_pose"][2]),
                       "xy_to_plate_mm": float(np.hypot(*(np.asarray(r["end_pose"][:2]) - plates[ep]))),
                       "p": rng, "position": position.get(i),
                       "control": ("planning" if i == planning[0] else "after_planning") if i in controls else None}
                for m in models:
                    row[m] = score(svcs[m], frames, state, rng, h["threshold_m"], seeds)
                rows.append(row)
            scenes[ep] = {"run": run.name, "held_mm": h["held_m"] * 1000.0, "threshold_mm": h["threshold_m"] * 1000.0,
                          "open_t": h["open_t"], "close_t": h["close_t"], "plate_xy_mm": plates[ep],
                          "entry_seq": scored[0][1]["seq"] if scored else None, "rows": rows}
            ent = [x for x in rows if x["position"] == 0]
            msg = " | ".join(f"{m} {np.mean(ent[0][m]['opens']):.2f}" for m in models) if ent else "no entry"
            print(f"[replay] {day}-day {run.name[:6]} ep {ep:3d}: {len(rows):3d} requests scored, entry: {msg}",
                  flush=True)
        days[day] = scenes

    summary = summarize_replay(days, models, args.positions)
    out = ROOT / OUT_DIR / "release_replay.json"
    out.write_text(json.dumps({"seeds": seeds, "plate_radius_mm": PLATE_RADIUS_MM, "video_crf": crf,
                               "days": days, "summary": summary}, indent=1, default=float) + "\n")
    print_summary(summary)
    print(f"[replay] -> {out}")
    if args.figure:
        height_figure(days, models, ROOT / OUT_DIR / "release_vs_height.png")
    return 0


def summarize_replay(days: dict, models: dict, positions: int) -> dict:
    s = {"entry": {}, "positions": {}, "onsets": {}, "controls": {}, "days": {}}
    for day, scenes in days.items():
        ent = {ep: next((r for r in sc["rows"] if r["position"] == 0), None) for ep, sc in scenes.items()}
        ent = {ep: r for ep, r in ent.items() if r is not None}
        s["entry"][day] = {
            "per_scene": {ep: {m: float(np.mean(r[m]["opens"])) for m in models} for ep, r in ent.items()},
            "gpm_minus_shift8": bootstrap_paired([ent[ep]["gpm"]["opens"] for ep in ent],
                                                 [ent[ep]["shift8"]["opens"] for ep in ent])}
        s["positions"][day] = {}
        for k in range(positions):
            at = [next((r for r in sc["rows"] if r["position"] == k), None) for sc in scenes.values()]
            at = [r for r in at if r is not None]
            s["positions"][day][k] = {"scenes": len(at), **{m: float(np.mean([np.mean(r[m]["opens"]) for r in at]))
                                                            if at else None for m in models}}
        s["onsets"][day] = {}
        for m in models:
            on = [o for sc in scenes.values() for r in sc["rows"] if r["position"] is not None
                  for o in r[m]["onsets"] if o is not None]
            s["onsets"][day][m] = {"n": len(on), "p25_p50_p75": [float(v) for v in np.percentile(on, [25, 50, 75])]
                                   if on else None, "share_le_9": float(np.mean(np.asarray(on) <= 9)) if on else None}
        s["controls"][day] = {ep: {r["control"]: {m: float(np.mean(r[m]["opens"])) for m in models}
                                   for r in sc["rows"] if r["control"]} for ep, sc in scenes.items()}
    common = sorted(set(s["entry"]["gpm"]["per_scene"]) & set(s["entry"]["shift8"]["per_scene"]))
    for m in models:
        ent = {day: {ep: next(r for r in days[day][ep]["rows"] if r["position"] == 0) for ep in common}
               for day in days}
        s["days"][m] = bootstrap_days([ent["shift8"][ep][m]["opens"] for ep in common],
                                      [ent["gpm"][ep][m]["opens"] for ep in common])
    d_g, d_s = s["entry"]["gpm"]["gpm_minus_shift8"], s["entry"]["shift8"]["gpm_minus_shift8"]
    model_effect = d_g["hi"] < 0 and d_s["hi"] < 0
    equivalent = all(-EQUIVALENCE < d["lo"] and d["hi"] < EQUIVALENCE for d in (d_g, d_s))
    day_x = [s["days"][m] for m in models]
    days_shift = all(d["lo"] > 0 for d in day_x) or all(d["hi"] < 0 for d in day_x)
    s["reading"] = ("model effect" if model_effect else "states" if (equivalent and days_shift)
                    else "inconclusive")
    return s


def print_summary(s: dict) -> None:
    for day in ("gpm", "shift8"):
        e = s["entry"][day]
        d = e["gpm_minus_shift8"]
        print(f"[replay] {day}-day entry, share of seeds that plan an executed opening (scene: shift8 / gpm):")
        print("         " + "  ".join(f"{ep}: {v['shift8']:.2f}/{v['gpm']:.2f}" for ep, v in e["per_scene"].items()))
        print(f"         gpm - shift8 = {d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] over {d['scenes']} scenes")
        print("         positions after entry: " + "  ".join(
            f"{k}: n={v['scenes']} s8 {v['shift8']:.2f} gpm {v['gpm']:.2f}" for k, v in s["positions"][day].items()
            if v["scenes"]))
        print("         onset ticks p25/50/75: " + "  ".join(
            f"{m} {v['p25_p50_p75']} (<=9: {v['share_le_9']:.2f}, n={v['n']})" for m, v in s["onsets"][day].items()
            if v["n"]))
    for m, d in s["days"].items():
        print(f"[replay] {m}: shift8-day entry - gpm-day entry = {d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]")
    print(f"[replay] reading: {s['reading']}")


def height_figure(days: dict, models: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    bins = np.arange(100, 260, 10)
    for ax, day in zip(axes, ("shift8", "gpm")):
        for m, colour in zip(models, ("#4c72b0", "#dd8452")):
            z = np.array([r["z_mm"] for sc in days[day].values() for r in sc["rows"] if r["position"] is not None])
            v = np.array([np.mean(r[m]["opens"]) for sc in days[day].values() for r in sc["rows"]
                          if r["position"] is not None])
            idx = np.digitize(z, bins)
            xs = [bins[i - 1] + 5 for i in np.unique(idx) if 0 < i < len(bins)]
            ys = [v[idx == i].mean() for i in np.unique(idx) if 0 < i < len(bins)]
            ns = [int((idx == i).sum()) for i in np.unique(idx) if 0 < i < len(bins)]
            ax.plot(xs, ys, "o-", color=colour, label=m)
            for x, y, n in zip(xs, ys, ns):
                ax.annotate(str(n), (x, y), fontsize=7, xytext=(0, 4), textcoords="offset points", ha="center")
        ax.set_title(f"observations from the {'30 Nov shift8' if day == 'shift8' else '2 Dec GPM'} runs")
        ax.set_xlabel("gripper height z (mm), 10 mm bins (n = requests)")
    axes[0].set_ylabel("share of seeds planning an executed opening")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"[replay] figure -> {path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("--device", default="cuda")
    c.add_argument("--tolerance", type=float, default=1e-3, help="max |reproduced - logged| chunk (rad, m)")
    c.add_argument("--no-reproduce", action="store_true", help="skip the GPU reproduction (log checks only)")
    r = sub.add_parser("replay")
    r.add_argument("--device", default="cuda")
    r.add_argument("--seeds", type=int, default=16)
    r.add_argument("--positions", type=int, default=5, help="requests after entry summarised by position")
    r.add_argument("--figure", action="store_true")
    args = p.parse_args()
    sys.exit({"calibrate": cmd_calibrate, "replay": cmd_replay}[args.cmd](args))


if __name__ == "__main__":
    main()
