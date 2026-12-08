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
    memory      the stage-0 GPM memory rebuilt; release inputs against it, and carrot's change on them (C);
                with --task carrot, carrot's memory as sausage found it, and sausage's change on carrot's inputs
    swap        which input of the 2 Dec observations delays the opening: front image, wrist image and state
                swapped between nearest same-scene requests of the two days (full factorial), plus a global
                colour transfer and a state split; the native requests gated against the replay

    uv run python scripts/hw/piper_release_check.py calibrate
"""

from __future__ import annotations

import argparse
import base64
import itertools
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


def scene_requests(L: dict, plate_xy) -> dict:
    """One run's grasp and hold, its holding requests (index, request) that were played, the post-entry ones (from
    the first inside the plate region on), and the requests whose played target passed the opening threshold."""
    k, used = L["ticks"], L["used"]
    h = hold(k["t"], k["gripper"])
    end_t = h["open_t"] if h["open_t"] is not None else float(k["t"][-1])
    holding = [(i, r) for i, r in enumerate(used)
               if h["close_t"] + 1.0 < r["t_obs"] < end_t and executed_range(k, i) is not None]
    e = entry_index([r["end_pose"] for _, r in holding], np.asarray(plate_xy))
    planning = [i for i, r in holding if np.nanmax(k["raw_target"][k["chunk"] == i, 6]) > h["threshold_m"]]
    return {"hold": h, "holding": holding, "scored": holding[e:] if e is not None else [], "planning": planning}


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
            sr = scene_requests(L, plates[ep])
            h, holding, scored, planning = sr["hold"], sr["holding"], sr["scored"], sr["planning"]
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


# ---- demos (A) -----------------------------------------------------------------------------------------------

def release_tick(command_m: np.ndarray) -> int | None:
    """The tick of plate_point's crossing: the first command past 30 mm after the grasp."""
    g = np.asarray(command_m) * 1000.0
    wide = np.where(g > 60.0)[0]
    if not len(wide):
        return None
    shut = np.where(g[wide[0]:] <= 20.0)[0]
    if not len(shut):
        return None
    s = wide[0] + shut[0]
    up = np.where(g[s:] > 30.0)[0]
    return int(s + up[0]) if len(up) else None


def carry_start(command_m: np.ndarray) -> int | None:
    g = np.asarray(command_m) * 1000.0
    wide = np.where(g > 60.0)[0]
    if not len(wide):
        return None
    shut = np.where(g[wide[0]:] <= 20.0)[0]
    return int(wide[0] + shut[0]) if len(shut) else None


def agreement(pred_open: bool, rec_open: bool) -> str:
    return {(True, True): "both_open", (False, False): "both_hold", (True, False): "model_early",
            (False, True): "model_late"}[(pred_open, rec_open)]


def cmd_demos(args) -> int:
    import torch
    from flowcl.data.dataset import ChunkedActionDataset, collate_chunks
    from flowcl.data.piper_adapter import iter_cache_episodes
    from flowcl.data.piper_tasks import cache_path, get_task
    from flowcl.train.checkpoint import load_checkpoint
    from flowcl.train.trainer import move_batch

    device = torch.device(args.device)
    task = get_task(GRAPE_TASK)
    held_out = list(range(task.n_train, task.n_episodes))
    loaded = {m: load_checkpoint(ROOT / ck, device=device) for m, ck in (("shift8", SHIFT8_CKPT), ("gpm", GPM_CKPT))}
    spec = loaded["shift8"].spec
    if loaded["gpm"].spec.name != spec.name:
        raise SystemExit("the two checkpoints have different embodiments")
    episodes = list(iter_cache_episodes(cache_path(task.name), spec, episode_indices=held_out))
    H, D = spec.action.chunk_horizon, spec.d_action
    noise = torch.stack([torch.randn((H, D), generator=torch.Generator().manual_seed(s)) for s in range(args.seeds)])

    @torch.no_grad()
    def predict(m: str, ep, ticks: list[int]) -> np.ndarray:
        """(len(ticks), seeds, H) gripper predictions (m), the same noise per seed for every model and tick."""
        L = loaded[m]
        ds = ChunkedActionDataset([ep], spec, L.stats, horizon=H)
        out = []
        for t in ticks:
            batch = collate_chunks([ds[t]] * args.seeds)
            chunk = L.policy.sample(move_batch(batch, device), noise=noise.to(device)).float().cpu().numpy()
            out.append(L.stats.denormalize_action(chunk)[..., 6])
        return np.stack(out)

    rows, per_ep = [], {}
    for ep in episodes:
        raw_ep = int(ep.meta["raw_episode_index"])
        cmd, meas = ep.action[:, 6], ep.state[:, 6]
        t = np.arange(len(cmd)) / RATE_HZ
        h = hold(t, meas)
        t30, tc = release_tick(cmd), carry_start(cmd)
        if h is None or t30 is None or tc is None:
            raise SystemExit(f"demo {raw_ep}: no grasp or release found")
        thr = h["threshold_m"]
        window = [s for s in range(t30 - 15, t30) if s >= 0]
        carry = list(range(tc, max(tc, t30 - 15), 2))
        res = {"raw_episode": raw_ep, "t30": t30, "held_mm": h["held_m"] * 1000.0,
               "recorded_crossing_tick": [t30 - s for s in window], "window": {}, "premature": {}}
        for m in loaded:
            pw = predict(m, ep, window)
            pc = predict(m, ep, carry) if carry else np.zeros((0, args.seeds, H))
            onsets, init_err, cats = [], [], {"both_open": 0, "both_hold": 0, "model_early": 0, "model_late": 0}
            for j, s in enumerate(window):
                rec = cmd[s:s + H]
                rec = np.r_[rec, np.full(H - len(rec), cmd[-1])]
                rec_open = executed_max(rec, *P_EXECUTED) > thr
                row_on = []
                for k_ in range(args.seeds):
                    o = onset_tick(pw[j, k_], 0.030)
                    row_on.append(o)
                    init_err.append(None if o is None else o - (t30 - s))
                    cats[agreement(bool(executed_max(pw[j, k_], *P_EXECUTED) > thr), bool(rec_open))] += 1
                onsets.append(row_on)
            prem = [bool(executed_max(pc[j, k_], *P_EXECUTED) > thr) for j in range(len(carry))
                    for k_ in range(args.seeds)]
            errs = [e for e in init_err if e is not None]
            res["window"][m] = {"onsets": onsets, "initiation_error_ticks": init_err, "agreement": cats,
                                "median_error": float(np.median(errs)) if errs else None,
                                "no_crossing_share": float(np.mean([e is None for e in init_err]))}
            res["premature"][m] = {"chunks": len(prem), "share": float(np.mean(prem)) if prem else None}
        per_ep[raw_ep] = res
        print(f"[demos] demo {raw_ep:3d} t30 {t30:4d} held {res['held_mm']:4.1f} mm | " + " | ".join(
            f"{m}: init median {res['window'][m]['median_error']} no-cross {res['window'][m]['no_crossing_share']:.2f}"
            f" {res['window'][m]['agreement']} premature {res['premature'][m]['share']}" for m in loaded), flush=True)

    # paired per demo: the initiation error averaged over the window, per seed, GPM - shift8 (seeds shared). A chunk
    # with no 30 mm crossing in its 16 ticks counts at tick 16, a lower bound on how late it is.
    def err_matrix(m):
        out = []
        for r in per_ep.values():
            on = r["window"][m]["onsets"]
            rel = r["recorded_crossing_tick"]
            arr = np.array([[(H if o is None else o) - rel[j] for o in on[j]] for j in range(len(rel))], np.float64)
            out.append(arr.mean(0))
        return out
    summary = {"initiation_gpm_minus_shift8": bootstrap_paired(err_matrix("gpm"), err_matrix("shift8")),
               "agreement": {m: {k: int(sum(r["window"][m]["agreement"][k] for r in per_ep.values()))
                                 for k in ("both_open", "both_hold", "model_early", "model_late")} for m in loaded},
               "premature": {m: float(np.mean([r["premature"][m]["share"] for r in per_ep.values()
                                               if r["premature"][m]["share"] is not None])) for m in loaded}}
    d = summary["initiation_gpm_minus_shift8"]
    print(f"[demos] initiation error, GPM - shift8 (ticks; later = positive): {d['diff']:+.2f} "
          f"[{d['lo']:+.2f}, {d['hi']:+.2f}] over {d['scenes']} demos")
    print(f"[demos] agreement with the demonstrator at held + 10 mm: {summary['agreement']}")
    print(f"[demos] premature carry openings (share of chunks): {summary['premature']}")
    for m, ck in (("gpm", GPM_CKPT), ("shift8", SHIFT8_CKPT)):
        out_dir = (ROOT / ck).parent.parent / "release_check"
        out_dir.mkdir(exist_ok=True)
        (out_dir / "demos.json").write_text(json.dumps({"checkpoint": ck, "seeds": args.seeds, "summary": summary,
                                                        "episodes": per_ep}, indent=1, default=float) + "\n")
    print(f"[demos] -> release_check/demos.json beside both checkpoints")
    return 0


# ---- memory (C) ----------------------------------------------------------------------------------------------

PHASES = ("approach", "grasp", "carry", "release", "other")
HALF_S_TICKS = 7                    # +- 0.5 s at 15 Hz
CL_RUN = "results/piper_cl/piper_grape_carrot__gpm_projected_adam_e99__seed0"


def close_tick(command_m: np.ndarray) -> int | None:
    """As piper_relight_check.close_onset, on the recorded command: after it was wider than 60 mm, the first tick
    10 mm below its widest opening so far."""
    g = np.asarray(command_m) * 1000.0
    wide = np.where(g > 60.0)[0]
    if not len(wide):
        return None
    below = np.where(g[wide[0]:] < np.maximum.accumulate(g[wide[0]:]) - 10.0)[0]
    return int(wide[0] + below[0]) if len(below) else None


def phase_of(t: int, close: int | None, t30: int | None) -> int:
    """Each window (by its start tick) in exactly one phase: release (t30 +- 0.5 s) before grasp (close +- 0.5 s),
    then approach (the 2 s before the grasp window), carry (between grasp and release windows), other."""
    if t30 is not None and abs(t - t30) <= HALF_S_TICKS:
        return PHASES.index("release")
    if close is not None and abs(t - close) <= HALF_S_TICKS:
        return PHASES.index("grasp")
    if close is not None and close - 30 <= t < close - HALF_S_TICKS:
        return PHASES.index("approach")
    if close is not None and t > close + HALF_S_TICKS and (t30 is None or t < t30 - HALF_S_TICKS):
        return PHASES.index("carry")
    return PHASES.index("other")


def phase_capture_class():
    """ActivationCapture that also splits every selected row's Gram by the phase of the window it came from.

    The parent does its accumulation unchanged (same position draws, same order), so its Grams are the original
    capture's; the per-phase Grams are built from the very rows the parent selected and sum to them."""
    from flowcl.analysis.hooks import KIND_STATE, ActivationCapture

    class PhaseCapture(ActivationCapture):
        PHASE_IDS: np.ndarray = np.zeros(0, int)     # per dataset index, set before the capture
        BATCH_SIZE: int = 0

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            type(self).LAST = self                    # capture_task_grams returns only the accumulators
            self._calls, self._ids, self._stash = 0, None, None
            self.phase_gram = {n: {v: [torch_zeros(acc.d_in) for _ in PHASES] for v in acc.views}
                               for n, acc in self.accumulators.items()}
            self.phase_n = {n: {v: [0] * len(PHASES) for v in acc.views} for n, acc in self.accumulators.items()}

        def batch_context(self, s, action_mask=None):
            start = self._calls * self.BATCH_SIZE
            self._ids = self.PHASE_IDS[start:start + int(s.shape[0])]
            self._calls += 1
            return super().batch_context(s, action_mask)

        def _select(self, eligible):
            b, t = super()._select(eligible)
            if self._stash is not None:
                self._stash.append((b, t))
            return b, t

        def _accumulate(self, layer, acc, x):
            self._stash = []
            super()._accumulate(layer, acc, x)
            stash, self._stash = self._stash, None
            x2 = x.unsqueeze(1) if layer.kind == KIND_STATE else x
            for view, (b, t) in zip(acc.views, stash):
                if b.numel() == 0:
                    continue
                import torch
                rows = x2[b.to(x2.device), t.to(x2.device)].to("cpu", torch.float64)
                ph = torch.from_numpy(self._ids[b.numpy()])
                for k in range(len(PHASES)):
                    sel = ph == k
                    if bool(sel.any()):
                        part = rows[sel]
                        self.phase_gram[layer.name][view][k].addmm_(part.T, part)
                        self.phase_n[layer.name][view][k] += int(part.shape[0])

    return PhaseCapture


def torch_zeros(d: int):
    import torch
    return torch.zeros(d, d, dtype=torch.float64)


def phase_ids_for(dataset) -> np.ndarray:
    """The phase of every training window of a single-task dataset (by its start tick, :func:`phase_of`)."""
    phase_ids = np.empty(len(dataset), int)
    starts = {}
    for i in range(len(dataset)):
        idx = dataset._index[i]
        if idx.episode_idx not in starts:
            cmd = dataset.episodes[idx.episode_idx].action[:, 6]
            starts[idx.episode_idx] = (close_tick(cmd), release_tick(cmd))
        phase_ids[i] = phase_of(idx.t, *starts[idx.episode_idx])
    print(f"[memory] {len(dataset)} windows by phase: "
          + ", ".join(f"{p} {int((phase_ids == k).sum())}" for k, p in enumerate(PHASES)), flush=True)
    return phase_ids


def capture_phase_grams(policy, dataset, phase_ids, ns: str, task_key: str, task_idx: int, windows: int, device):
    """GPM's own memory capture of task ``task_idx`` (its config and seeds, GPM._update_memory), split by phase."""
    from flowcl.experiments import gate2
    from flowcl.utils.seeding import derive_seed

    cfg = gate2.load_subspace_config(ROOT / "configs/analysis/subspace.yaml")
    PhaseCapture = phase_capture_class()
    PhaseCapture.PHASE_IDS, PhaseCapture.BATCH_SIZE = phase_ids, int(cfg.batch_size)
    original = gate2.ActivationCapture
    gate2.ActivationCapture = PhaseCapture
    try:
        capture = gate2.capture_task_grams(
            policy, dataset, cfg, device,
            probe_seed=derive_seed(ns, f"gpm_memory_probe::{task_key}", task_idx),
            capture_seed=derive_seed(ns, f"gpm_memory::{task_key}", task_idx))
    finally:
        gate2.ActivationCapture = original
    if capture.n_windows != windows:
        raise SystemExit(f"capture visited {capture.n_windows} windows, the log says {windows}")
    return cfg, capture, PhaseCapture.LAST


def cmd_memory(args) -> int:
    if args.task == "carrot":
        return memory_carrot(args)
    import torch
    from flowcl.analysis.projection_diagnostics import output_change
    from flowcl.analysis.subspace import captured_energy_fraction, extend_basis, load_bases
    from flowcl.data.tasks import TaskRef
    from flowcl.train.checkpoint import load_checkpoint
    from flowcl.train.pipeline import build_dataset

    run = ROOT / CL_RUN
    log0 = json.loads((run / "method/gpm_logs_task0.json").read_text())
    ns, task_key = log0["seed_namespace_run_id"], log0["task_key"]
    stored, _ = load_bases(run / "method/memory_task0.pt")
    device = torch.device(args.device)
    s0 = load_checkpoint(run / "checkpoints/stage0.pt", device=device)
    s1 = load_checkpoint(run / "checkpoints/stage1.pt", device=torch.device("cpu"))
    dataset = build_dataset([TaskRef.from_key(task_key)], s0.spec, s0.stats, n_demos=114)
    if len(dataset) != log0["capture_windows"]:
        raise SystemExit(f"{len(dataset)} windows, the stage-0 capture visited {log0['capture_windows']}")
    phase_ids = phase_ids_for(dataset)
    cfg, capture, pcap = capture_phase_grams(s0.policy, dataset, phase_ids, ns, task_key, 0,
                                             log0["capture_windows"], device)

    w1 = {e.name: e.module.weight.detach().to("cpu", torch.float64) for e in s1.policy.projectable_layers()}
    layers, problems = {}, []
    for entry in s0.policy.projectable_layers():
        name = entry.name
        view = capture.primary_view(name)
        K = capture.accumulators[name].gram[view]
        Kp = pcap.phase_gram[name][view]
        logged = log0["memory"][name]
        # validation: the rebuilt 0.95 basis against the stored one and the logged coverage
        M95, info95 = extend_basis(None, K, 0.95, name, neg_tol=cfg.neg_tol, rank_tol=cfg.rank_tol)
        S = stored[name].basis(0.95).to(torch.float64)
        P_new, P_old = M95 @ M95.T, S @ S.T
        proj_err = float(torch.linalg.norm(P_new - P_old) / max(float(torch.linalg.norm(P_old)), 1e-300))
        sum_err = float(torch.linalg.norm(sum(Kp) - K) / max(float(torch.linalg.norm(K)), 1e-300))
        cov = float(info95["captured_energy_fraction"])
        ok = (M95.shape[1] == S.shape[1] and proj_err <= 1e-3 and abs(cov - logged["captured_energy_fraction"]) <= 1e-6
              and sum_err <= 1e-9 and view == logged["view"])
        if not ok:
            problems.append(f"{name}: rank {M95.shape[1]} vs {S.shape[1]}, projector {proj_err:.1e}, coverage "
                            f"{cov:.6f} vs {logged['captured_energy_fraction']:.6f}, phase sum {sum_err:.1e}, "
                            f"view {view} vs {logged['view']}")
        M99, info99 = extend_basis(None, K, 0.99, name, neg_tol=cfg.neg_tol, rank_tol=cfg.rank_tol)
        W0 = entry.module.weight.detach().to("cpu", torch.float64)
        D = w1[name] - W0
        per = {}
        for k, phase in enumerate(PHASES):
            tr = float(torch.trace(Kp[k]))
            if tr <= 0:
                per[phase] = None
                continue
            per[phase] = {"n": pcap.phase_n[name][view][k], "input_energy": tr,
                          "captured_95": captured_energy_fraction(M95, Kp[k]),
                          "captured_99": captured_energy_fraction(M99, Kp[k]),
                          "change_per_input_energy": output_change(D, W0, Kp[k])["energy"] / tr}
        layers[name] = {"view": view, "d_in": int(K.shape[0]), "rank_95": int(M95.shape[1]),
                        "rank_99": int(M99.shape[1]), "coverage_95": cov, "projector_err": proj_err,
                        "phase_sum_err": sum_err, "phases": per}
    print(f"[memory] rebuilt stage-0 memory: {len(layers) - len(problems)} of {len(layers)} layers match the stored "
          f"basis and the logged coverage" + (f"; MISMATCH:\n  " + "\n  ".join(problems[:10]) if problems else ""),
          flush=True)

    # summary over layers whose release phase has samples
    def frac(name, phase, key):
        v = layers[name]["phases"].get(phase)
        return None if v is None else v[key]
    names = [n for n in layers if all(layers[n]["phases"].get(p) for p in ("approach", "carry", "release"))]
    lower = [n for n in names if frac(n, "release", "captured_95") <= min(frac(n, "carry", "captured_95"),
                                                                          frac(n, "approach", "captured_95")) - 0.05]
    top_change = [n for n in names if max((p for p in PHASES if layers[n]["phases"].get(p)),
                                          key=lambda p: frac(n, p, "change_per_input_energy")) == "release"]
    med = {p: {k: float(np.median([frac(n, p, k) for n in names if layers[n]["phases"].get(p)]))
               for k in ("captured_95", "captured_99")} for p in PHASES}
    rel_change = {p: float(np.median([frac(n, p, "change_per_input_energy") / frac(n, "carry", "change_per_input_energy")
                                      for n in names if layers[n]["phases"].get(p)
                                      and frac(n, "carry", "change_per_input_energy") > 0])) for p in PHASES}
    summary = {"layers": len(layers), "validated": len(layers) - len(problems), "problems": problems,
               "compared_layers": len(names), "release_5pt_below_carry_and_approach": len(lower),
               "release_highest_change": len(top_change), "median_captured": med,
               "median_change_relative_to_carry": rel_change,
               "mechanism_supported": bool(not problems and len(lower) > len(names) / 2
                                           and len(top_change) > len(names) / 2)}
    print(f"[memory] median captured fraction by phase (0.95 / 0.99 basis): " + "  ".join(
        f"{p} {v['captured_95']:.3f}/{v['captured_99']:.3f}" for p, v in med.items()))
    print(f"[memory] release >= 5 points below carry and approach at 0.95: {len(lower)} of {len(names)} layers; "
          f"carrot's change per unit input energy highest on release: {len(top_change)} of {len(names)}")
    print(f"[memory] median change per unit input energy relative to carry: "
          + "  ".join(f"{p} {v:.2f}" for p, v in rel_change.items()))
    print(f"[memory] mechanism supported: {summary['mechanism_supported']}")
    out = run / "release_check" / "memory.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"seed_namespace": ns, "task_key": task_key, "phase_windows":
                               {p: int((phase_ids == k).sum()) for k, p in enumerate(PHASES)},
                               "summary": summary, "layers": layers}, indent=1, default=float) + "\n")
    print(f"[memory] -> {out}")
    return 0 if not problems else 1


# ---- memory, carrot (5 Dec): carrot's memory as sausage found it, and sausage's change on carrot's inputs --------
#
# The pair check (4 Dec) found GPM's carrot release deferred after sausage on carrot's held-out demos, and carrot's
# probe loss rose steadily through the sausage stage. GPM trained sausage in the complement of memory_task1 (grape's
# 0.95 basis extended with carrot's 0.99), so sausage reaches carrot only through the part of carrot's inputs outside
# that memory (the residual). Per layer and phase of carrot's 103 training demos, on stage1 (the model the memory was
# captured from, GPM's own capture and seeds, rebuilt and checked against memory_task1 and its log):
#     residual       1 - the share of the phase's input energy inside memory_task1
#     change         tr(D K_phase D^T) / tr K_phase, D = sausage's stage2 - stage1 weights; D must lie in the
#                    complement of memory_task1 (its sandwiched form, a check that the memory is the one in force)
#     at 0.999       the residual had carrot been kept at 0.999 instead of 0.99, and what that memory would cost
# Fixed before the run, over the layers with approach, carry and release samples:
#     under-covered  release's residual > 1e-6 and >= 2 x the larger of carry's and approach's
#     most changed   release has the largest change per unit input energy of the phases
#     readings       both in more than half the layers: the rare-event mechanism (fix: weight the release in the
#                    memory); neither: a general leak (fix: replay the earlier tasks during the new one); one of the
#                    two: reported as it is.

RESIDUAL_RATIO = 2.0
RESIDUAL_FLOOR = 1e-6
HIGHER_EPS = 0.999
FREE_SPACE_RTOL = 1e-3
CARROT_DEMOS = 103                 # configs/curriculum/piper_grape_carrot.yaml


def rebuild_problem(M_prev, K, Kp: list, M_stored, logged: dict, view: str, name: str, neg_tol: float,
                    rank_tol) -> tuple[object, str | None]:
    """Rebuild a task's memory extension from its Gram and compare it with the stored memory and its log.

    Returns the rebuilt basis and ``None``, or a description of every mismatch."""
    import torch
    from flowcl.analysis.subspace import extend_basis

    M_re, info = extend_basis(M_prev, K, logged["target_fraction"], name, neg_tol=neg_tol, rank_tol=rank_tol)
    P_re, P_st = M_re @ M_re.T, M_stored @ M_stored.T
    proj_err = float(torch.linalg.norm(P_re - P_st) / max(float(torch.linalg.norm(P_st)), 1e-300))
    sum_err = float(torch.linalg.norm(sum(Kp) - K) / max(float(torch.linalg.norm(K)), 1e-300))
    cov_err = abs(float(info["captured_energy_fraction"]) - logged["captured_energy_fraction"])
    prev_err = abs(float(info.get("proj_energy_fraction", 0.0)) - logged.get("proj_energy_fraction", 0.0))
    ok = (M_re.shape[1] == M_stored.shape[1] and proj_err <= 1e-3 and cov_err <= 1e-6 and prev_err <= 1e-6
          and sum_err <= 1e-9 and view == logged["view"])
    if ok:
        return M_re, None
    return M_re, (f"{name}: rank {M_re.shape[1]} vs {M_stored.shape[1]}, projector {proj_err:.1e}, coverage "
                  f"{cov_err:.1e}, already-in-memory {prev_err:.1e}, phase sum {sum_err:.1e}, view {view} vs "
                  f"{logged['view']}")


def carrot_memory_reading(layers: dict) -> dict:
    """The fixed reading over the layers whose approach, carry and release phases have samples."""
    names = [n for n, L in layers.items() if all(L["phases"].get(p) for p in ("approach", "carry", "release"))]

    def ph(n, p):
        return layers[n]["phases"][p]

    def residual(n, p):
        return 1.0 - ph(n, p)["captured_memory"]

    under = [n for n in names if residual(n, "release") > RESIDUAL_FLOOR
             and residual(n, "release") >= RESIDUAL_RATIO * max(residual(n, "carry"), residual(n, "approach"))]
    top = [n for n in names if max((p for p in PHASES if layers[n]["phases"].get(p)),
                                   key=lambda p: ph(n, p)["change_per_input_energy"]) == "release"]
    u, t = len(under) > len(names) / 2, len(top) > len(names) / 2
    reading = {(True, True): "rare-event mechanism: the release is under-covered and most changed "
                             "(fix: weight the release in the memory)",
               (False, False): "general leak: no release-specific coverage or change "
                               "(fix: replay the earlier tasks during the new one)",
               (True, False): "the release is under-covered, but sausage's change is not concentrated on it",
               (False, True): "the release is most changed, although covered like the other phases"}[(u, t)]

    def med(key, p, f=lambda v: v):
        vals = [f(ph(n, p)[key]) for n in names if layers[n]["phases"].get(p)]
        return float(np.median(vals)) if vals else None

    rel_change = {}
    for p in PHASES:
        vals = [ph(n, p)["change_per_input_energy"] / ph(n, "carry")["change_per_input_energy"] for n in names
                if layers[n]["phases"].get(p) and ph(n, "carry")["change_per_input_energy"] > 0]
        rel_change[p] = float(np.median(vals)) if vals else None
    return {"compared_layers": len(names), "release_under_covered": len(under), "release_most_changed": len(top),
            "reading": reading,
            "median_residual_memory": {p: med("captured_memory", p, lambda v: 1.0 - v) for p in PHASES},
            "median_residual_999": {p: med("captured_999", p, lambda v: 1.0 - v) for p in PHASES},
            "median_in_grape_memory": {p: med("captured_prev", p) for p in PHASES},
            "median_change_relative_to_carry": rel_change}


def memory_carrot(args) -> int:
    import hashlib

    import torch
    from flowcl.analysis.projection_diagnostics import output_change
    from flowcl.analysis.subspace import captured_energy_fraction, extend_basis, load_bases
    from flowcl.data.tasks import TaskRef
    from flowcl.train.checkpoint import load_checkpoint
    from flowcl.train.pipeline import build_dataset

    run = ROOT / CL_RUN
    stage2 = args.stage2 if args.stage2.is_absolute() else ROOT / args.stage2
    after_run = stage2.parent.parent
    log = json.loads((run / "method/gpm_logs_task1.json").read_text())
    ns, task_key = log["seed_namespace_run_id"], log["task_key"]
    if task_key != f"piper/{CARROT_TASK}":
        raise SystemExit(f"task 1 of {CL_RUN} is {task_key}, not carrot")

    def sha(p):
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()

    resume = json.loads((after_run / "resume.json").read_text())
    if resume["sha256"] != sha(run / "checkpoints/stage1.pt") or resume["start_stage"] != 2:
        raise SystemExit(f"{after_run.name} did not resume at stage 2 from {CL_RUN}'s stage1.pt")
    if resume["method_state"]["sha256"] != sha(run / "method/memory_task1.pt"):
        raise SystemExit(f"{after_run.name} restored another memory than {CL_RUN}'s memory_task1.pt")
    prev, _ = load_bases(run / "method/memory_task0.pt")
    stored, _ = load_bases(run / "method/memory_task1.pt")
    device = torch.device(args.device)
    s1 = load_checkpoint(run / "checkpoints/stage1.pt", device=device)
    s2 = load_checkpoint(stage2, device=torch.device("cpu"))
    dataset = build_dataset([TaskRef.from_key(task_key)], s1.spec, s1.stats, n_demos=CARROT_DEMOS)
    if len(dataset) != log["capture_windows"]:
        raise SystemExit(f"{len(dataset)} windows, the stage-1 capture visited {log['capture_windows']}")
    phase_ids = phase_ids_for(dataset)
    cfg, capture, pcap = capture_phase_grams(s1.policy, dataset, phase_ids, ns, task_key, 1,
                                             log["capture_windows"], device)

    w2 = {e.name: e.module.weight.detach().to("cpu", torch.float64) for e in s2.policy.projectable_layers()}
    layers, problems = {}, []
    for entry in s1.policy.projectable_layers():
        name = entry.name
        view = capture.primary_view(name)
        K = capture.accumulators[name].gram[view]
        Kp = pcap.phase_gram[name][view]
        M_prev = prev[name].vectors.to(torch.float64)
        M = stored[name].vectors.to(torch.float64)
        _, problem = rebuild_problem(M_prev, K, Kp, M, log["memory"][name], view, name, cfg.neg_tol, cfg.rank_tol)
        if problem:
            problems.append(problem)
        M_hi, _ = extend_basis(M_prev, K, HIGHER_EPS, name, neg_tol=cfg.neg_tol, rank_tol=cfg.rank_tol)
        W1 = entry.module.weight.detach().to("cpu", torch.float64)
        D = w2[name] - W1
        P = torch.eye(M.shape[0], dtype=torch.float64) - M @ M.T
        whole = output_change(D, W1, K, P)
        free_err = abs(whole["energy"] - whole["sandwiched"]) / max(whole["energy"], 1e-300)
        if free_err > FREE_SPACE_RTOL:
            problems.append(f"{name}: sausage's change is not in the free space of memory_task1 ({free_err:.1e})")
        per = {}
        for k, phase in enumerate(PHASES):
            tr = float(torch.trace(Kp[k]))
            if tr <= 0:
                per[phase] = None
                continue
            per[phase] = {"n": pcap.phase_n[name][view][k], "input_energy": tr,
                          "captured_prev": captured_energy_fraction(M_prev, Kp[k]),
                          "captured_memory": captured_energy_fraction(M, Kp[k]),
                          "captured_999": captured_energy_fraction(M_hi, Kp[k]),
                          "change_per_input_energy": output_change(D, W1, Kp[k])["energy"] / tr}
        layers[name] = {"view": view, "d_in": int(K.shape[0]), "rank_memory": int(M.shape[1]),
                        "rank_999": int(M_hi.shape[1]), "change_relative": whole["relative"],
                        "free_space_err": free_err, "phases": per}
    print(f"[memory] carrot: {len(layers) - len(problems)} of {len(layers)} layers rebuilt as stored, with "
          f"sausage's change in their free space" + ("; MISMATCH:\n  " + "\n  ".join(problems[:10]) if problems
                                                    else ""), flush=True)
    summary = carrot_memory_reading(layers)
    d_in = sum(v["d_in"] for v in layers.values())
    summary.update({"layers": len(layers), "problems": problems,
                    "capacity_memory": sum(v["rank_memory"] for v in layers.values()) / d_in,
                    "capacity_999": sum(v["rank_999"] for v in layers.values()) / d_in})
    print("[memory] median residual outside memory_task1 by phase: "
          + "  ".join(f"{p} {v:.4f}" for p, v in summary["median_residual_memory"].items() if v is not None))
    print("[memory] median residual had carrot been kept at 0.999: "
          + "  ".join(f"{p} {v:.4f}" for p, v in summary["median_residual_999"].items() if v is not None)
          + f"  (capacity {summary['capacity_memory']:.2f} -> {summary['capacity_999']:.2f})")
    print("[memory] median change per unit input energy relative to carry: "
          + "  ".join(f"{p} {v:.2f}" for p, v in summary["median_change_relative_to_carry"].items() if v is not None))
    print(f"[memory] release under-covered in {summary['release_under_covered']} and most changed in "
          f"{summary['release_most_changed']} of {summary['compared_layers']} layers")
    print(f"[memory] reading: {summary['reading']}")
    out = after_run / "release_check" / "memory_carrot.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"seed_namespace": ns, "task_key": task_key, "memory_run": CL_RUN,
                               "stage2": str(stage2.relative_to(ROOT)) if stage2.is_relative_to(ROOT) else str(stage2),
                               "phase_windows": {p: int((phase_ids == k).sum()) for k, p in enumerate(PHASES)},
                               "summary": summary, "layers": layers}, indent=1, default=float) + "\n")
    print(f"[memory] -> {out}")
    return 0 if not problems else 1


# ---- swap: which input of the 2 Dec observations delays the opening ------------------------------------------
#
# The policy sees the front image, the wrist image and the state (6 joints + gripper width), one frame, no history.
# Each 2 Dec holding request below SWAP_Z_MM (D, the anchor) is paired with the nearest 30 Nov request of the same
# scene (N, the partner) by end-effector x, y, z, and both models are sampled on every combination of the two
# requests' inputs, plus D images recoloured to N's LAB statistics and D states with one part from N. The secondary
# set mirrors it from 30 Nov anchors. Positive contrasts always mean the 30 Nov input favours an executed opening.

SWAP_Z_MM = 150.0
NEAR_MM = 15.0
NEAR_FAR_SCENES = (7, 23, 70)
LEVEL_DAY = {"D": "gpm", "N": "shift8"}        # 2 Dec observations are GPM's runs, 30 Nov ones shift8's
FACTORS = ("front", "wrist", "state")
FACTORIAL = tuple("".join(c) for c in itertools.product("DN", repeat=3))   # (front, wrist, state)
STATE_PARTS = {"j6": (5,), "gripper": (6,), "j1_5": (0, 1, 2, 3, 4)}
CLASSES = ("executed", "late", "never", "early_only")
SWAP_MODELS = ("gpm", "shift8")                 # GPM is read first (the larger gap); shift8 by the same rules
BORDERLINE_M = 1e-5                             # replay-gate disagreements allowed only this close to the threshold


def served_state(served: dict, run: Path, r: dict) -> np.ndarray:
    hits = served.get((r["seq"], r["seed"]), [])
    if len(hits) != 1:
        raise SystemExit(f"{run.name} seq {r['seq']}: {len(hits)} server-log matches for (seq, seed)")
    return np.asarray(hits[0]["state"], np.float32)


def swap_requests(level: str, plates: dict) -> dict[int, list[dict]]:
    """One day's post-entry holding requests below SWAP_Z_MM, per scene: the replay's selection, with the state the
    server received, the logged executed p range and the run's threshold."""
    day = LEVEL_DAY[level]
    served, _ = served_requests(day)
    out = {}
    for run in select_runs(day):
        L = load_run(run)
        ep = int(L["meta"]["initial_condition"]["episode_index"])
        sr = scene_requests(L, plates[ep])
        h = sr["hold"]
        reqs = []
        for i, r in sr["scored"]:
            if not float(r["end_pose"][2]) < SWAP_Z_MM:
                continue
            reqs.append({"level": level, "ep": ep, "run": run, "seq": int(r["seq"]), "seed": r["seed"],
                         "key": f"{level}:{ep}:{r['seq']}", "end_pose": np.asarray(r["end_pose"], np.float64),
                         "state": served_state(served, run, r), "p": executed_range(L["ticks"], i),
                         "threshold_m": float(h["threshold_m"]), "held_m": float(h["held_m"])})
        out[ep] = reqs
    return out


def nearest(xa, xb) -> tuple[np.ndarray, np.ndarray]:
    """For each row of xa, the index of the nearest row of xb (Euclidean; the first on a tie) and its distance."""
    xa, xb = np.asarray(xa, np.float64), np.asarray(xb, np.float64)
    d = np.linalg.norm(xa[:, None, :] - xb[None, :, :], axis=2)
    idx = d.argmin(axis=1)
    return idx, d[np.arange(len(idx)), idx]


def build_pairs(anchors: dict, partners: dict) -> list[dict]:
    """Each anchor with the nearest partner of the same scene by end-effector x, y, z (mm); scenes without
    requests on either side are left out."""
    pairs = []
    for ep in sorted(anchors):
        A, B = anchors[ep], partners.get(ep, [])
        if not A or not B:
            continue
        idx, dist = nearest([a["end_pose"][:3] for a in A], [b["end_pose"][:3] for b in B])
        pairs += [{"ep": ep, "a": a, "b": B[j], "dist_mm": float(d)} for a, j, d in zip(A, idx, dist)]
    return pairs


def cell_keys(a: dict, b: dict) -> dict[str, tuple]:
    """The inputs of every cell of one pair, as cache keys
    (front source, front colour donor, wrist source, wrist colour donor, state source, state part, part donor)."""
    if a["level"] == b["level"]:
        raise ValueError("a pair needs one request of each day")
    src = {a["level"]: a["key"], b["level"]: b["key"]}
    out = {cell: (src[cell[0]], None, src[cell[1]], None, src[cell[2]], None, None) for cell in FACTORIAL}
    ak, bk = a["key"], b["key"]
    out["col_front"] = (ak, bk, ak, None, ak, None, None)
    out["col_wrist"] = (ak, None, ak, bk, ak, None, None)
    out["col_both"] = (ak, bk, ak, bk, ak, None, None)
    for part in STATE_PARTS:
        out[f"split_{part}"] = (ak, None, ak, None, ak, part, bk)
    return out


def native_key(r: dict) -> tuple:
    return (r["key"], None, r["key"], None, r["key"], None, None)


def compose_state(base: np.ndarray, donor: np.ndarray | None, part: str | None) -> np.ndarray:
    out = np.array(base, np.float32, copy=True)
    if part is not None:
        idx = list(STATE_PARTS[part])
        out[idx] = np.asarray(donor, np.float32)[idx]
    return out


# colour: Reinhard's transfer, per LAB channel, statistics over the pixels the policy sees

def keep_mask(obs, camera: str, hw: tuple[int, int]) -> np.ndarray:
    """True where the policy sees the recorded frame (outside the camera's mask polygons, inside its crop)."""
    import cv2
    keep = np.ones(hw, np.uint8)
    for poly in obs.masks_for(camera):
        cv2.fillPoly(keep, [np.asarray(poly, np.int32)], 0)
    crop = obs.crop_for(camera)
    if crop:
        inside = np.zeros(hw, np.uint8)
        cv2.fillPoly(inside, [np.asarray(crop, np.int32)], 1)
        keep &= inside
    return keep.astype(bool)


def to_lab(rgb: np.ndarray) -> np.ndarray:
    import cv2
    return cv2.cvtColor(np.asarray(rgb, np.float32) / 255.0, cv2.COLOR_RGB2LAB)


def from_lab(lab: np.ndarray) -> np.ndarray:
    import cv2
    rgb = cv2.cvtColor(np.asarray(lab, np.float32), cv2.COLOR_LAB2RGB)
    return np.rint(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)


def lab_moments(lab: np.ndarray, keep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    px = np.asarray(lab, np.float64)[keep]
    return px.mean(axis=0), px.std(axis=0)


def transfer_moments(lab: np.ndarray, src: tuple, ref: tuple) -> np.ndarray:
    """Every pixel's (x - mean_src) * std_ref / std_src + mean_ref, per channel."""
    (ms, ss), (mr, sr) = src, ref
    return (np.asarray(lab, np.float64) - ms) * (sr / np.maximum(ss, 1e-12)) + mr


def recolour(rgb: np.ndarray, keep: np.ndarray, ref: tuple) -> np.ndarray:
    """A uint8 frame with its seen pixels' LAB mean and std moved to ``ref``'s."""
    lab = to_lab(rgb)
    return from_lab(transfer_moments(lab, lab_moments(lab, keep), ref))


# sampling and scoring

def sample_seeds(svc, frames: dict, state: np.ndarray, seeds: list[int]) -> np.ndarray:
    """(len(seeds), H) gripper targets (m) in one batch. Row k's noise is what ``Generator().manual_seed(seeds[k])``
    gives a single request (draw_with_generator samples (1, H, D) on the CPU), so it equals ``svc.sample`` per seed
    up to batched arithmetic."""
    import torch
    n = len(seeds)
    H, D = svc.spec.action.chunk_horizon, svc.spec.d_action
    noise = torch.cat([torch.randn((1, H, D), generator=torch.Generator().manual_seed(int(s))) for s in seeds])
    batch = {"images": {c: torch.from_numpy(np.ascontiguousarray(frames[c])[None]).to(svc.device).repeat(n, 1, 1, 1)
                        for c in svc.spec.cameras},
             "state": torch.from_numpy(svc.stats.normalize_state(np.repeat(np.asarray(state, np.float32)[None], n, 0)))
             .to(svc.device),
             "language": [svc.task.language] * n}
    with svc.lock, torch.no_grad():
        chunk = svc.policy.sample(batch, noise=noise.to(svc.device))
        if svc.device.type == "cuda":
            torch.cuda.synchronize(svc.device)
    return svc.stats.denormalize_action(chunk.float().cpu().numpy())[..., 6]


def sample_unbatched(svc, frames: dict, state: np.ndarray, seeds: list[int]) -> np.ndarray:
    import torch
    return np.stack([svc.sample(frames, state, torch.Generator().manual_seed(int(s)))[:, 6] for s in seeds])


def classify(g: np.ndarray, threshold: float, p_range) -> tuple[float, int]:
    """(the executed maximum, the class index in CLASSES): executed = passes the threshold within the executed
    interval; late = passes it only later in the plan; never = not within the 16 ticks; early_only = only at tick 0
    (before the executed interval)."""
    em = executed_max(g, *p_range)
    if em > threshold:
        return em, 0
    on = onset_tick(g, threshold)
    if on is None:
        return em, 2
    return em, 1 if on >= 1 else 3


# statistics

def scene_matrix(pair_scene: np.ndarray, values: np.ndarray, scenes: list) -> np.ndarray:
    """(scenes, seeds): per scene and seed, the mean over that scene's pairs."""
    return np.stack([np.asarray(values, np.float64)[pair_scene == s].mean(axis=0) for s in scenes])


def make_draws(n_scenes: int, n_seeds: int, reps: int = 4000, seed: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """One set of bootstrap draws shared by every contrast: scenes with replacement, and within each drawn scene
    the seeds with replacement (cells share seeds, so the draw pairs them)."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_scenes, (reps, n_scenes)), rng.integers(0, n_seeds, (reps, n_scenes, n_seeds))


def bootstrap_contrast(V: np.ndarray, draws) -> dict:
    """Mean over scenes of the per-scene mean over seeds of V (scenes, seeds), with a 95 % percentile interval.
    ``bootstrap_paired`` is the case V = a - b with draws of its own."""
    V = np.asarray(V, np.float64)
    sc, sd = draws
    boots = V[sc[..., None], sd].mean(axis=(1, 2))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"diff": float(V.mean()), "lo": float(lo), "hi": float(hi), "scenes": int(V.shape[0])}


def _cell_with(levels: dict) -> str:
    return "".join(levels.get(f, "D") for f in FACTORS)


def _sign(cell: str, factors) -> int:
    out = 1
    for f in factors:
        out *= 1 if cell[FACTORS.index(f)] == "N" else -1
    return out


def swap_contrasts(anchor_level: str) -> dict[str, dict[str, float]]:
    """Every contrast as {cell: coefficient}; positive = the 30 Nov input favours an executed opening.

    G      O(NNN) - O(DDD)
    R_F    a factor (or two, R_F+F') from N into DDD          (the add direction; read on the primary set)
    K_F    a factor (or two) from D into NNN, as O(NNN) - O(.) (the removal direction; read on the secondary set)
    M_F    main effect: (1/4) sum over cells of x_F O, x = +1 for N, -1 for D
    I_...  interactions: (1/4) sum of the product of the x's times O
    C_cam  colour: the anchor's images recoloured to the partner's statistics, against the anchor's native cell
    S_part one part of the state from the partner, against the native cell
    and the half tests X - 0.5 Y that the readings use."""
    c = {"G": {"NNN": 1.0, "DDD": -1.0}}
    groups = [(f,) for f in FACTORS] + list(itertools.combinations(FACTORS, 2))
    for grp in groups:
        name = "+".join(grp)
        c[f"R_{name}"] = {_cell_with({f: "N" for f in grp}): 1.0, "DDD": -1.0}
        c[f"K_{name}"] = {"NNN": 1.0, "".join("D" if f in grp else "N" for f in FACTORS): -1.0}
    for f in FACTORS:
        c[f"M_{f}"] = {cell: _sign(cell, (f,)) / 4.0 for cell in FACTORIAL}
    for grp in list(itertools.combinations(FACTORS, 2)) + [FACTORS]:
        c["I_" + "x".join(grp)] = {cell: _sign(cell, grp) / 4.0 for cell in FACTORIAL}
    native = anchor_level * 3
    sign = 1.0 if anchor_level == "D" else -1.0
    for cam in ("front", "wrist", "both"):
        c[f"C_{cam}"] = {f"col_{cam}": sign, native: -sign}
    for part in STATE_PARTS:
        c[f"S_{part}"] = {f"split_{part}": sign, native: -sign}
    X = "R" if anchor_level == "D" else "K"
    for grp in groups:
        name = "+".join(grp)
        c[f"{X}_{name}-0.5G"] = combine(c[f"{X}_{name}"], c["G"], -0.5)
    for cam, single in (("front", "front"), ("wrist", "wrist"), ("both", "front+wrist")):
        c[f"C_{cam}-0.5{X}"] = combine(c[f"C_{cam}"], c[f"{X}_{single}"], -0.5)
    for part in STATE_PARTS:
        c[f"S_{part}-0.5{X}_state"] = combine(c[f"S_{part}"], c[f"{X}_state"], -0.5)
    return c


def combine(a: dict, b: dict, w: float) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = out.get(k, 0.0) + w * v
    return out


def apply_combo(O: dict, combo: dict) -> np.ndarray:
    return sum(coef * np.asarray(O[cell], np.float64) for cell, coef in combo.items())


def _label(est: dict, half: str | None, name: str) -> str:
    if half is not None and est[half]["lo"] > 0:
        return "restores at least half"
    if est[name]["lo"] > 0:
        return "restores some"
    if est[name]["hi"] < 0:
        return "opposes"
    return "no"


def swap_readings(est: dict, anchor_level: str) -> dict:
    """The fixed readings from the contrasts' estimates ({diff, lo, hi}); see the plan of 2 Dec."""
    X = "R" if anchor_level == "D" else "K"
    out = {"direction": "add N into D" if anchor_level == "D" else "remove N from N (put D in)"}
    g = est["G"]
    if g["lo"] > 0:
        out["gap"] = "gap"
    else:
        out["gap"] = "matched gap reversed" if g["hi"] < 0 else "matched gap unresolved"
        return out
    out["single"] = {f: _label(est, f"{X}_{f}-0.5G", f"{X}_{f}") for f in FACTORS}
    half = [f for f in FACTORS if out["single"][f] == "restores at least half"]
    out["two_factor"] = {"+".join(p): _label(est, f"{X}_{'+'.join(p)}-0.5G", f"{X}_{'+'.join(p)}")
                         for p in itertools.combinations(FACTORS, 2)}
    if half:
        out["headline"] = "single: " + " and ".join(half)
    else:
        two = [p for p, v in out["two_factor"].items() if v == "restores at least half"]
        out["headline"] = ("two factors: " + ", ".join(two)) if two else "only the full observation"
    out["colour"] = {}
    for cam, single in (("front", "front"), ("wrist", "wrist"), ("both", "front+wrist")):
        if est[f"{X}_{single}"]["lo"] > 0:
            lab = _label(est, f"C_{cam}-0.5{X}", f"C_{cam}")
            out["colour"][cam] = {"restores at least half": "global colour restores at least half",
                                  "restores some": "global colour restores some",
                                  "opposes": "global colour opposes",
                                  "no": "not explained by global colour"}[lab]
        else:
            out["colour"][cam] = "not read (the camera swap is not clearly positive)"
    if est[f"{X}_state"]["lo"] > 0:
        out["state_parts"] = {p: _label(est, f"S_{p}-0.5{X}_state", f"S_{p}") for p in STATE_PARTS}
    else:
        out["state_parts"] = "not read (the state swap is not clearly positive)"
    return out


def transitions(native_cls: np.ndarray, cell_cls: np.ndarray, pair_scene: np.ndarray, scenes: list) -> dict:
    """Scene-weighted shares of (native class -> cell class) over pairs and seeds, and the two transitions that
    answer the delay question: late -> executed (of native late) and executed -> late (of native executed)."""
    n = len(CLASSES)
    mats, l2e, e2l = [], [], []
    for s in scenes:
        a, b = native_cls[pair_scene == s].ravel(), cell_cls[pair_scene == s].ravel()
        m = np.zeros((n, n))
        np.add.at(m, (a, b), 1.0)
        mats.append(m / max(len(a), 1))
        if (a == 1).any():
            l2e.append(float(np.mean(b[a == 1] == 0)))
        if (a == 0).any():
            e2l.append(float(np.mean(b[a == 0] == 1)))
    return {"matrix": np.mean(mats, axis=0).round(4).tolist(), "classes": list(CLASSES),
            "late_to_executed": float(np.mean(l2e)) if l2e else None, "late_scenes": len(l2e),
            "executed_to_late": float(np.mean(e2l)) if e2l else None, "executed_scenes": len(e2l)}


def cmd_swap(args) -> int:
    import time
    from flowcl.deploy.piper_server import decode_frame, video_roundtrip
    from flowcl.data.images import policy_frame
    from flowcl.data.piper_adapter import RECORDED_HW

    models = {"gpm": (GPM_CKPT, GRAPE_TASK), "shift8": (SHIFT8_CKPT, None)}
    crfs = {name: served_requests(name)[1] for name in SETS}
    if len(set(crfs.values())) != 1:
        raise SystemExit(f"the two days ran with different video CRFs {crfs}")
    crf = crfs["gpm"]
    svcs = {m: service(ck, task, crf, args.device) for m, (ck, task) in models.items()}
    spec = svcs["gpm"].spec
    if svcs["shift8"].spec.to_dict()["observation"] != spec.to_dict()["observation"]:
        raise SystemExit("the two checkpoints see the cameras differently; frames cannot be shared")
    seeds = list(range(args.seeds))
    draw = sample_unbatched if args.unbatched else sample_seeds

    plates = demo_plates(sorted({json.loads((r / "meta.json").read_text())["initial_condition"]["episode_index"]
                                 for name in SETS for r in select_runs(name)}))
    reqs_by_level = {lv: swap_requests(lv, plates) for lv in ("D", "N")}
    if args.scenes:
        reqs_by_level = {lv: {ep: v for ep, v in d.items() if ep in args.scenes} for lv, d in reqs_by_level.items()}
    sets = {}
    if args.set in ("primary", "both"):
        sets["primary"] = {"anchor": "D", "pairs": build_pairs(reqs_by_level["D"], reqs_by_level["N"])}
    if args.set in ("secondary", "both"):
        sets["secondary"] = {"anchor": "N", "pairs": build_pairs(reqs_by_level["N"], reqs_by_level["D"])}
    reqs = {r["key"]: r for d in reqs_by_level.values() for v in d.values() for r in v}
    for name, s in sets.items():
        print(f"[swap] {name}: {len(s['pairs'])} pairs in {len({p['ep'] for p in s['pairs']})} scenes, distance "
              f"p50 {np.median([p['dist_mm'] for p in s['pairs']]):.1f} mm", flush=True)

    keep = {c: keep_mask(spec.observation, c, RECORDED_HW) for c in spec.cameras}
    raw_cache, mom_cache, pf_cache = {}, {}, {}

    def raw(key, cam):
        if (key, cam) not in raw_cache:
            r = reqs[key]
            data = base64.b64encode((r["run"] / "frames" / f"{r['seq']}_{cam}.jpg").read_bytes()).decode("ascii")
            raw_cache[(key, cam)] = decode_frame(data, cam)
        return raw_cache[(key, cam)]

    def moments(key, cam):
        if (key, cam) not in mom_cache:
            mom_cache[(key, cam)] = lab_moments(to_lab(raw(key, cam)), keep[cam])
        return mom_cache[(key, cam)]

    def frame(key, cam, donor):
        if (key, cam, donor) not in pf_cache:
            rgb = raw(key, cam) if donor is None else recolour(raw(key, cam), keep[cam], moments(donor, cam))
            if crf is not None:
                rgb = video_roundtrip(rgb, crf)
            pf_cache[(key, cam, donor)] = policy_frame(rgb, cam, spec)
        return pf_cache[(key, cam, donor)]

    def inputs(key):
        f, fd, w, wd, s, part, donor = key
        state = compose_state(reqs[s]["state"], None if donor is None else reqs[donor]["state"], part)
        return {"front": frame(f, "front", fd), "wrist": frame(w, "wrist", wd)}, state

    # batched against per-seed sampling, once per model, before anything is counted
    first = next(iter(sets.values()))["pairs"][0]["a"]
    fr, st = inputs(native_key(first))
    batch_check = {m: float(np.abs(sample_seeds(svcs[m], fr, st, seeds) - sample_unbatched(svcs[m], fr, st, seeds)).max())
                   for m in SWAP_MODELS}
    print(f"[swap] batched vs per-seed sampling, max |difference| (m): {batch_check}", flush=True)
    if not args.unbatched and max(batch_check.values()) > 1e-4:
        raise SystemExit("batched sampling departs from per-seed sampling; rerun with --unbatched")

    # every distinct input, sampled once per model
    unique = []
    for s in sets.values():
        for p in s["pairs"]:
            p["cells"] = cell_keys(p["a"], p["b"])
            unique += list(p["cells"].values())
    natives = {native_key(r) for s in sets.values() for p in s["pairs"] for r in (p["a"], p["b"])}
    unique = list(dict.fromkeys(unique + sorted(natives, key=str)))
    traces = {m: {} for m in SWAP_MODELS}
    t0 = time.time()
    for n, key in enumerate(unique, 1):
        fr, st = inputs(key)
        for m in SWAP_MODELS:
            traces[m][key] = draw(svcs[m], fr, st, seeds).astype(np.float64)
        if n % 200 == 0 or n == len(unique):
            el = time.time() - t0
            print(f"[swap] sampled {n}/{len(unique)} inputs, {el / 60:.1f} min, eta {el / n * (len(unique) - n) / 60:.1f}"
                  f" min", flush=True)
        if n % 500 == 0:
            raw_cache.clear()

    # the replay gate: every native request, its own p range and threshold, against release_replay.json
    rep = json.loads((ROOT / OUT_DIR / "release_replay.json").read_text())
    rows = {(day, int(ep), int(r["seq"])): (sc, r) for day, scenes in rep["days"].items()
            for ep, sc in scenes.items() for r in sc["rows"]}
    gate = {"requests": 0, "compared": 0, "borderline": 0, "mismatches": [], "p_or_threshold_differs": []}
    for key in sorted(natives, key=str):
        r = reqs[key[0]]
        sc, row = rows[(LEVEL_DAY[r["level"]], r["ep"], r["seq"])]
        gate["requests"] += 1
        if (np.abs(np.asarray(row["p"]) - np.asarray(r["p"])).max() > 1e-9
                or abs(sc["threshold_mm"] / 1000.0 - r["threshold_m"]) > 1e-9):
            gate["p_or_threshold_differs"].append(r["key"])
        for m in SWAP_MODELS:
            ref = row[m]["opens"][:len(seeds)]
            for k_, g in enumerate(traces[m][key]):
                em = executed_max(g, *r["p"])
                gate["compared"] += 1
                if bool(em > r["threshold_m"]) != bool(ref[k_]):
                    if abs(em - r["threshold_m"]) <= BORDERLINE_M:
                        gate["borderline"] += 1
                    else:
                        gate["mismatches"].append([r["key"], m, k_, em, r["threshold_m"]])
    gate["pass"] = not gate["mismatches"] and not gate["p_or_threshold_differs"]
    print(f"[swap] replay gate: {gate['requests']} native requests, {gate['compared']} samples, "
          f"{len(gate['mismatches'])} mismatches, {gate['borderline']} borderline, "
          f"{len(gate['p_or_threshold_differs'])} p/threshold differences -> {'PASS' if gate['pass'] else 'FAIL'}",
          flush=True)

    # scoring and readings
    out = {"seeds": seeds, "video_crf": crf, "reps": args.reps, "batched": not args.unbatched,
           "batch_check_max_abs_m": batch_check, "gate": gate, "p_executed": P_EXECUTED, "sets": {}}
    for name, s in sets.items():
        pairs, anchor = s["pairs"], s["anchor"]
        native = anchor * 3
        cells = list(pairs[0]["cells"])
        scenes = sorted({p["ep"] for p in pairs})
        pair_scene = np.array([p["ep"] for p in pairs])
        draws = make_draws(len(scenes), len(seeds), args.reps)
        contrasts = swap_contrasts(anchor)
        res = {"anchor": anchor, "scenes": scenes, "models": {}}
        for m in SWAP_MODELS:
            ex = {c: np.zeros((len(pairs), len(seeds))) for c in cells}
            cl = {c: np.zeros((len(pairs), len(seeds)), int) for c in cells}
            rel = {c: np.zeros((len(pairs), len(seeds)), bool) for c in cells}
            alt = {c: np.zeros((len(pairs), len(seeds)), bool) for c in cells}
            for i, p in enumerate(pairs):
                thr, thr_b = p["a"]["threshold_m"], p["b"]["threshold_m"]
                for c, key in p["cells"].items():
                    supplied = float(inputs_state_width(key, reqs))
                    for k_, g in enumerate(traces[m][key]):
                        em, cls = classify(g, thr, P_EXECUTED)
                        ex[c][i, k_], cl[c][i, k_] = em, cls
                        rel[c][i, k_] = em > supplied + OPEN_MARGIN_M
                        alt[c][i, k_] = em > thr_b
            O = {c: scene_matrix(pair_scene, cl[c] == 0, scenes) for c in cells}
            O_alt = {c: scene_matrix(pair_scene, alt[c], scenes) for c in cells}
            est = {k: bootstrap_contrast(apply_combo(O, v), draws) for k, v in contrasts.items()}
            X = "R" if anchor == "D" else "K"
            sens_names = ["G"] + [k for k in contrasts if k.startswith(f"{X}_") and "-" not in k]
            sens = {k: bootstrap_contrast(apply_combo(O_alt, contrasts[k]), draws) for k in sens_names}
            readings = swap_readings(est, anchor)
            trans = {c: transitions(cl[native], cl[c], pair_scene, scenes) for c in cells if c != native}
            diag = {c: {"absolute_open": float(scene_matrix(pair_scene, cl[c] == 0, scenes).mean()),
                        "relative_open": float(scene_matrix(pair_scene, rel[c], scenes).mean()),
                        "disagree": float(scene_matrix(pair_scene, (cl[c] == 0) != rel[c], scenes).mean()),
                        "peak_minus_supplied_mm_p50": float(np.median(ex[c] - np.array(
                            [inputs_state_width(p["cells"][c], reqs) for p in pairs])[:, None]) * 1000.0)}
                    for c in cells}
            per_scene = {}
            for j, ep in enumerate(scenes):
                sel = [p for p in pairs if p["ep"] == ep]
                per_scene[ep] = {
                    "pairs": len(sel), "unique_partners": len({p["b"]["key"] for p in sel}),
                    "dist_mm_p50": float(np.median([p["dist_mm"] for p in sel])),
                    "dz_mm_p50": float(np.median([p["b"]["end_pose"][2] - p["a"]["end_pose"][2] for p in sel])),
                    "abs_dj6_rad_p50": float(np.median([abs(p["b"]["state"][5] - p["a"]["state"][5]) for p in sel])),
                    "dgripper_mm_p50": float(np.median([(p["b"]["state"][6] - p["a"]["state"][6]) * 1000.0
                                                        for p in sel])),
                    "cells": {c: float(O[c][j].mean()) for c in cells},
                    "contrasts": {k: float(apply_combo(O, contrasts[k])[j].mean()) for k in sens_names}}
            near_far = {}
            if anchor == "D":
                for ep in NEAR_FAR_SCENES:
                    if ep not in scenes:
                        continue
                    for side, test in (("near", lambda d: d <= NEAR_MM), ("far", lambda d: d > NEAR_MM)):
                        idx = [i for i, p in enumerate(pairs) if p["ep"] == ep and test(p["dist_mm"])]
                        if not idx:
                            continue
                        Oi = {c: (cl[c][idx] == 0).mean(axis=0)[None] for c in cells}
                        near_far.setdefault(ep, {})[side] = {
                            "pairs": len(idx), **{k: float(apply_combo(Oi, contrasts[k]).mean()) for k in sens_names}}
            res["models"][m] = {"estimates": est, "readings": readings, "sensitivity_partner_threshold": sens,
                                "transitions": trans, "gripper_diagnostic": diag, "per_scene": per_scene,
                                "near_far": near_far, "cells": {c: float(O[c].mean()) for c in cells}}
            print_swap(name, m, est, readings, trans, X)
        res["pairs"] = [{"ep": p["ep"], "anchor": p["a"]["key"], "partner": p["b"]["key"], "dist_mm": p["dist_mm"],
                         "d_xyz_mm": (p["b"]["end_pose"][:3] - p["a"]["end_pose"][:3]).round(2).tolist(),
                         "d_j6_rad": float(p["b"]["state"][5] - p["a"]["state"][5]),
                         "d_gripper_mm": float((p["b"]["state"][6] - p["a"]["state"][6]) * 1000.0),
                         "lab": {who: {c: [round(float(v), 3) for v in moments(p[who]["key"], c)[0]]
                                       for c in spec.cameras} for who in ("a", "b")}}
                        for p in pairs]
        out["sets"][name] = res

    tag = (f"_scenes{'-'.join(map(str, args.scenes))}" if args.scenes else "") + \
          (f"_seeds{args.seeds}" if args.seeds != 16 else "")
    path = ROOT / OUT_DIR / f"release_swap{tag}.json"
    path.write_text(json.dumps(out, indent=1, default=_json_default) + "\n")
    keys = {m: list(traces[m]) for m in SWAP_MODELS}
    np.savez_compressed(ROOT / OUT_DIR / f"release_swap_gripper{tag}.npz",
                        keys=np.array([json.dumps(k) for k in keys["gpm"]]),
                        **{m: np.stack([traces[m][k] for k in keys["gpm"]]) for m in SWAP_MODELS})
    print(f"[swap] -> {path}")
    return 0 if gate["pass"] else 1


def inputs_state_width(key: tuple, reqs: dict) -> float:
    """The gripper width the cell gave the policy (m)."""
    _, _, _, _, s, part, donor = key
    return float(compose_state(reqs[s]["state"], None if donor is None else reqs[donor]["state"], part)[6])


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def print_swap(name: str, m: str, est: dict, readings: dict, trans: dict, X: str) -> None:
    def f(k):
        e = est[k]
        return f"{e['diff']:+.3f} [{e['lo']:+.3f}, {e['hi']:+.3f}]"
    print(f"[swap] {name} / {m}: G {f('G')} -> {readings['gap']}", flush=True)
    if readings["gap"] != "gap":
        return
    for fac in FACTORS:
        print(f"[swap]   {X}_{fac} {f(f'{X}_{fac}')}  (- 0.5 G: {f(f'{X}_{fac}-0.5G')})  {readings['single'][fac]};"
              f"  M_{fac} {f(f'M_{fac}')}")
    for pair, lab in readings["two_factor"].items():
        print(f"[swap]   {X}_{pair} {f(f'{X}_{pair}')}  {lab}")
    print(f"[swap]   headline: {readings['headline']}")
    for cam, lab in readings["colour"].items():
        print(f"[swap]   colour {cam}: C {f(f'C_{cam}')}  {lab}")
    if isinstance(readings["state_parts"], dict):
        for part, lab in readings["state_parts"].items():
            print(f"[swap]   state part {part}: S {f(f'S_{part}')}  {lab}")
    else:
        print(f"[swap]   state parts: {readings['state_parts']}")
    for c in ("NDD", "DND", "DDN", "NND") if X == "R" else ("DNN", "NDN", "NND", "DDN"):
        t = trans.get(c)
        if t:
            print(f"[swap]   transitions to {c}: late->executed {t['late_to_executed']} ({t['late_scenes']} scenes), "
                  f"executed->late {t['executed_to_late']} ({t['executed_scenes']} scenes)")


# ---- pair: GPM before and after the third task (planned 3 Dec 2026) -----------------------------------------------

CARROT_TASK = "carrot_pot_trim2_ho10_336"
PAIR_STAGE2 = "results/piper_cl/piper_grape_carrot_sausage__gpm_projected_adam_e99__seed0/checkpoints/stage2.pt"
PAIR_MODELS = ("stage1", "stage2")
PAIR_STAGE1 = GPM_CKPT
PAIR_COMPARISON = "after sausage"


def pair_summary(cls_a: np.ndarray, cls_b: np.ndarray, scene: np.ndarray, scenes: list, reps: int = 4000,
                 comparison: str = PAIR_COMPARISON) -> dict:
    """stage1 (a) against stage2 (b) on the same inputs and seeds: (requests, seeds) class indices into CLASSES.

    Scene-weighted class shares per model; paired over scenes and seeds (one shared draw): the executed share
    stage2 - stage1, and late -> never minus never -> late; the transition table a -> b. The reading fixed in the plan
    (descriptive, for the arm session): sausage made the deferral worse if the executed difference's interval lies
    below 0, or the late -> never excess's interval above 0. ``comparison`` names what "worse" is against in the
    reading ("after sausage" for stage 1 -> stage 2; "than e99" for e99's stage 2 -> a variant's, 5 Dec)."""
    draws = make_draws(len(scenes), cls_a.shape[1], reps)
    out = {"shares": {}, "paired": {}}
    for name, C in (("stage1", cls_a), ("stage2", cls_b)):
        out["shares"][name] = {c: float(scene_matrix(scene, (C == i).astype(float), scenes).mean())
                               for i, c in enumerate(CLASSES)}
    exe = (cls_b == 0).astype(float) - (cls_a == 0).astype(float)
    l2n = ((cls_a == 1) & (cls_b == 2)).astype(float) - ((cls_a == 2) & (cls_b == 1)).astype(float)
    out["paired"]["executed_stage2_minus_stage1"] = bootstrap_contrast(scene_matrix(scene, exe, scenes), draws)
    out["paired"]["late_to_never_minus_never_to_late"] = bootstrap_contrast(scene_matrix(scene, l2n, scenes), draws)
    out["transitions"] = transitions(cls_a, cls_b, scene, scenes)
    worse = (out["paired"]["executed_stage2_minus_stage1"]["hi"] < 0
             or out["paired"]["late_to_never_minus_never_to_late"]["lo"] > 0)
    out["reading"] = f"deferral worse {comparison}" if worse else "not worse"
    return out


def pair_logged(svcs: dict, seeds: list[int], reps: int, comparison: str = PAIR_COMPARISON) -> dict:
    """Grape's logged arm observations of both days (the replay's selection below SWAP_Z_MM), both checkpoints."""
    plates = demo_plates(sorted({json.loads((r / "meta.json").read_text())["initial_condition"]["episode_index"]
                                 for name in SETS for r in select_runs(name)}))
    out = {}
    for level, day in (("D", "2026-12-02"), ("N", "2026-11-30")):
        reqs = swap_requests(level, plates)
        scenes = sorted(ep for ep, rs in reqs.items() if rs)
        cls = {m: [] for m in PAIR_MODELS}
        scene = []
        for ep in scenes:
            for r in reqs[ep]:
                images = {c: base64.b64encode((r["run"] / "frames" / f"{r['seq']}_{c}.jpg").read_bytes()).decode("ascii")
                          for c in svcs["stage1"].spec.cameras}
                frames = svcs["stage1"].policy_inputs(images)
                for m in PAIR_MODELS:
                    G = sample_unbatched(svcs[m], frames, r["state"], seeds)
                    cls[m].append([classify(g, r["threshold_m"], r["p"])[1] for g in G])
                scene.append(ep)
            print(f"[pair] {day} scene {ep:3d}: {len(reqs[ep])} requests", flush=True)
        out[day] = {"requests": len(scene), "scenes": scenes,
                    **pair_summary(np.array(cls["stage1"]), np.array(cls["stage2"]), np.array(scene), scenes, reps,
                                   comparison)}
    return out


def pair_demos(loaded: dict, task_name: str, n_seeds: int, device, comparison: str = PAIR_COMPARISON) -> dict:
    """One task's held-out demos, open loop: the 15 ticks before the recorded 30 mm opening command, both checkpoints,
    the same noise per seed. Per (tick, seed) the timing class against the demo's held + 10 mm over the executed
    interval, and the initiation error (predicted 30 mm crossing - recorded, ticks; no crossing counts at 16)."""
    import torch
    from flowcl.data.dataset import ChunkedActionDataset, collate_chunks
    from flowcl.data.piper_adapter import iter_cache_episodes
    from flowcl.data.piper_tasks import cache_path, get_task
    from flowcl.train.trainer import move_batch

    task = get_task(task_name)
    spec = loaded["stage1"].spec
    episodes = list(iter_cache_episodes(cache_path(task.name), spec,
                                        episode_indices=list(range(task.n_train, task.n_episodes))))
    H, D = spec.action.chunk_horizon, spec.d_action
    noise = torch.stack([torch.randn((H, D), generator=torch.Generator().manual_seed(s)) for s in range(n_seeds)])
    cls = {m: [] for m in PAIR_MODELS}
    err = {m: [] for m in PAIR_MODELS}
    scene, skipped = [], []
    for ep in episodes:
        raw_ep = int(ep.meta["raw_episode_index"])
        cmd, meas = ep.action[:, 6], ep.state[:, 6]
        h = hold(np.arange(len(cmd)) / RATE_HZ, meas)
        t30 = release_tick(cmd)
        if h is None or t30 is None:
            skipped.append(raw_ep)
            continue
        window = [s for s in range(t30 - 15, t30) if s >= 0]
        for m in PAIR_MODELS:
            L = loaded[m]
            ds = ChunkedActionDataset([ep], spec, L.stats, horizon=H)
            e_rows = []
            for s in window:
                with torch.no_grad():
                    batch = collate_chunks([ds[s]] * n_seeds)
                    chunk = L.policy.sample(move_batch(batch, device), noise=noise.to(device)).float().cpu().numpy()
                g = L.stats.denormalize_action(chunk)[..., 6]
                cls[m].append([classify(g[k], h["threshold_m"], P_EXECUTED)[1] for k in range(n_seeds)])
                e_rows.append([(H if onset_tick(g[k], 0.030) is None else onset_tick(g[k], 0.030)) - (t30 - s)
                               for k in range(n_seeds)])
            err[m].append(np.asarray(e_rows, np.float64).mean(0))
        scene += [raw_ep] * len(window)
        print(f"[pair] {task_name} demo {raw_ep}: {len(window)} ticks", flush=True)
    scenes = sorted(set(scene))
    out = {"demos": scenes, "skipped": skipped,
           **pair_summary(np.array(cls["stage1"]), np.array(cls["stage2"]), np.array(scene), scenes,
                          comparison=comparison)}
    out["initiation_stage2_minus_stage1"] = bootstrap_paired(err["stage2"], err["stage1"]) if scenes else None
    return out


PAIR_TASKS = {"grape": GRAPE_TASK, "carrot": CARROT_TASK}


def pair_plan(tasks: list[str]) -> dict:
    """What ``pair --tasks`` runs: grape's logged arm requests only when grape is asked for (a model that has not
    learned grape yet, e.g. a stage before grape's, has no grape release to compare), and each asked task's demos."""
    unknown = sorted(set(tasks) - set(PAIR_TASKS))
    if unknown or not tasks:
        raise ValueError(f"pair --tasks takes {sorted(PAIR_TASKS)}, got {tasks}")
    order = [t for t in PAIR_TASKS if t in tasks]
    return {"logged_grape": "grape" in order, "demo_tasks": [PAIR_TASKS[t] for t in order]}


def cmd_pair(args) -> int:
    import torch
    from flowcl.train.checkpoint import load_checkpoint

    plan = pair_plan(args.tasks)
    ckpts = {"stage1": str(args.stage1), "stage2": str(args.stage2)}
    seeds = list(range(args.seeds))
    result = {"checkpoints": ckpts, "comparison": args.comparison, "seeds": args.seeds, "classes": list(CLASSES),
              "p_executed": P_EXECUTED, "tasks": [t for t in PAIR_TASKS if t in args.tasks]}
    if plan["logged_grape"]:
        crfs = {name: served_requests(name)[1] for name in SETS}
        if len(set(crfs.values())) != 1:
            raise SystemExit(f"the two days ran with different video CRFs {crfs}")
        crf = crfs["gpm"]
        svcs = {m: service(ck, GRAPE_TASK, crf, args.device) for m, ck in ckpts.items()}
        result["logged_grape"] = pair_logged(svcs, seeds, args.reps, args.comparison)
        del svcs
    else:
        result["logged_grape"] = {}
    device = torch.device(args.device)
    loaded = {m: load_checkpoint(ROOT / ck, device=device) for m, ck in ckpts.items()}
    result["demos"] = {t: pair_demos(loaded, t, args.seeds, device, args.comparison) for t in plan["demo_tasks"]}
    for day, r in result["logged_grape"].items():
        e = r["paired"]["executed_stage2_minus_stage1"]
        print(f"[pair] grape {day}: executed stage1 {r['shares']['stage1']['executed']:.3f} stage2 "
              f"{r['shares']['stage2']['executed']:.3f}, diff {e['diff']:+.3f} [{e['lo']:+.3f}, {e['hi']:+.3f}] -> "
              f"{r['reading']}", flush=True)
    for t, r in result["demos"].items():
        i = r["initiation_stage2_minus_stage1"]
        init = "n/a" if i is None else f"{i['diff']:+.2f} [{i['lo']:+.2f}, {i['hi']:+.2f}]"
        print(f"[pair] {t} demos: {r['reading']}; initiation stage2 - stage1 {init} ticks", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, default=_json_default) + "\n")
    print(f"[pair] -> {out}")
    return 0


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
    d = sub.add_parser("demos")
    d.add_argument("--device", default="cuda")
    d.add_argument("--seeds", type=int, default=16)
    m = sub.add_parser("memory")
    m.add_argument("--device", default="cuda")
    m.add_argument("--task", choices=("grape", "carrot"), default="grape",
                   help="grape: the stage-0 memory and carrot's change (2 Dec); carrot: memory_task1 and sausage's")
    m.add_argument("--stage2", type=Path, default=Path(PAIR_STAGE2), help="carrot: the run after carrot")
    s = sub.add_parser("swap")
    s.add_argument("--device", default="cuda")
    s.add_argument("--seeds", type=int, default=16)
    s.add_argument("--scenes", type=int, nargs="*", default=None, help="restrict to these scenes (smoke)")
    s.add_argument("--set", choices=("primary", "secondary", "both"), default="both")
    s.add_argument("--reps", type=int, default=4000)
    s.add_argument("--unbatched", action="store_true", help="one sample call per seed (as the replay)")
    q = sub.add_parser("pair")
    q.add_argument("--device", default="cuda")
    q.add_argument("--seeds", type=int, default=16)
    q.add_argument("--reps", type=int, default=4000)
    q.add_argument("--stage1", type=Path, default=Path(PAIR_STAGE1),
                   help="the reference model (default: GPM after carrot; e99's stage2.pt for a variant against e99)")
    q.add_argument("--stage2", type=Path, default=Path(PAIR_STAGE2))
    q.add_argument("--comparison", default=PAIR_COMPARISON,
                   help="what 'worse' is against in the reading (e.g. 'than e99' with e99's stage 2 as --stage1)")
    q.add_argument("--tasks", nargs="+", choices=sorted(PAIR_TASKS), default=list(PAIR_TASKS),
                   help="tasks to compare (default both); without grape, grape's logged arm requests are skipped too")
    q.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    sys.exit({"calibrate": cmd_calibrate, "replay": cmd_replay, "demos": cmd_demos,
              "memory": cmd_memory, "swap": cmd_swap, "pair": cmd_pair}[args.cmd](args))


if __name__ == "__main__":
    main()
