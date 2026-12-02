"""The release check's executor arithmetic (scripts/hw/piper_release_check.py): the target interpolated as
PiperStudio's executor does, its maximum over the executed part of a chunk, the onset tick, the gripper rate limit,
and the calibration's opening match, including a target that passes the threshold at the end of one chunk while the
fingers cross only during the next."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec_ = importlib.util.spec_from_file_location("piper_release_check", ROOT / "scripts/hw/piper_release_check.py")
rc = importlib.util.module_from_spec(spec_)
spec_.loader.exec_module(rc)

H = 16


def test_interp_is_linear_and_clamped():
    c = np.arange(H, dtype=float)[:, None] * np.ones((1, 7))
    assert rc.interp(c, 2.25)[6] == pytest.approx(2.25)
    assert rc.interp(c, -1.0)[6] == 0.0
    assert rc.interp(c, 20.0)[6] == H - 1


def test_executed_max_sees_only_the_executed_part():
    g = np.zeros(H)
    g[9:] = 0.09                                   # the opening starts at tick 9
    assert rc.executed_max(g, 0.97, 8.9) == pytest.approx(0.9 * 0.09)  # only 90 % of the way to tick 9
    assert rc.executed_max(g, 0.97, 8.0) == 0.0
    g2 = np.zeros(H)
    g2[0] = 0.04                                   # tick 0 is never executed (entry at p ~ 1)
    assert rc.executed_max(g2, 0.97, 8.9) == pytest.approx(0.03 * 0.04, abs=1e-12)
    assert rc.onset_tick(g, 0.05) == 9
    assert rc.onset_tick(np.zeros(H), 0.05) is None


def test_limit_gripper_moves_at_most_speed_times_dt_and_clamps():
    dt = rc.CONTROL_PERIOD_S
    assert rc.limit_gripper(0.09, 0.0, dt) == pytest.approx(rc.GRIPPER_SPEED_M_S * dt)
    assert rc.limit_gripper(0.0, 0.05, 1.0) == pytest.approx(0.05 - rc.GRIPPER_SPEED_M_S * 2 * dt)  # dt capped
    assert rc.limit_gripper(0.2, 0.1015, dt) == rc.GRIPPER_MAX_M
    assert rc.limit_gripper(-0.01, 0.0, dt) == 0.0


def simulate(chunks, t_obs, held=0.049, close_t=1.0, finger_lag_s=0.1):
    """Play chunks as the executor does (entry ~1 tick after the observation, next chunk at p >= 8 plus latency),
    with fingers that stay at the held width until the command passes it, then follow it ``finger_lag_s`` late."""
    period, latency = rc.CONTROL_PERIOD_S, 0.06
    lag = int(round(finger_lag_s / period))
    ticks = {k: [] for k in ("t", "p", "chunk", "raw_target", "sent_target", "gripper")}
    last, now, idx = 0.0, t_obs[0] + latency, 0
    while idx < len(chunks):
        p = (now - t_obs[idx]) * rc.RATE_HZ
        nxt = idx + 1 < len(chunks) and now >= t_obs[idx + 1] + latency
        if nxt:
            idx += 1
            continue
        if idx == len(chunks) - 1 and p > 12:
            break
        p = min(max(p, 0.0), H - 1.0)              # the executor holds the last tick until the next chunk
        raw = rc.interp(chunks[idx], p)
        sent = rc.limit_gripper(float(raw[6]), last, period)
        last = sent
        ticks["t"].append(now)
        ticks["p"].append(p)
        ticks["chunk"].append(idx)
        ticks["raw_target"].append(raw)
        ticks["sent_target"].append(np.r_[raw[:6], sent])
        past = ticks["sent_target"][-1 - lag][6] if len(ticks["sent_target"]) > lag else 0.0
        ticks["gripper"].append(max(held, past) if now > close_t else 0.08)
        now += period
    out = {k: np.asarray(v, dtype=np.float64) for k, v in ticks.items()}
    out["chunk"] = out["chunk"].astype(int)
    out["gripper"][0] = 0.08                       # wide open before the close, so first_close finds the close
    return out


def make_run(chunks, t_obs, ticks):
    used = [{"seq": 100 + i, "seed": i, "t_obs": t, "actions": c.tolist()} for i, (c, t) in enumerate(zip(chunks, t_obs))]
    meta = {"initial_condition": {"episode_index": 7}, "reason": "test"}
    return {"run": Path("000000_rollout"), "meta": meta, "used": used, "ticks": ticks}


def test_calibration_credits_an_opening_to_the_chunk_that_planned_it(monkeypatch):
    # the close at t = 1 s; holding chunks plan the opening at tick 13 (never executed), then one chunk plans it with
    # seq 824's profile of 2 Dec (target 66.7 mm at p = 8.9, onset tick 9); the next chunk is low again, and the
    # fingers, 0.1 s behind the command, only cross during it
    monkeypatch.setattr(rc, "first_close", lambda g_mm: 0)
    monkeypatch.setattr(rc, "held_width", lambda g_mm, t, i: 49.0)
    late, edge, low = (np.zeros((H, 7)) for _ in range(3))
    late[13:, 6] = 0.098
    edge[:, 6] = np.array([0, 0, 0, 2, 8, 18, 30, 42, 55, 68, 80, 90, 95, 97, 98, 98]) / 1000.0
    t_obs = [0.0] + [1.2 + 8 / 15 * i for i in range(6)]
    chunks = [low, late, late, late, late, edge, low]
    ticks = simulate(chunks, t_obs)
    row = rc.check_run(make_run(chunks, t_obs, ticks))
    assert row["raw_target_err"] < 1e-12 and row["sent_target_err"] < 1e-12
    assert row["planning_request"] == 105          # the edge chunk
    assert row["planning_onset"] == 9
    edge_rows = [r for r in row["holding"] if r["seq"] == 105]
    assert edge_rows[0]["plan_max_mm"] == pytest.approx(66.7, abs=1.0)
    t_edge_end = ticks["t"][ticks["chunk"] == 5].max()
    assert row["open_t"] > t_edge_end                # the fingers cross in the next request
    assert row["planned_not_executed"] == []
    assert row["opening_matched"]
    assert row["measure_vs_logged_mismatches"] == 0
    late_rows = [r for r in row["holding"] if r["seq"] in (101, 102, 103, 104)]
    assert late_rows and all(not r["plans_open"] and r["onset"] == 13 for r in late_rows)


def test_plate_point_is_the_first_post_grasp_30mm_command_crossing():
    g = np.r_[np.zeros(5), np.full(5, 0.08), np.full(10, 0.0), [0.025, 0.035, 0.06, 0.09]]   # open, grasp, release
    eef = np.column_stack([np.arange(len(g)) * 10.0, -np.arange(len(g)) * 1.0, np.zeros(len(g))])
    assert rc.plate_point(g, eef).tolist() == [210.0, -21.0]     # tick 21: the first command past 30 mm
    assert rc.plate_point(np.zeros(10), eef[:10]) is None
    small = np.r_[np.full(3, 0.08), np.zeros(5), [0.04, 0.05]]    # a 4 mm finger release still has a command crossing
    assert rc.plate_point(small, eef[:10]).tolist() == [80.0, -8.0]


def test_entry_index_is_the_first_request_inside_the_radius():
    plate = np.array([250.0, -175.0])
    xy = [[400.0, -175.0, 150.0], [300.0, -175.0, 140.0], [260.0, -170.0, 130.0], [250.0, -175.0, 120.0]]
    assert rc.entry_index(xy, plate, 40.0) == 2
    assert rc.entry_index(xy[:2], plate, 40.0) is None


def test_bootstrap_paired_sign_and_interval():
    a = [np.ones(16)] * 10
    b = [np.zeros(16)] * 10
    d = rc.bootstrap_paired(a, b, reps=200)
    assert d["diff"] == 1.0 and d["lo"] == 1.0 and d["hi"] == 1.0
    rng = np.random.default_rng(0)
    a = [rng.random(16) < 0.5 for _ in range(10)]
    d = rc.bootstrap_paired(a, a, reps=200)
    assert d["diff"] == 0.0 and d["lo"] == 0.0 and d["hi"] == 0.0     # shared seeds: identical outcomes, no spread


def test_release_tick_carry_start_and_agreement():
    g = np.r_[np.zeros(5), np.full(5, 0.08), np.full(10, 0.0), [0.025, 0.035, 0.06, 0.09]]
    assert rc.carry_start(g) == 10
    assert rc.release_tick(g) == 21
    assert rc.release_tick(np.zeros(8)) is None
    assert rc.agreement(True, False) == "model_early" and rc.agreement(False, True) == "model_late"


def test_phase_of_partitions_every_tick_once():
    close, t30 = 60, 150
    ph = [rc.phase_of(t, close, t30) for t in range(220)]
    names = [rc.PHASES[k] for k in ph]
    assert names[150] == "release" and names[143] == "release" and names[142] == "carry"
    assert names[60] == "grasp" and names[53] == "grasp" and names[52] == "approach" and names[30] == "approach"
    assert names[29] == "other" and names[68] == "carry" and names[200] == "other"
    assert set(names) == set(rc.PHASES)
    # with no release in the demo, the carry runs to the end
    assert rc.PHASES[rc.phase_of(200, close, None)] == "carry"


def test_close_tick_is_the_first_drop_10mm_below_the_widest():
    g = np.r_[np.zeros(3), [0.05, 0.07, 0.09, 0.095, 0.09, 0.08, 0.05, 0.0]]
    assert rc.close_tick(g) == 8       # 80 mm is the first value 10 mm below the 95 mm widest; 90 is only 5 below
