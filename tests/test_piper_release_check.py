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


# ---- swap -----------------------------------------------------------------------------------------------------

def _req(level, ep, seq, xyz, state=None, thr=0.059):
    return {"level": level, "ep": ep, "seq": seq, "key": f"{level}:{ep}:{seq}",
            "end_pose": np.r_[np.asarray(xyz, float), [180.0, 60.0, 180.0]],
            "state": np.asarray(state if state is not None else np.arange(7) / 10.0, np.float32),
            "p": (0.97, 8.9), "threshold_m": thr, "held_m": thr - 0.010}


def test_swap_requests_keep_post_entry_holding_requests_below_150mm(monkeypatch):
    monkeypatch.setattr(rc, "first_close", lambda g_mm: 0)
    monkeypatch.setattr(rc, "held_width", lambda g_mm, t, i: 49.0)
    low = np.zeros((H, 7))
    t_obs = [0.0] + [1.2 + 8 / 15 * i for i in range(6)]
    chunks = [low] * 7
    run = make_run(chunks, t_obs, simulate(chunks, t_obs))
    poses = [(100, 0, 220), (100, 0, 200), (30, 0, 180), (10, 0, 160), (5, 0, 140), (0, 0, 120), (0, 0, 149.9)]
    for r, xyz in zip(run["used"], poses):
        r["end_pose"] = [*xyz, 180.0, 60.0, 180.0]
    served = {(r["seq"], r["seed"]): [{"state": [r["seq"] / 1000.0] * 7}] for r in run["used"]}
    monkeypatch.setattr(rc, "served_requests", lambda day: (served, 30))
    monkeypatch.setattr(rc, "select_runs", lambda day: [run["run"]])
    monkeypatch.setattr(rc, "load_run", lambda path: run)
    out = rc.swap_requests("D", {7: [0.0, 0.0]})
    # holding = seq 101-106 (after close + 1 s); entry at 102 (30 mm from the plate); 102 and 103 are not below 150 mm
    assert [r["seq"] for r in out[7]] == [104, 105, 106]
    r = out[7][0]
    assert r["key"] == "D:7:104" and r["state"][0] == pytest.approx(0.104) and r["threshold_m"] == pytest.approx(0.059)
    assert r["p"] is not None and r["p"][0] < r["p"][1]


def test_pairs_take_the_nearest_partner_within_the_same_scene_only():
    anchors = {1: [_req("D", 1, 10, (0, 0, 0)), _req("D", 1, 11, (10, 0, 0))], 2: [_req("D", 2, 12, (0, 0, 0))],
               4: [_req("D", 4, 13, (0, 0, 0))]}
    partners = {1: [_req("N", 1, 20, (9, 0, 0)), _req("N", 1, 21, (100, 0, 0))], 2: [_req("N", 2, 22, (50, 0, 0))],
                3: [_req("N", 3, 23, (0, 0, 0))]}
    pairs = rc.build_pairs(anchors, partners)
    got = [(p["a"]["seq"], p["b"]["seq"], round(p["dist_mm"], 6)) for p in pairs]
    assert got == [(10, 20, 9.0), (11, 20, 1.0), (12, 22, 50.0)]     # scene 2's partner is far but the only one
    # the secondary set mirrors it: 30 Nov anchors, nearest 2 Dec partner
    back = rc.build_pairs(partners, anchors)
    assert [(p["a"]["seq"], p["b"]["seq"]) for p in back] == [(20, 11), (21, 11), (22, 12)]


def test_cell_keys_share_the_partner_native_cell_and_keep_donors_apart():
    a1, a2 = _req("D", 1, 10, (0, 0, 0)), _req("D", 1, 11, (1, 0, 0))
    b, b2 = _req("N", 1, 20, (0, 0, 0)), _req("N", 1, 21, (0, 0, 0))
    c1, c2, c3 = rc.cell_keys(a1, b), rc.cell_keys(a2, b), rc.cell_keys(a1, b2)
    assert set(c1) == set(rc.FACTORIAL) | {"col_front", "col_wrist", "col_both", "split_j6", "split_gripper", "split_j1_5"}
    assert c1["NNN"] == c2["NNN"] == rc.native_key(b)               # sampled once per partner
    assert c1["DDD"] == rc.native_key(a1)
    assert all(c1[c] != c2[c] for c in c1 if c != "NNN")             # anything with the anchor in it is the anchor's
    assert c1["NDD"] == (b["key"], None, a1["key"], None, a1["key"], None, None)
    assert c1["col_front"] != c3["col_front"] and c1["split_j6"] != c3["split_j6"]   # different donors
    assert c1["DDD"] == c3["DDD"]
    with pytest.raises(ValueError):
        rc.cell_keys(a1, a2)


def test_compose_state_takes_only_the_named_part():
    base, donor = np.arange(7, dtype=np.float32), np.arange(10, 17, dtype=np.float32)
    assert rc.compose_state(base, donor, "j6").tolist() == [0, 1, 2, 3, 4, 15, 6]
    assert rc.compose_state(base, donor, "gripper").tolist() == [0, 1, 2, 3, 4, 5, 16]
    assert rc.compose_state(base, donor, "j1_5").tolist() == [10, 11, 12, 13, 14, 5, 6]
    assert rc.compose_state(base, None, None).tolist() == base.tolist()


def _table(fn, extra=0.0, scenes=3, seeds=4):
    O = {c: np.full((scenes, seeds), fn(c)) for c in rc.FACTORIAL}
    for c in ("col_front", "col_wrist", "col_both", "split_j6", "split_gripper", "split_j1_5"):
        O[c] = np.full((scenes, seeds), extra)
    return O


def test_factorial_contrasts_recover_known_effects():
    def fn(c):
        f, w, s = (x == "N" for x in c)
        return 0.1 + 0.2 * f + 0.1 * w + 0.3 * s + 0.2 * (f and w)
    O = _table(fn)
    v = {k: float(rc.apply_combo(O, combo).mean()) for k, combo in rc.swap_contrasts("D").items()}
    assert v["G"] == pytest.approx(0.8)
    assert v["R_front"] == pytest.approx(0.2) and v["R_wrist"] == pytest.approx(0.1) and v["R_state"] == pytest.approx(0.3)
    assert v["R_front+wrist"] == pytest.approx(0.5)
    assert v["K_front"] == pytest.approx(0.4)                       # removing front from NNN also loses the interaction
    assert v["M_front"] == pytest.approx(0.3)                       # 0.2 + 0.2 averaged over the wrist levels
    assert v["I_frontxwrist"] == pytest.approx(0.1)                 # (1/4) sum of x_f x_w O: half the coefficient
    assert v["I_frontxstate"] == pytest.approx(0.0) and v["I_frontxwristxstate"] == pytest.approx(0.0)
    assert v["R_front-0.5G"] == pytest.approx(0.2 - 0.4)


def test_readings_name_the_combination_when_no_single_swap_restores():
    # GPT's case: the policy opens only when both cameras come from 30 Nov
    O = _table(lambda c: float(c[0] == "N" and c[1] == "N"))
    contrasts = rc.swap_contrasts("D")
    draws = rc.make_draws(3, 4, reps=50)
    est = {k: rc.bootstrap_contrast(rc.apply_combo(O, v), draws) for k, v in contrasts.items()}
    assert est["M_front"]["diff"] == pytest.approx(0.5) and est["R_front"]["diff"] == 0.0
    r = rc.swap_readings(est, "D")
    assert r["gap"] == "gap"
    assert r["single"] == {"front": "no", "wrist": "no", "state": "no"}
    assert r["two_factor"]["front+wrist"] == "restores at least half"
    assert r["headline"] == "two factors: front+wrist"
    assert r["colour"]["front"].startswith("not read")                  # the front swap alone restores nothing
    assert r["colour"]["both"] == "not explained by global colour"     # both cameras restore; recolouring them does not
    assert r["state_parts"].startswith("not read")


def _est(**over):
    base = {k: {"diff": 0.0, "lo": -0.1, "hi": 0.1} for k in rc.swap_contrasts("D")}
    base["G"] = {"diff": 0.5, "lo": 0.3, "hi": 0.7}
    for k, v in over.items():
        base[k.replace("__", "-").replace("_plus_", "+")] = {"diff": (v[0] + v[1]) / 2, "lo": v[0], "hi": v[1]}
    return base


def test_reading_rules():
    assert rc.swap_readings(_est(G=(-0.1, 0.4)), "D") == {"direction": "add N into D", "gap": "matched gap unresolved"}
    assert rc.swap_readings(_est(G=(-0.4, -0.1)), "D")["gap"] == "matched gap reversed"
    r = rc.swap_readings(_est(R_state=(0.3, 0.6), **{"R_state__0.5G": (0.05, 0.3), "R_front": (0.02, 0.2),
                                                     "R_wrist": (-0.3, -0.05)}), "D")
    assert r["single"] == {"front": "restores some", "wrist": "opposes", "state": "restores at least half"}
    assert r["headline"] == "single: state"
    assert r["colour"]["front"] == "not explained by global colour"            # R_front positive, C spans 0
    assert r["colour"]["wrist"].startswith("not read")
    assert r["state_parts"] == {"j6": "no", "gripper": "no", "j1_5": "no"}
    r = rc.swap_readings(_est(R_front=(0.2, 0.5), C_front=(0.15, 0.4), **{"C_front__0.5R": (0.01, 0.2)}), "D")
    assert r["colour"]["front"] == "global colour restores at least half"
    r = rc.swap_readings(_est(R_front=(0.2, 0.5), C_front=(0.01, 0.1), **{"C_front__0.5R": (-0.2, -0.01)}), "D")
    assert r["colour"]["front"] == "global colour restores some"
    r = rc.swap_readings(_est(), "D")
    assert r["headline"] == "only the full observation"
    # the secondary set reads the removal contrasts
    est = {k: {"diff": 0.0, "lo": -0.1, "hi": 0.1} for k in rc.swap_contrasts("N")}
    est["G"] = {"diff": 0.5, "lo": 0.3, "hi": 0.7}
    est["K_wrist"] = {"diff": 0.4, "lo": 0.3, "hi": 0.5}
    est["K_wrist-0.5G"] = {"diff": 0.15, "lo": 0.05, "hi": 0.25}
    r = rc.swap_readings(est, "N")
    assert r["single"]["wrist"] == "restores at least half" and r["direction"].startswith("remove")


def test_bootstrap_contrast_pairs_cells_through_shared_draws():
    rng = np.random.default_rng(0)
    A = (rng.random((9, 16)) < 0.4).astype(float)
    draws = rc.make_draws(9, 16, reps=300)
    d = rc.bootstrap_contrast(A - A, draws)
    assert d["diff"] == 0.0 and d["lo"] == 0.0 and d["hi"] == 0.0
    d = rc.bootstrap_contrast((A + 0.25) - A, draws)                  # a constant shift: no spread
    assert d["lo"] == pytest.approx(0.25) and d["hi"] == pytest.approx(0.25)
    B = (rng.random((9, 16)) < 0.6).astype(float)
    assert rc.bootstrap_contrast(B - 0.5 * A, draws)["diff"] == pytest.approx(B.mean() - 0.5 * A.mean())


def test_colour_transfer_moments_exact_in_float_and_masked_pixels_ignored():
    rng = np.random.default_rng(1)
    lab = rng.normal([50, 5, -10], [12, 6, 8], size=(20, 30, 3))
    keep = np.ones((20, 30), bool)
    keep[:5, :8] = False
    ref = (np.array([60.0, -3.0, 4.0]), np.array([8.0, 3.0, 5.0]))
    out = rc.transfer_moments(lab, rc.lab_moments(lab, keep), ref)
    m, s = rc.lab_moments(out, keep)
    assert np.allclose(m, ref[0], atol=1e-9) and np.allclose(s, ref[1], atol=1e-9)
    lab2 = lab.copy()
    lab2[~keep] = 1000.0                                              # masked pixels do not enter the statistics
    out2 = rc.transfer_moments(lab2, rc.lab_moments(lab2, keep), ref)
    assert np.allclose(out2[keep], out[keep])


def test_colour_transfer_uint8_and_video_within_tolerance():
    yy, xx = np.mgrid[0:64, 0:96]
    src = np.stack([70 + xx, 80 + yy, 90 + (xx + yy) // 2], axis=-1).astype(np.uint8)
    ref_rgb = np.stack([120 + yy // 2, 100 + xx // 3, 70 + yy // 3], axis=-1).astype(np.uint8)
    keep = np.ones((64, 96), bool)
    keep[:10, :10] = False
    ref = rc.lab_moments(rc.to_lab(ref_rgb), keep)
    out = rc.recolour(src, keep, ref)
    m, s = rc.lab_moments(rc.to_lab(out), keep)
    assert np.abs(m - ref[0]).max() < 0.5 and np.abs(s - ref[1]).max() < 0.5      # uint8 rounding, no clipping
    pytest.importorskip("av")
    from flowcl.deploy.piper_server import video_roundtrip
    m2, s2 = rc.lab_moments(rc.to_lab(video_roundtrip(out, 30)), keep)
    assert np.abs(m2 - ref[0]).max() < 2.0 and np.abs(s2 - ref[1]).max() < 2.0    # the served CRF's round trip


def test_keep_mask_excludes_the_mask_polygon():
    class Obs:
        def masks_for(self, camera):
            return [[[0, 0], [10, 0], [10, 10], [0, 10]]] if camera == "front" else []

        def crop_for(self, camera):
            return None
    k = rc.keep_mask(Obs(), "front", (20, 30))
    assert not k[5, 5] and k[15, 20] and k.sum() < 20 * 30
    assert rc.keep_mask(Obs(), "wrist", (20, 30)).all()


def test_classify_executed_late_never():
    thr = 0.059
    g = np.zeros(H)
    g[3:] = 0.09
    assert rc.classify(g, thr, (0.97, 8.9))[1] == 0
    g = np.zeros(H)
    g[12:] = 0.09
    assert rc.classify(g, thr, (0.97, 8.9))[1] == 1
    assert rc.classify(np.zeros(H), thr, (0.97, 8.9))[1] == 2
    g = np.zeros(H)
    g[0] = 0.09                                                       # only before the executed interval
    assert rc.classify(g, thr, (0.97, 8.9))[1] == 3


def test_transitions_late_to_executed_share_by_scene():
    native = np.array([[1, 1], [1, 0], [2, 2]])                      # pairs x seeds
    cell = np.array([[0, 1], [0, 1], [2, 0]])
    scene = np.array([1, 1, 2])
    t = rc.transitions(native, cell, scene, [1, 2])
    assert t["late_to_executed"] == pytest.approx(2 / 3)              # scene 1: 2 of 3 late moved; scene 2 has none
    assert t["late_scenes"] == 1
    assert t["executed_to_late"] == pytest.approx(1.0) and t["executed_scenes"] == 1
    assert np.isclose(np.sum(t["matrix"]), 1.0)


# ---- memory, carrot ---------------------------------------------------------------------------------------------

def _gram(rng, d, n, scale=None):
    X = rng.standard_normal((n, d)) * (np.ones(d) if scale is None else scale)
    import torch
    return torch.from_numpy(X.T @ X)


def test_rebuild_problem_accepts_the_stored_extension_and_flags_any_other():
    import torch
    from flowcl.analysis.subspace import extend_basis

    rng = np.random.default_rng(0)
    scale = np.geomspace(1.0, 1e-3, 12)
    K0, parts = _gram(rng, 12, 200, scale), [_gram(rng, 12, 40, scale[::-1]) for _ in rc.PHASES]
    K = sum(parts)
    M_prev, _ = extend_basis(None, K0, 0.95, "l", neg_tol=1e-8)
    M, info = extend_basis(M_prev, K, 0.99, "l", neg_tol=1e-8)
    logged = {"target_fraction": 0.99, "captured_energy_fraction": info["captured_energy_fraction"],
              "proj_energy_fraction": info["proj_energy_fraction"], "view": "all"}
    _, problem = rc.rebuild_problem(M_prev, K, parts, M, logged, "all", "l", 1e-8, None)
    assert problem is None
    M_other, _ = extend_basis(M_prev, K, 0.9, "l", neg_tol=1e-8)
    assert "rank" in rc.rebuild_problem(M_prev, K, parts, M_other, logged, "all", "l", 1e-8, None)[1]
    assert rc.rebuild_problem(M_prev, K, parts[:-1], M, logged, "all", "l", 1e-8, None)[1] is not None
    assert rc.rebuild_problem(M_prev, K, parts, M, {**logged, "view": "x"}, "all", "l", 1e-8, None)[1] is not None
    assert torch.is_tensor(M)


def _layer(res: dict, change: dict):
    return {"phases": {p: {"captured_memory": 1.0 - res[p], "captured_999": 1.0 - res[p] / 10,
                           "captured_prev": 0.9, "change_per_input_energy": change[p], "n": 10}
                       for p in rc.PHASES}}


def test_carrot_memory_reading_follows_the_fixed_rule():
    flat = {p: 0.01 for p in rc.PHASES}
    rare_res = {**flat, "release": 0.03}             # 3 x carry's and approach's residual
    rare_change = {**{p: 1.0 for p in rc.PHASES}, "release": 2.0}
    carry_change = {**{p: 1.0 for p in rc.PHASES}, "carry": 2.0}

    def reading(layers):
        return rc.carrot_memory_reading(layers)

    r = reading({f"l{i}": _layer(rare_res, rare_change) for i in range(3)})
    assert r["reading"].startswith("rare-event") and r["release_under_covered"] == 3 and r["release_most_changed"] == 3
    assert r["median_change_relative_to_carry"]["release"] == pytest.approx(2.0)
    assert reading({f"l{i}": _layer(flat, carry_change) for i in range(3)})["reading"].startswith("general leak")
    assert "not concentrated" in reading({f"l{i}": _layer(rare_res, carry_change) for i in range(3)})["reading"]
    assert "covered like" in reading({f"l{i}": _layer(flat, rare_change) for i in range(3)})["reading"]
    # exactly 2 x is under-covered; one layer of three is not a majority
    r = reading({"a": _layer({**flat, "release": 0.02}, carry_change), "b": _layer(flat, carry_change),
                 "c": _layer(flat, carry_change)})
    assert r["release_under_covered"] == 1 and r["reading"].startswith("general leak")
    # a fully covered layer (every residual 0) is never under-covered
    zero = {p: 0.0 for p in rc.PHASES}
    assert reading({"a": _layer(zero, rare_change)})["release_under_covered"] == 0
    # a layer without release samples is not compared
    no_rel = _layer(rare_res, rare_change)
    no_rel["phases"]["release"] = None
    assert reading({"a": no_rel, "b": _layer(rare_res, rare_change)})["compared_layers"] == 1


# ---- pair --tasks (8 Dec 2026): the reverse pot_stove run compares carrot only (grape is learned last) --------------

def test_pair_plan_runs_grape_logged_requests_only_with_grape():
    assert rc.pair_plan(["grape", "carrot"]) == {"logged_grape": True, "demo_tasks": [rc.GRAPE_TASK, rc.CARROT_TASK]}
    assert rc.pair_plan(["carrot"]) == {"logged_grape": False, "demo_tasks": [rc.CARROT_TASK]}
    assert rc.pair_plan(["carrot", "grape"])["demo_tasks"] == [rc.GRAPE_TASK, rc.CARROT_TASK]
    for bad in ([], ["onion"]):
        with pytest.raises(ValueError):
            rc.pair_plan(bad)


def test_pair_cli_takes_tasks_and_defaults_to_both():
    import subprocess
    import sys

    script = str(ROOT / "scripts/hw/piper_release_check.py")
    out = subprocess.run([sys.executable, script, "pair", "--tasks", "onion", "--out", "x.json"], capture_output=True,
                         text=True)
    assert out.returncode == 2 and "--tasks" in out.stderr
    helptext = subprocess.run([sys.executable, script, "pair", "--help"], capture_output=True, text=True).stdout
    assert "--tasks" in helptext and "{carrot,grape}" in helptext
