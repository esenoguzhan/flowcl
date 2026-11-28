"""The relight check's release measures (scripts/hw/piper_relight_check.py): the carry and release are threshold
crossings of the recorded gripper command, an opening within 1 s of the recorded release is on time, and the
recordings scored as their own predictions hit every release."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec_ = importlib.util.spec_from_file_location("piper_relight_check", ROOT / "scripts/hw/piper_relight_check.py")
relight = importlib.util.module_from_spec(spec_)
spec_.loader.exec_module(relight)

H, K = 16, 8


def chunks(action: np.ndarray):
    """Recorded chunks at ticks 0, 8, ... as predict_chunks builds them (padded past the end)."""
    ticks = np.arange(0, len(action), K)
    rec = np.zeros((len(ticks), H, action.shape[1]))
    valid = np.zeros((len(ticks), H), bool)
    for j, t in enumerate(ticks):
        n = min(H, len(action) - t)
        rec[j, :n], valid[j, :n] = action[t:t + n], True
        rec[j, n:] = action[-1]
    return ticks, rec, valid


def toy_action() -> np.ndarray:
    g = np.r_[np.zeros(10), np.full(30, 0.09), np.linspace(0.09, 0.0, 6), np.zeros(55), np.full(20, 0.09), np.zeros(15)]
    a = np.zeros((len(g), 7))
    a[:, 6] = g
    a[:, :6] = np.linspace(0, 1, len(g))[:, None]
    return a


def score(pred, rec, valid, ticks, action):
    g = action[:, 6] * 1000.0
    t_open = int(np.argmax(action[:, 6] > relight.OPEN_M))
    t_carry, t_release = relight.carry_and_release(g)
    return relight.measures(pred, rec, valid, ticks, action, t_open, relight.close_onset(g), t_carry, t_release)


def test_carry_starts_at_the_down_crossing_not_at_the_close_onset():
    a = toy_action()
    g = a[:, 6] * 1000.0
    t_carry, t_release = relight.carry_and_release(g)
    assert relight.close_onset(g) < t_carry and g[t_carry] <= 20 < g[t_carry - 1]
    assert t_release == 101 and g[t_release] > 20 >= g[t_release - 1]
    assert relight.carry_and_release(np.zeros(50)) == (None, None)


def release_pair(m: dict) -> tuple[float, float]:
    return m["release_recall"], m["release_premature"]


def opening_at(rec, ticks, chunk_start: int, first_tick: int) -> np.ndarray:
    """The gripper shut everywhere except one chunk, which opens from episode tick ``first_tick`` on."""
    pred = rec.copy()
    pred[..., 6] = 0.0
    j = int(np.where(ticks == chunk_start)[0][0])
    pred[j, first_tick - chunk_start:, 6] = 0.09
    return pred


def test_release_measures_on_a_toy_episode():
    a = toy_action()
    ticks, rec, valid = chunks(a)
    tol = relight.RELEASE_TOL
    assert tol == 15
    assert release_pair(score(rec, rec, valid, ticks, a)) == (1.0, 0.0)
    shut = rec.copy()
    shut[..., 6] = 0.0
    assert release_pair(score(shut, rec, valid, ticks, a)) == (0.0, 0.0)
    t_carry, t_release = relight.carry_and_release(a[:, 6] * 1000.0)
    assert (t_carry, t_release) == (44, 101)
    drops = rec.copy()
    drops[-(-t_carry // K) + 1, :, 6] = 0.09  # a chunk in the carry opens: the grape would drop
    assert score(drops, rec, valid, ticks, a)["release_premature"] == 1.0
    # 9 ticks early (B on held-out episode 69): on time, not a drop
    assert release_pair(score(opening_at(rec, ticks, 88, 92), rec, valid, ticks, a)) == (1.0, 0.0)
    # executed 1 s + 1 tick early and open into the window: a drop, not an on-time release
    assert release_pair(score(opening_at(rec, ticks, 80, t_release - tol - 1), rec, valid, ticks, a)) == (0.0, 1.0)
    # planned on the last unexecuted tick of the release chunk (96-111), 10 ticks late: on time
    assert release_pair(score(opening_at(rec, ticks, 96, t_release + 10), rec, valid, ticks, a)) == (1.0, 0.0)
    # a drop more than 1 s early, and a later chunk (start 88, 13 ticks early) opening on time: both counted
    pred = opening_at(rec, ticks, 80, 84)
    pred[np.where(ticks == 88)[0][0], :, 6] = 0.09
    assert release_pair(score(pred, rec, valid, ticks, a)) == (1.0, 1.0)
    # only a chunk starting after the release opens: its input shows the recorded opening, so not counted
    assert release_pair(score(opening_at(rec, ticks, 104, 104), rec, valid, ticks, a)) == (0.0, 0.0)


def test_the_held_out_recordings_as_their_own_predictions_hit_every_release():
    from flowcl.data.config import load_embodiment_spec
    from flowcl.data.piper_adapter import iter_cache_episodes
    from flowcl.data.piper_tasks import cache_path, get_task

    task = get_task("new_grape_trim2_ho10_336")
    path = cache_path(task.name)
    if not path.is_file():
        pytest.skip(f"{path} not built")
    spec = load_embodiment_spec(task.embodiment)
    held = list(range(task.n_train, task.n_episodes))
    n = 0
    for ep in iter_cache_episodes(path, spec, episode_indices=held):
        ticks, rec, valid = chunks(ep.action)
        m = score(rec, rec, valid, ticks, ep.action)
        assert release_pair(m) == (1.0, 0.0), ep.meta
        n += 1
    assert n == 10
