"""The stats-fit gate (scripts/hw/piper_stats_fit.py, 8 Dec 2026): a later task's demos normalised with a checkpoint's
frozen stats must have no NaN, a gripper in metres and every dimension's 1st/99th percentile within +-10; ``--verify``
accepts a report only if it passed for exactly this checkpoint, these tasks and caches with unchanged content."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

from flowcl.data.stats import STATS_FORMAT_VERSION

ROOT = Path(__file__).resolve().parents[1]
spec_ = importlib.util.spec_from_file_location("piper_stats_fit", ROOT / "scripts/hw/piper_stats_fit.py")
sf = importlib.util.module_from_spec(spec_)
spec_.loader.exec_module(sf)


def stats_payload(mean=0.0, std=0.5):
    field = {"mean": [mean] * 6 + [0.05], "std": [std] * 6 + [0.04], "min": [-2.0] * 6 + [0.0],
             "max": [2.0] * 6 + [0.1], "apply": True}
    return {"embodiment": "agilex_piper_table2_336", "fitted_on_task_id": "piper/stage0", "fitted_on_n_demos": 3,
            "n_steps": 30, "state": field, "action": dict(field), "version": STATS_FORMAT_VERSION, "extra": {}}


def write_cache(path: Path, scale: float, n=4, n_train=3, T=20, seed=0):
    rng = np.random.default_rng(seed)
    with h5py.File(path, "w") as f:
        f.attrs.update({"complete": True, "task_name": path.stem, "n_episodes": n})
        g = f.create_group("episodes")
        for i in range(n):
            e = g.create_group(f"{i:06d}")
            x = rng.normal(0.0, scale, (T, 7)).astype(np.float32)
            x[:, 6] = np.clip(np.abs(x[:, 6]) * 0.01, 0, 0.1)          # gripper in metres
            e.create_dataset("state", data=x)
            e.create_dataset("action", data=x + 0.01)
    return SimpleNamespace(name=path.stem, n_train=n_train)


@pytest.fixture
def world(tmp_path, monkeypatch):
    tasks = {"a": write_cache(tmp_path / "a.h5", 0.5), "b": write_cache(tmp_path / "b.h5", 0.5, seed=1)}
    monkeypatch.setattr(sf, "get_task", lambda name: tasks[name])
    monkeypatch.setattr(sf, "cache_path", lambda name: tmp_path / f"{name}.h5")
    ck = tmp_path / "final.pt"
    torch.save({"stats": stats_payload()}, ck)
    return {"tmp": tmp_path, "tasks": tasks, "ck": ck}


def check(world, tasks, out):
    return sf.run_check(argparse.Namespace(checkpoint=world["ck"], tasks=tasks, out=out))


def verify(world, tasks, out):
    return sf.verify(argparse.Namespace(checkpoint=world["ck"], tasks=tasks, verify=out))


def test_a_fitting_task_passes_and_its_report_verifies(world):
    out = world["tmp"] / "r.json"
    assert check(world, ["a", "b"], out) == 0
    report = json.loads(out.read_text())
    assert report["passed"] and report["tasks"] == ["a", "b"] and report["sha256"]
    assert verify(world, ["a", "b"], out) == 0
    assert verify(world, ["b", "a"], out) == 0              # the set, not the order


def test_a_task_outside_the_limits_fails_and_never_verifies(world):
    write_cache(world["tmp"] / "a.h5", 20.0)                 # ~40 std from the frozen mean
    out = world["tmp"] / "r.json"
    assert check(world, ["a", "b"], out) == 1
    assert json.loads(out.read_text())["passed"] is False    # written on a fail too
    assert verify(world, ["a", "b"], out) == 1


def test_verify_refuses_another_checkpoint_other_tasks_or_a_changed_cache(world):
    out = world["tmp"] / "r.json"
    assert check(world, ["a", "b"], out) == 0
    assert verify(world, ["a"], out) == 1                    # not exactly these tasks
    write_cache(world["tmp"] / "b.h5", 0.5, seed=7)          # only one cache's content changes
    assert verify(world, ["a", "b"], out) == 1
    assert check(world, ["a", "b"], out) == 0 and verify(world, ["a", "b"], out) == 0
    torch.save({"stats": stats_payload(std=0.6)}, world["ck"])   # a retrained checkpoint
    assert verify(world, ["a", "b"], out) == 1
    assert verify(world, ["a", "b"], world["tmp"] / "missing.json") == 1


def test_a_gripper_not_in_metres_fails(world):
    path = world["tmp"] / "a.h5"
    with h5py.File(path, "r+") as f:
        f["episodes/000000/state"][:, 6] = 45.0              # millimetres
    out = world["tmp"] / "r.json"
    assert check(world, ["a"], out) == 1
    assert json.loads(out.read_text())["per_task"][0]["gripper_in_metres"] is False
