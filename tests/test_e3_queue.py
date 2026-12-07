"""The GPU-window queues (planned 3 Dec 2026): scripts/queue_e3.sh, queue_piper_sausage.sh, queue_window.sh and their
shared deadline and lock (scripts/lib_window.sh), in dry runs; the sausage curriculum; the release pair summary; the
policy server's GPU lock."""

from __future__ import annotations

import fcntl
import importlib.util
import json
import os
import re
import subprocess

import numpy as np
import pytest

from flowcl.utils.libero_paths import repo_root

ROOT = repo_root()
NOW = 1_800_000_000          # a fixed clock (QUEUE_NOW)


def iso(offset_h: float) -> str:
    return subprocess.run(["date", "-d", f"@{int(NOW + offset_h * 3600)}", "-Iseconds"], capture_output=True,
                          text=True, check=True).stdout.strip()


def dry(tmp_path, script, args, **env_extra):
    env = {**os.environ, "QUEUE_DRY_RUN": "1", "QUEUE_NOW": str(NOW), "QUEUE_LOG_ROOT": str(tmp_path / "logs"),
           "QUEUE_RESULTS_ROOT": str(tmp_path / "res"), "QUEUE_WIN_DIR": str(tmp_path / "win"),
           "GPU_LOCK_FILE": str(tmp_path / "gpu.lock"), **{k: str(v) for k, v in env_extra.items()}}
    env.pop("GPU_LOCK_HELD", None)
    done = subprocess.run(["bash", str(ROOT / "scripts" / script), *args], env=env, capture_output=True, text=True,
                          timeout=120)
    logs = sorted((tmp_path / "logs").rglob("*.log"))
    text = "\n".join(p.read_text() for p in logs if p.name in ("queue.log", "window.log"))
    return done, text


def started(log: str, prefix: str = "") -> list[str]:
    return [m for m in re.findall(r"\d\d:\d\d:\d\d START (\S+)", log) if m.startswith(prefix)]


def touch_run(res, name):
    d = res / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "result.json").write_text("{}")
    return d


E3_ORDER = ["four_seq_ft_s0", "eight_seq_ft_s0", "four_gpm_s0", "four_gpm_ne90_s0", "eight_gpm_ne90_s0", "eight_gpm_s0",
            "four_gpm_e99_s0", "eight_gpm_e99_s0", "four_gpm_ne70_s0", "eight_gpm_ne70_s0", "four_replay_s0",
            "eight_replay_s0"]


def test_scripts_parse():
    for s in ("queue_e3.sh", "queue_piper_sausage.sh", "queue_piper_variants.sh", "queue_piper_push.sh", "queue_window.sh",
              "queue_relaunch.sh", "lib_window.sh", "queue_e3_smoke.sh"):
        assert subprocess.run(["bash", "-n", str(ROOT / "scripts" / s)]).returncode == 0, s


def test_e3_runs_each_seed_in_order(tmp_path):
    done, log = dry(tmp_path, "queue_e3.sh", ["--deadline", iso(1000), "--seeds", "0"])
    assert done.returncode == 0, log
    trains = [s for s in started(log) if s.startswith(("four_", "eight_"))]
    assert trains == E3_ORDER
    assert "QUEUE DONE ok" in log
    # every arm but seq_ft gets both reports, each after its run and its reference
    for m in ("gpm", "gpm_ne90", "gpm_e99", "gpm_ne70", "replay"):
        assert f"report4_{m}_s0" in started(log) and f"report8_{m}_s0" in started(log)
    assert started(log).index("report8_gpm_ne90_s0") > started(log).index("eight_gpm_ne90_s0")


def test_e3_skips_existing_runs(tmp_path):
    res = tmp_path / "res"
    for name in ("seq_hetero__seq_ft__seed0", "seq_hetero__gpm_projected_adam__seed0",
                 "seq_hetero__gpm_projected_adam_e99__seed0"):
        touch_run(res, name)
    done, log = dry(tmp_path, "queue_e3.sh", ["--deadline", iso(1000), "--seeds", "0"])
    assert done.returncode == 0
    trains = [s for s in started(log) if s.startswith(("four_", "eight_"))]
    assert trains == [s for s in E3_ORDER if s not in ("four_seq_ft_s0", "four_gpm_s0", "four_gpm_e99_s0")]


def test_e3_moves_a_partial_run_aside(tmp_path):
    res = tmp_path / "res"
    partial = res / "seq_hetero__seq_ft__seed2" / "checkpoints"
    partial.mkdir(parents=True)
    (partial / "stage0.pt").write_text("x")
    done, log = dry(tmp_path, "queue_e3.sh", ["--deadline", iso(1000), "--seeds", "2"])
    assert done.returncode == 0
    moved = list((res / "interrupted").glob("seq_hetero__seq_ft__seed2.*"))
    assert len(moved) == 1 and (moved[0] / "checkpoints" / "stage0.pt").is_file()
    assert "MOVED partial" in log and started(log)[0] == "four_seq_ft_s2"


def test_e3_stops_before_a_step_that_would_cross_the_deadline(tmp_path):
    done, log = dry(tmp_path, "queue_e3.sh", ["--deadline", iso(6), "--seeds", "0"])
    assert done.returncode == 0
    assert started(log) == ["four_seq_ft_s0"]
    # the worker's timeout is the time to the deadline minus 10 min, below the 10 h cap
    assert "START four_seq_ft_s0 (timeout 21000 s)" in log
    assert "STOP before eight_seq_ft_s0" in log and "QUEUE STOPPED (deadline)" in log


def test_e3_fills_a_missing_report_without_retraining(tmp_path):
    res = tmp_path / "res"
    for name in ("seq_hetero__seq_ft__seed0", "seq_hetero_t8__seq_ft__seed0", "seq_hetero__gpm_projected_adam_ne90__seed0",
                 "seq_hetero_t8__gpm_projected_adam_ne90__seed0"):
        touch_run(res, name)
    done, log = dry(tmp_path, "queue_e3.sh", ["--deadline", iso(6.4), "--seeds", "0"])
    s = started(log)
    assert s[:2] == ["report4_gpm_ne90_s0", "report8_gpm_ne90_s0"]
    assert "four_gpm_ne90_s0" not in s and "eight_gpm_ne90_s0" not in s
    assert (res / "e3" / "gpm_projected_adam_ne90_seed0" / "report.json").exists()


def test_e3_a_failed_gpm_run_skips_only_its_dependents(tmp_path):
    done, log = dry(tmp_path, "queue_e3.sh", ["--deadline", iso(1000), "--seeds", "0"], QUEUE_FAIL_STEP="four_gpm_s0")
    assert done.returncode == 1
    s = started(log)
    for skipped in ("four_gpm_ne90_s0", "four_gpm_e99_s0", "four_gpm_ne70_s0", "eight_gpm_s0", "eight_gpm_ne90_s0"):
        assert skipped not in s
    assert "four_replay_s0" in s and "eight_replay_s0" in s
    assert "QUEUE DONE FAILED" in log


def test_e3_an_identity_failure_halts_the_queue(tmp_path):
    done, log = dry(tmp_path, "queue_e3.sh", ["--deadline", iso(1000), "--seeds", "0 1"],
                    QUEUE_FAIL_STEP="four_gpm_ne90_s0", QUEUE_IDENTITY_FAIL="four_gpm_ne90_s0")
    assert done.returncode == 1
    s = [x for x in started(log) if x.startswith(("four_", "eight_"))]
    assert s[-1] == "four_gpm_ne90_s0" and "halted: identity" in log


def test_e3_refuses_while_the_gpu_lock_is_held(tmp_path):
    with open(tmp_path / "gpu.lock", "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done, log = dry(tmp_path, "queue_e3.sh", ["--deadline", iso(1000), "--seeds", "0"])
    assert done.returncode == 1 and "the GPU lock is held" in done.stderr
    assert started(log) == []


PIPER_ORDER = ["train_alone", "offline_alone", "relight_alone", "start_alone", "train_gpm", "offline_gpm_sausage",
               "relight_gpm_sausage", "start_gpm_sausage", "offline_gpm_grape", "relight_gpm_grape", "start_gpm_grape",
               "offline_gpm_carrot", "relight_gpm_carrot", "release_pair"]


def test_piper_queue_order(tmp_path):
    done, log = dry(tmp_path, "queue_piper_sausage.sh", ["--deadline", iso(1000)])
    assert done.returncode == 0, log
    assert started(log) == PIPER_ORDER and "QUEUE DONE ok" in log


def test_piper_queue_stops_at_the_deadline(tmp_path):
    done, log = dry(tmp_path, "queue_piper_sausage.sh", ["--deadline", iso(10)])
    assert done.returncode == 0
    assert started(log) == [] and "QUEUE STOPPED (deadline)" in log


# ---- the Piper push queue (7 Dec 2026): push alone, push as GPM e999's fourth stage --------------------------------

PUSH_ORDER = ["train_alone", "train_gpm", "offline_alone", "relight_alone", "offline_gpm_push", "relight_gpm_push",
              "offline_gpm_sausage", "relight_gpm_sausage", "offline_gpm_grape", "relight_gpm_grape", "start_gpm_grape",
              "offline_gpm_carrot", "relight_gpm_carrot", "release_pair"]


def test_push_queue_trains_both_first_then_checks(tmp_path):
    done, log = dry(tmp_path, "queue_piper_push.sh", ["--deadline", iso(1000)])
    assert done.returncode == 0, log
    assert started(log) == PUSH_ORDER and "QUEUE DONE ok" in log
    assert "--start-stage 3" in log and "--method gpm_e999" in log and "--comparison after push" in log


def test_push_queue_stops_at_the_deadline(tmp_path):
    done, log = dry(tmp_path, "queue_piper_push.sh", ["--deadline", iso(5)])
    assert done.returncode == 0
    assert started(log) == [] and "QUEUE STOPPED (deadline)" in log


def test_push_curriculum_extends_sausage_and_the_registry_entry():
    from flowcl.data.curriculum import load_curriculum
    from flowcl.data.piper_tasks import get_task

    three, four = load_curriculum("piper_grape_carrot_sausage"), load_curriculum("piper_grape_carrot_sausage_push")
    assert [s.record() for s in four.stages[:3]] == [s.record() for s in three.stages]
    assert four.stages[3].task_key == "piper/push_pot_trim2_ho10_336" and four.stages[3].steps_factor == 1
    task = get_task("push_pot_trim2_ho10_336")
    (src,) = task.sources
    assert four.stages[3].n_demos == task.n_train == 109 and task.holdout == len(src.held_out) == 10
    assert not set(src.held_out) & set(src.exclude) and src.exclude == (49,) and task.n_episodes == 120 - len(src.exclude)
    assert task.embodiment == "agilex_piper_table2_336" and task.trim_start_rad and task.trim_end_rad


def test_window_runs_piper_then_e3_and_an_e3_failure_does_not_touch_piper(tmp_path):
    done, log = dry(tmp_path, "queue_window.sh", ["--deadline", iso(1000)], QUEUE_FAIL_STEP="four_gpm_s0")
    s = started(log)
    assert s.index("release_pair") < s.index("four_seq_ft_s0")
    assert "piper queue rc=0" in log and "e3 queue rc=1" in log
    assert not (tmp_path / "win" / "ACTIVE").exists() and "WINDOW DONE piper=0 e3=1" in log


def test_window_without_e3(tmp_path):
    done, log = dry(tmp_path, "queue_window.sh", ["--deadline", iso(1000), "--no-e3"])
    assert "WINDOW DONE piper=0 e3=-" in log and not [x for x in started(log) if x.startswith("four_")]


def test_window_refuses_a_past_deadline(tmp_path):
    done, _ = dry(tmp_path, "queue_window.sh", ["--deadline", iso(-1)])
    assert done.returncode == 2 and "has passed" in done.stderr


def test_sausage_curriculum_extends_grape_carrot():
    from flowcl.data.curriculum import load_curriculum
    from flowcl.data.piper_tasks import get_task

    two, three = load_curriculum("piper_grape_carrot"), load_curriculum("piper_grape_carrot_sausage")
    assert [s.record() for s in three.stages[:2]] == [s.record() for s in two.stages]
    assert three.stages[2].task_key == "piper/sausage_pan_lid_trim2_ho10_336"
    assert three.stages[2].steps_factor == 2 and three.stages[2].n_demos == get_task("sausage_pan_lid_trim2_ho10_336").n_train
    task = get_task("sausage_pan_lid_trim2_ho10_336")
    (src,) = task.sources
    assert task.n_train == 109 and task.holdout == len(src.held_out) == 10
    assert not set(src.held_out) & set(src.exclude) and task.n_episodes == 126 - len(src.exclude)


def _module(path, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_pair_summary_reads_a_late_to_never_shift():
    rc = _module("scripts/hw/piper_release_check.py", "piper_release_check_pair")
    scene = np.repeat([1, 2, 3], 4)
    late = np.ones((12, 8), int)           # stage1: every plan opens late
    never = np.full((12, 8), 2)            # stage2: no plan opens within the horizon
    r = rc.pair_summary(late, never, scene, [1, 2, 3], reps=200)
    assert r["shares"]["stage1"]["late"] == 1.0 and r["shares"]["stage2"]["never"] == 1.0
    assert r["paired"]["executed_stage2_minus_stage1"]["diff"] == 0.0
    assert r["paired"]["late_to_never_minus_never_to_late"]["lo"] == 1.0
    assert r["reading"] == "deferral worse after sausage"
    same = rc.pair_summary(late, late, scene, [1, 2, 3], reps=200)
    assert same["reading"] == "not worse" and same["transitions"]["matrix"][1][1] == 1.0


def test_pair_summary_reads_fewer_executed_openings():
    rc = _module("scripts/hw/piper_release_check.py", "piper_release_check_pair2")
    scene = np.repeat([1, 2], 5)
    a = np.zeros((10, 4), int)             # stage1 opens within the executed ticks
    b = np.ones((10, 4), int)              # stage2 defers every opening
    r = rc.pair_summary(a, b, scene, [1, 2], reps=200)
    assert r["paired"]["executed_stage2_minus_stage1"]["hi"] == -1.0 and r["reading"] == "deferral worse after sausage"


def test_serve_piper_refuses_while_the_gpu_lock_is_held(tmp_path):
    sp = _module("scripts/hw/serve_piper.py", "serve_piper_lock")
    path = tmp_path / "gpu_window" / "gpu.lock"
    handle = sp.take_gpu_lock(path)          # free: taken
    with pytest.raises(SystemExit, match="in use by a training window"):
        sp.take_gpu_lock(path)
    handle.close()                           # released on close (or exit)
    sp.take_gpu_lock(path).close()


# ---- the Piper variants queue (5 Dec 2026): e999, 1x, e995 -------------------------------------------------------

VARIANT_IDS = {"e999": "piper_grape_carrot_sausage__gpm_projected_adam_e999__seed0",
               "e995": "piper_grape_carrot_sausage__gpm_projected_adam_e995__seed0"}
SRC_SHA = "61737b22e00b586ee1bdde52c4eb8ce500de13ce55e17000b9cef4760a70ab6a"
SRC_MEM_SHA = "8ec499a5623e8d253d3133665dbada60300466b3f24c4fc4730911c7dd68ba70"


def variant_steps(v):
    checks = [f"{k}_{v}_{t}" for t in ("sausage", "grape", "carrot") for k in ("offline", "relight", "start")
              if not (k == "start" and t == "carrot")]
    return [f"train_{v}", *checks, f"pair_{v}", f"pair_e99_{v}"]


def capture_report(tmp_path, v, **changes):
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                          check=True).stdout.strip()
    report = {"passed": True, "git_sha": head, "source_checkpoint_sha256": SRC_SHA,
              "plan": {"source_memory_sha256": SRC_MEM_SHA}, "eps": {"e999": 0.999, "e995": 0.995}[v], **changes}
    path = tmp_path / "res" / "piper_cl" / "rebuild_checks" / f"{VARIANT_IDS[v]}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report))


def test_variants_queue_order_and_status(tmp_path):
    capture_report(tmp_path, "e999")
    capture_report(tmp_path, "e995")
    done, log = dry(tmp_path, "queue_piper_variants.sh", ["--deadline", iso(1000)])
    assert done.returncode == 0, log
    assert started(log) == variant_steps("e999") + variant_steps("1x") + variant_steps("e995")
    assert "--stage1" in next((tmp_path / "logs").rglob("pair_e99_e999.log")).read_text()
    for v in ("e999", "1x", "e995"):
        assert f"STATUS {v}: completed" in log
    assert "QUEUE DONE ok" in log
    assert "--rebuild-memory" in next((tmp_path / "logs").rglob("train_e999.log")).read_text()
    assert "--rebuild-memory" not in next((tmp_path / "logs").rglob("train_1x.log")).read_text()
    # a relaunch skips everything done
    done, log = dry(tmp_path, "queue_piper_variants.sh", ["--deadline", iso(1000)])
    assert done.returncode == 0 and "QUEUE DONE ok" in log.split("QUEUE START")[-1]


@pytest.mark.parametrize("bad", [None, {"passed": False}, {"git_sha": "0" * 40}, {"eps": 0.99},
                                 {"source_checkpoint_sha256": "0" * 64}, {"plan": {"source_memory_sha256": "x"}}])
def test_variants_queue_skips_only_the_variant_without_a_valid_capture_check(tmp_path, bad):
    capture_report(tmp_path, "e999")
    if bad is not None:
        capture_report(tmp_path, "e995", **bad)
    done, log = dry(tmp_path, "queue_piper_variants.sh", ["--deadline", iso(1000)])
    assert done.returncode == 0, log
    assert started(log) == variant_steps("e999") + variant_steps("1x")
    assert "STATUS e995: skipped (no valid capture check" in log and "STATUS e999: completed" in log
    assert "QUEUE DONE ok" in log


def test_variants_queue_admits_a_training_only_with_its_checks_before_the_deadline(tmp_path):
    capture_report(tmp_path, "e999")
    capture_report(tmp_path, "e995")
    # 12.5 + 3.0 h (+ 15 min) does not fit in 15 h; 6.5 + 3.0 h does
    done, log = dry(tmp_path, "queue_piper_variants.sh", ["--deadline", iso(15)])
    assert done.returncode == 0, log
    assert started(log) == variant_steps("1x")
    assert "STATUS e999: skipped (training and checks, 15.5 h" in log and "STATUS 1x: completed" in log
    done, log = dry(tmp_path / "b", "queue_piper_variants.sh", ["--deadline", iso(9.5)])
    assert started(log) == [] and "STATUS 1x: skipped (training and checks, 9.5 h" in log


def test_variants_queue_retries_a_failed_training_at_the_end(tmp_path):
    capture_report(tmp_path, "e999")
    capture_report(tmp_path, "e995")
    done, log = dry(tmp_path, "queue_piper_variants.sh", ["--deadline", iso(1000)], QUEUE_FAIL_STEP="train_1x")
    s = started(log)
    assert s == variant_steps("e999") + ["train_1x"] + variant_steps("e995") + ["train_1x"]
    assert done.returncode == 1 and "STATUS 1x: failed" in log and "STATUS e995: completed" in log
    assert "QUEUE DONE FAILED" in log


def test_window_runs_the_named_piper_queue_and_the_relaunch_carries_it(tmp_path):
    capture_report(tmp_path, "e999")
    capture_report(tmp_path, "e995")
    done, log = dry(tmp_path, "queue_window.sh", ["--deadline", iso(1000), "--no-e3", "--piper-queue", "variants"])
    assert "piper=variants" in log and "WINDOW DONE piper=0 e3=-" in log
    assert started(log)[0] == "train_e999" and not (tmp_path / "win" / "ACTIVE").exists()
    done, _ = dry(tmp_path, "queue_window.sh", ["--deadline", iso(1000), "--piper-queue", "nope"])
    assert done.returncode == 2 and "queue_piper_nope.sh" in done.stderr
    # the reboot relaunch passes the same queue on (a fake tmux records its command)
    home = tmp_path / "home"
    (home / ".local" / "bin").mkdir(parents=True)
    fake = home / ".local" / "bin" / "tmux"
    fake.write_text(f'#!/bin/bash\necho "$@" > {tmp_path}/tmux_args\n')
    fake.chmod(0o755)
    win = tmp_path / "win"
    win.mkdir(exist_ok=True)
    (win / "ACTIVE").write_text(f"deadline={iso(1000)}\nno_e3=1\npiper=variants\nrelaunch=0\nstarted=x\n")
    env = {**os.environ, "HOME": str(home), "QUEUE_WIN_DIR": str(win)}
    subprocess.run(["bash", str(ROOT / "scripts" / "queue_relaunch.sh")], env=env, check=True, timeout=60)
    args = (tmp_path / "tmux_args").read_text()
    assert "--piper-queue variants" in args and "--no-e3" in args and "--relaunch 1" in args


def test_variant_configs_and_the_1x_curriculum():
    from flowcl.data.config import load_method_config
    from flowcl.data.curriculum import load_curriculum
    from flowcl.methods.gpm import GPM

    for name, eps in (("gpm_e999", 0.999), ("gpm_e995", 0.995)):
        method, kwargs = load_method_config(name)
        _, e99 = load_method_config("gpm_e99")
        assert method == "gpm" and kwargs.pop("eps_later") == eps and e99.pop("eps_later") == 0.99
        assert kwargs == e99
    assert GPM(**load_method_config("gpm_e999")[1]).display_name == "gpm_projected_adam_e999"
    one, two = load_curriculum("piper_grape_carrot_sausage_1x"), load_curriculum("piper_grape_carrot_sausage")
    assert [s.record() for s in one.stages[:2]] == [s.record() for s in two.stages[:2]]
    assert one.stages[2].task_key == two.stages[2].task_key and one.stages[2].n_demos == two.stages[2].n_demos
    assert one.stages[2].steps_factor == 1 and two.stages[2].steps_factor == 2


def test_pair_reading_names_its_comparison_and_the_cli_takes_stage1(monkeypatch):
    import sys

    rc = _module("scripts/hw/piper_release_check.py", "piper_release_check_pair3")
    scene = np.repeat([1, 2], 5)
    r = rc.pair_summary(np.zeros((10, 4), int), np.ones((10, 4), int), scene, [1, 2], reps=200, comparison="than e99")
    assert r["reading"] == "deferral worse than e99"
    assert rc.PAIR_STAGE1 == rc.GPM_CKPT
    seen = {}
    monkeypatch.setattr(rc, "cmd_pair", lambda args: seen.update(vars(args)) or 0)
    monkeypatch.setattr(sys, "argv", ["x", "pair", "--stage1", "a.pt", "--stage2", "b.pt", "--comparison", "than e99",
                                      "--out", "o.json"])
    with pytest.raises(SystemExit):
        rc.main()
    assert str(seen["stage1"]) == "a.pt" and seen["comparison"] == "than e99"
