"""The GPU-window queues (planned 3 Dec 2026): scripts/queue_e3.sh, queue_piper_sausage.sh, queue_window.sh and their
shared deadline and lock (scripts/lib_window.sh), in dry runs; the sausage curriculum; the release pair summary; the
policy server's GPU lock."""

from __future__ import annotations

import fcntl
import importlib.util
import json
import os
import re
import shutil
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


E3_ORDER = ["four_seq_ft_s0", "eight_seq_ft_s0", "four_gpm_s0", "four_gpm_e999_s0", "eight_gpm_e999_s0", "four_gpm_ne90_s0",
            "eight_gpm_ne90_s0", "eight_gpm_s0", "four_gpm_e99_s0", "eight_gpm_e99_s0", "four_replay_s0", "eight_replay_s0",
            "four_gpm_ne70_s0", "eight_gpm_ne70_s0"]


def test_scripts_parse():
    for s in ("queue_e3.sh", "queue_piper_sausage.sh", "queue_piper_variants.sh", "queue_piper_push.sh",
              "queue_piper_potstove.sh", "queue_piper_rev3.sh", "queue_piper_baselines.sh", "queue_window.sh",
              "queue_relaunch.sh", "lib_window.sh", "queue_e3_smoke.sh"):
        assert subprocess.run(["bash", "-n", str(ROOT / "scripts" / s)]).returncode == 0, s


def test_e3_runs_each_seed_in_order(tmp_path):
    done, log = dry(tmp_path, "queue_e3.sh", ["--deadline", iso(1000), "--seeds", "0"])
    assert done.returncode == 0, log
    trains = [s for s in started(log) if s.startswith(("four_", "eight_"))]
    assert trains == E3_ORDER
    assert "QUEUE DONE ok" in log
    # every arm but seq_ft gets both reports, each after its run and its reference
    for m in ("gpm", "gpm_ne90", "gpm_e99", "gpm_ne70", "replay", "gpm_e999"):
        assert f"report4_{m}_s0" in started(log) and f"report8_{m}_s0" in started(log)
    assert started(log).index("report8_gpm_ne90_s0") > started(log).index("eight_gpm_ne90_s0")


def test_e3_runs_e999_early_in_each_seed_and_ne70_after_every_seed(tmp_path):
    done, log = dry(tmp_path, "queue_e3.sh", ["--deadline", iso(1000)])
    assert done.returncode == 0, log
    trains = [s for s in started(log) if s.startswith(("four_", "eight_"))]
    assert len(trains) == 42 and len(set(trains)) == 42
    assert trains[-6:] == [f"{k}_gpm_ne70_s{s}" for s in (0, 1, 2) for k in ("four", "eight")]
    for s in (0, 1, 2):
        i = trains.index(f"four_gpm_e999_s{s}")
        assert trains[i - 1] == f"four_gpm_s{s}" and trains[i + 1] == f"eight_gpm_e999_s{s}"
    four = next((tmp_path / "logs").rglob("four_gpm_e999_s1.log")).read_text()
    res = tmp_path / "res"
    assert "--method gpm_e999" in four and "--identity-stages 0 1" in four
    assert f"--identity-reference-run {res}/seq_hetero__gpm_projected_adam__seed1" in four
    assert f"--t1-reference-run {res}/seq_hetero__seq_ft__seed1" in four
    eight = next((tmp_path / "logs").rglob("eight_gpm_e999_s1.log")).read_text()
    assert f"--resume-run {res}/seq_hetero__gpm_projected_adam_e999__seed1" in eight and "--start-stage 4" in eight


def test_e3_runs_the_joint_references_between_the_main_arms_and_ne70(tmp_path):
    done, log = dry(tmp_path, "queue_e3.sh", ["--deadline", iso(1000)])
    s = [x for x in started(log) if not x.startswith("report")]
    assert s[-9:-6] == ["joint_s0", "joint_s1", "joint_s2"] and s[-10] == "eight_replay_s2"
    cmd = next((tmp_path / "logs").rglob("joint_s1.log")).read_text()
    for arg in ("--curriculum seq_hetero_t8", "--amp", "--seed 1", "--joint-reference",
                "--joint-eval-namespace seq_hetero__seq_ft__seed1", f"--results-root {tmp_path / 'res'}"):
        assert arg in cmd
    # complete runs are skipped, a run cut before its evaluation is moved aside and redone
    joint = tmp_path / "res" / "joint__seq_hetero_t8__seed2"
    (joint / "reference.json").unlink()
    shutil.rmtree(tmp_path / "logs")
    done, log = dry(tmp_path, "queue_e3.sh", ["--deadline", iso(1000)])
    assert done.returncode == 0 and started(log) == ["joint_s2"]
    assert list((tmp_path / "res" / "interrupted").glob("joint__seq_hetero_t8__seed2.*"))


def test_e3_a_closed_arm_is_not_trained_and_is_no_failure(tmp_path):
    from flowcl.experiments import main_eval as me

    res = tmp_path / "res"
    touch_run(res, "seq_hetero__gpm_projected_adam_ne70__seed0")
    me.close_arm(me.load_rule(), res, "adaptive_f07")
    done, log = dry(tmp_path, "queue_e3.sh", ["--deadline", iso(1000), "--seeds", "0"])
    assert done.returncode == 0 and "QUEUE DONE ok" in log
    trains = [s for s in started(log) if s.startswith(("four_", "eight_", "joint"))]
    assert not [s for s in trains if "ne70" in s] and "eight_gpm_e999_s0" in trains and trains[-1] == "joint_s0"
    assert "SKIP eight_gpm_ne70_s0 (closed on the record" in log


def test_e3_trains_nothing_once_the_results_are_open(tmp_path):
    opened = tmp_path / "res" / "e3" / "opened.json"
    opened.parent.mkdir(parents=True)
    opened.write_text("{}")
    done, log = dry(tmp_path, "queue_e3.sh", ["--deadline", iso(1000)])
    assert done.returncode == 1 and started(log) == [] and "QUEUE DONE FAILED: results open" in log


def test_e3_an_identity_failure_skips_the_joint_references(tmp_path):
    done, log = dry(tmp_path, "queue_e3.sh", ["--deadline", iso(1000), "--seeds", "0"],
                    QUEUE_FAIL_STEP="four_gpm_e999_s0", QUEUE_IDENTITY_FAIL="four_gpm_e999_s0")
    assert done.returncode == 1 and not [s for s in started(log) if s.startswith("joint")]


def test_e3_a_deadline_in_the_main_block_never_starts_ne70(tmp_path):
    done, log = dry(tmp_path, "queue_e3.sh", ["--deadline", iso(6), "--seeds", "0 1"])
    assert done.returncode == 0 and not [s for s in started(log) if "ne70" in s]


def test_e3_main_eval_rule_lists_the_queue_s_arms():
    import yaml

    rule = yaml.safe_load((ROOT / "configs/analysis/main_eval.yaml").read_text())
    queue = (ROOT / "scripts/queue_e3.sh").read_text()
    arms = re.search(r'^ARMS="([^"]+)"', queue, re.M).group(1).split()
    assert sorted(rule["arms"].values()) == sorted(arms)
    for c in rule["comparisons"].values():
        assert {c["a"], c["b"]} <= set(rule["arms"])
        assert "adaptive_f07" not in (c["a"], c["b"])        # descriptive only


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
    for skipped in ("four_gpm_ne90_s0", "four_gpm_e99_s0", "four_gpm_ne70_s0", "eight_gpm_s0", "eight_gpm_ne90_s0",
                    "four_gpm_e999_s0", "eight_gpm_e999_s0"):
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


# ---- the Piper pot_stove queue (8 Dec 2026): alone, forward GPM e999 stage 3, the gated and recoverable reverse run ----

POT_FWD_CHECKS = ["offline_fwd_pot", "relight_fwd_pot", "offline_fwd_sausage", "relight_fwd_sausage", "offline_fwd_grape",
                  "relight_fwd_grape", "start_fwd_grape", "offline_fwd_carrot", "relight_fwd_carrot", "release_pair_fwd"]
POT_REV_CHECKS = ["offline_rev_s1_pot", "offline_rev_s1_sausage", "offline_rev_s2_pot", "offline_rev_s2_sausage",
                  "offline_rev_s2_carrot", "offline_rev_s3_pot", "offline_rev_s3_sausage", "offline_rev_s3_carrot",
                  "offline_rev_s3_grape", "relight_rev_pot", "relight_rev_sausage", "relight_rev_carrot",
                  "relight_rev_grape", "start_rev_grape", "release_pair_rev"]
POT_ORDER = ["train_alone", "train_fwd", "offline_alone", "relight_alone", *POT_FWD_CHECKS, "stats_fit", "train_rev",
             *POT_REV_CHECKS]
POT_REV = "res/piper_cl/piper_potstove_sausage_carrot_grape__gpm_projected_adam_e999__seed0"
POT_ALONE_CK = "res/piper_potstove/shift8/single__piper__pot_stove_trim2_ho10_336__seed0/checkpoints/final.pt"


def pot(tmp_path, hours, logs="logs", **env_extra):
    """One dry launch of queue_piper_potstove.sh with its own log root; returns (process, queue.log, step logs)."""
    root = tmp_path / logs
    env = {**os.environ, "QUEUE_DRY_RUN": "1", "QUEUE_NOW": str(NOW), "QUEUE_LOG_ROOT": str(root),
           "QUEUE_RESULTS_ROOT": str(tmp_path / "res"), "GPU_LOCK_FILE": str(tmp_path / "gpu.lock"),
           **{k: str(v) for k, v in env_extra.items()}}
    env.pop("GPU_LOCK_HELD", None)
    done = subprocess.run(["bash", str(ROOT / "scripts" / "queue_piper_potstove.sh"), "--deadline", iso(hours)], env=env,
                          capture_output=True, text=True, timeout=300)
    (qdir,) = sorted(root.glob("queue_*"))
    steps = {p.stem: p.read_text() for p in qdir.glob("*.log") if p.name != "queue.log"}
    return done, (qdir / "queue.log").read_text(), steps


def sha(data: bytes) -> str:
    import hashlib
    return hashlib.sha256(data).hexdigest()


def helper(*args) -> str:
    import sys
    out = subprocess.run([sys.executable, str(ROOT / "scripts/hw/piper_stage_checkpoint.py"), *map(str, args)],
                         capture_output=True, text=True, check=True)
    return out.stdout.strip()


def partial_reverse(tmp_path, stages, init: bytes, alone: bytes = b"alone-v1"):
    """A reverse run that died after ``stages`` (stage checkpoints present), stage 0 adopted from ``init``."""
    ck = tmp_path / POT_ALONE_CK
    ck.parent.mkdir(parents=True, exist_ok=True)
    ck.write_bytes(alone)
    rev = tmp_path / POT_REV
    (rev / "checkpoints").mkdir(parents=True)
    (rev / "train").mkdir()
    for k in stages:
        (rev / "checkpoints" / f"stage{k}.pt").write_bytes(f"stage{k}".encode())
    (rev / "train" / "stage0_record.json").write_text(json.dumps({"init_checkpoint": {"sha256": sha(init)}}))
    return rev


def test_potstove_queue_runs_alone_forward_then_the_gated_reverse(tmp_path):
    done, log, steps = pot(tmp_path, 1000)
    assert done.returncode == 0, log
    assert started(log) == POT_ORDER and "QUEUE DONE ok" in log
    assert "--start-stage 3" in steps["train_fwd"] and "--comparison after pot_stove" in steps["release_pair_fwd"]
    rev = steps["train_rev"]
    for arg in ("--curriculum piper_potstove_sausage_carrot_grape", "--method gpm_e999", "--embodiment agilex_piper_table2_336",
                "--policy flowpolicy_base_t1300", "--steps-per-task 36200", "--amp", "--augment-shift-px 8",
                "--init-stage0-checkpoint", "--no-eval", "--no-t1-check"):
        assert arg in rev, arg
    assert "25.50 h with checks" in log
    assert "--tasks carrot" in steps["release_pair_rev"] and "after grape" in steps["release_pair_rev"]
    assert "stage1.pt" in steps["offline_rev_s1_pot"] and "stage3.pt" in steps["offline_rev_s3_grape"]


def test_potstove_queue_stops_at_the_deadline(tmp_path):
    done, log, _ = pot(tmp_path, 5)
    assert done.returncode == 0 and started(log) == [] and "QUEUE STOPPED (deadline)" in log


def test_potstove_reverse_is_admitted_only_with_its_checks(tmp_path):
    # training alone (24.3 h + the 15 min margin) would fit in 25 h; with its checks (25.5 h) it does not
    done, log, _ = pot(tmp_path / "a", 25.0)
    assert "train_rev" not in started(log) and "STOP before train_rev: 25.50 h" in log
    assert "QUEUE STOPPED (deadline)" in log and started(log)[:-1] == POT_ORDER[:started(log).index("stats_fit")]
    done, log, _ = pot(tmp_path / "b", 26.0)
    assert "train_rev" in started(log)


def test_potstove_failed_stats_report_never_admits_the_reverse_run(tmp_path):
    done, log, _ = pot(tmp_path, 1000, "l1", QUEUE_FAIL_STEP="stats_fit")
    assert done.returncode == 1 and "train_rev" not in started(log) and "stats gate FAILED" in log
    assert "QUEUE DONE FAILED: stats_gate" in log
    report = tmp_path / "res/piper_potstove/stats_fit_rev.json"
    assert report.read_text().startswith("failed ")
    done, log, _ = pot(tmp_path, 1000, "l2", QUEUE_FAIL_STEP="stats_fit")   # the failed report is not trusted
    assert "stats_fit" in started(log) and "train_rev" not in started(log)
    done, log, _ = pot(tmp_path, 1000, "l3")
    assert done.returncode == 0 and "stats_fit" in started(log) and "train_rev" in started(log)


def test_potstove_gate_reruns_when_the_alone_checkpoint_changes(tmp_path):
    done, log, _ = pot(tmp_path, 14, "l1")                 # the reverse run does not fit; the gate passes
    assert "stats gate: passed" in log and "train_rev" not in started(log)
    done, log, _ = pot(tmp_path, 14, "l2")
    assert "stats gate: a valid pass" in log and "stats_fit" not in started(log)
    (tmp_path / POT_ALONE_CK).write_bytes(b"retrained")    # an alone retry wrote another final.pt
    done, log, _ = pot(tmp_path, 14, "l3")
    assert "stats_fit" in started(log) and "stats gate: passed" in log


def test_potstove_alone_retry_then_gate_then_reverse(tmp_path):
    done, log, _ = pot(tmp_path, 1000, QUEUE_FAIL_ONCE="train_alone")
    s = started(log)
    assert done.returncode == 0 and "QUEUE DONE ok" in log, log
    assert "SKIP the reverse run: no pot_stove-alone checkpoint yet" in log
    first, second = [i for i, x in enumerate(s) if x == "train_alone"]
    assert first < s.index("train_fwd") < second < s.index("stats_fit") < s.index("train_rev")
    assert s[-len(POT_REV_CHECKS):] == POT_REV_CHECKS


def test_potstove_recovers_the_reverse_run_twice_from_its_last_stages(tmp_path):
    rev = partial_reverse(tmp_path, (0, 1), init=b"alone-v1")
    done, log, steps = pot(tmp_path, 1000, "l1")
    assert done.returncode == 0, log
    assert "recovered, resuming" in log and "--start-stage 2" in steps["train_rev"]
    assert "13.60 h with checks" in log                      # carrot and grape, their captures, the checks
    (first,) = sorted((rev.parent / "interrupted").iterdir())
    assert f"--resume-run {first} " in steps["train_rev"]
    assert str(first / "checkpoints/stage1.pt") in steps["offline_rev_s1_pot"]   # found through the resume chain
    assert str(rev / "checkpoints/stage3.pt") in steps["offline_rev_s3_pot"]
    # the resumed run dies in grape's stage: recover again, from its stage2.pt
    (rev / "checkpoints" / "stage3.pt").unlink()
    done, log, steps = pot(tmp_path, 1000, "l2")
    assert done.returncode == 0, log
    assert "--start-stage 3" in steps["train_rev"] and "7.40 h with checks" in log     # grape, its capture, the checks
    archived = sorted((rev.parent / "interrupted").iterdir())
    assert len(archived) == 2
    second = next(a for a in archived if a != first)
    assert helper("path", rev, 1) == str(first / "checkpoints/stage1.pt")
    assert helper("path", rev, 2) == str(second / "checkpoints/stage2.pt")
    assert helper("path", rev, 3) == str(rev / "checkpoints/stage3.pt")
    assert helper("init-sha", rev) == sha(b"alone-v1")      # read from stage 0's owner, two links back
    assert f"--stage1 {second / 'checkpoints/stage2.pt'}" in steps["release_pair_rev"]


def test_potstove_recovery_falls_back_when_a_resume_is_refused(tmp_path):
    partial_reverse(tmp_path, (0, 1), init=b"alone-v1")
    done, log, steps = pot(tmp_path, 1000, QUEUE_FAIL_STEP="resume_check_1")
    assert "is refused; trying an earlier stage" in log and "--start-stage 1" in steps["train_rev"]


def test_potstove_recovery_starts_fresh_when_stage0_is_another_alone_model(tmp_path):
    rev = partial_reverse(tmp_path, (0, 1, 2), init=b"an older alone model")
    done, log, steps = pot(tmp_path, 1000)
    assert "starting fresh" in log and "--init-stage0-checkpoint" in steps["train_rev"]
    assert "--resume-run" not in steps["train_rev"] and len(list((rev.parent / "interrupted").iterdir())) == 1


def test_potstove_curricula_and_the_registry_entry():
    from flowcl.data.curriculum import load_curriculum
    from flowcl.data.piper_tasks import get_task

    three = load_curriculum("piper_grape_carrot_sausage")
    fwd, rev = load_curriculum("piper_grape_carrot_sausage_potstove"), load_curriculum("piper_potstove_sausage_carrot_grape")
    assert [s.record() for s in fwd.stages[:3]] == [s.record() for s in three.stages]
    assert fwd.stages[3].task_key == "piper/pot_stove_trim2_ho10_336" and fwd.stages[3].steps_factor == 1
    assert [s.task_key for s in rev.stages] == [s.task_key for s in fwd.stages][::-1]
    assert [s.steps_factor for s in rev.stages] == [1, 2, 1, 1]
    for stage in (*fwd.stages, *rev.stages):
        assert stage.n_demos == get_task(stage.task_key.split("/", 1)[1]).n_train
    task = get_task("pot_stove_trim2_ho10_336")
    (src,) = task.sources
    assert src.held_out == (5, 16, 27, 38, 49, 60, 71, 82, 93, 104) and src.exclude == (109,)
    assert not set(src.held_out) & set(src.exclude) and task.n_episodes == 120 - len(src.exclude) == 119
    assert task.holdout == 10 and task.n_train == 109
    assert task.embodiment == "agilex_piper_table2_336" and task.trim_start_rad and task.trim_end_rad


# ---- the three-task reverse queue (10 Dec 2026): sausage (adopted) -> carrot -> grape under GPM e999, gated, recoverable

REV3_CHECKS = ["offline_rev_s1_sausage", "offline_rev_s1_carrot", "offline_rev_s2_sausage", "offline_rev_s2_carrot",
               "offline_rev_s2_grape", "relight_rev_sausage", "relight_rev_carrot", "relight_rev_grape",
               "start_rev_grape", "release_pair_rev"]
REV3_ORDER = ["stats_fit", "train_rev", *REV3_CHECKS]
REV3 = "res/piper_cl/piper_sausage_carrot_grape__gpm_projected_adam_e999__seed0"
REV3_ALONE_CK = "res/piper_sausage/shift8/single__piper__sausage_pan_lid_trim2_ho10_336__seed0/checkpoints/final.pt"


def rev3(tmp_path, hours, logs="logs", alone: bytes | None = b"sausage-v1", **env_extra):
    """One dry launch of queue_piper_rev3.sh in tmp_path (a sausage final.pt placed there unless alone is None)."""
    ck = tmp_path / REV3_ALONE_CK
    if alone is not None and not ck.exists():
        ck.parent.mkdir(parents=True, exist_ok=True)
        ck.write_bytes(alone)
    root = tmp_path / logs
    env = {**os.environ, "QUEUE_DRY_RUN": "1", "QUEUE_NOW": str(NOW), "QUEUE_LOG_ROOT": str(root),
           "QUEUE_RESULTS_ROOT": str(tmp_path / "res"), "GPU_LOCK_FILE": str(tmp_path / "gpu.lock"),
           **{k: str(v) for k, v in env_extra.items()}}
    env.pop("GPU_LOCK_HELD", None)
    done = subprocess.run(["bash", str(ROOT / "scripts" / "queue_piper_rev3.sh"), "--deadline", iso(hours)], env=env,
                          capture_output=True, text=True, timeout=300)
    (qdir,) = sorted(root.glob("queue_*"))
    steps = {p.stem: p.read_text() for p in qdir.glob("*.log") if p.name != "queue.log"}
    return done, (qdir / "queue.log").read_text(), steps


def partial_rev3(tmp_path, stages, init: bytes, alone: bytes = b"sausage-v1"):
    """A three-task reverse run that died after ``stages``, stage 0 adopted from ``init``."""
    ck = tmp_path / REV3_ALONE_CK
    ck.parent.mkdir(parents=True, exist_ok=True)
    ck.write_bytes(alone)
    rev = tmp_path / REV3
    (rev / "checkpoints").mkdir(parents=True)
    (rev / "train").mkdir()
    for k in stages:
        (rev / "checkpoints" / f"stage{k}.pt").write_bytes(f"stage{k}".encode())
    (rev / "train" / "stage0_record.json").write_text(json.dumps({"init_checkpoint": {"sha256": sha(init)}}))
    return rev


def test_rev3_queue_gates_trains_then_checks(tmp_path):
    done, log, steps = rev3(tmp_path, 1000)
    assert done.returncode == 0, log
    assert started(log) == REV3_ORDER and log.rstrip().endswith("QUEUE DONE ok")
    train = steps["train_rev"]
    for arg in ("--curriculum piper_sausage_carrot_grape", "--method gpm_e999", "--embodiment agilex_piper_table2_336",
                "--policy flowpolicy_base_t1300", "--steps-per-task 36200", "--amp", "--augment-shift-px 8",
                f"--init-stage0-checkpoint {tmp_path / REV3_ALONE_CK}", "--no-eval", "--no-t1-check"):
        assert arg in train, arg
    assert "--resume-run" not in train and "13.40 h with checks" in log
    assert "stage1.pt" in steps["offline_rev_s1_sausage"] and "stage2.pt" in steps["offline_rev_s2_grape"]
    pair = steps["release_pair_rev"]
    assert "--tasks carrot" in pair and "after grape" in pair and "stage1.pt" in pair and "stage2.pt" in pair


def test_rev3_passes_registry_task_names_to_the_checks(tmp_path):
    from flowcl.data.piper_tasks import get_task

    done, log, steps = rev3(tmp_path, 1000)
    assert done.returncode == 0, log
    for name in ("stats_fit", "stats_verify"):
        (tasks,) = re.findall(r"--tasks (.+?)(?: --out|$)", steps[name].splitlines()[0])
        assert tasks.split() == ["carrot_pot_trim2_ho10_336", "new_grape_plus_trim2_ho10_336"], name
        for task in tasks.split():
            assert get_task(task).name == task, name
    named = {s: re.search(r"--(?:eval-)?task (\S+)", steps[s]).group(1) for s in REV3_CHECKS if s != "release_pair_rev"}
    for step, task in named.items():
        assert get_task(task).name == task, step
    assert {named[s] for s in named if s.endswith("_grape")} == {"new_grape_plus_trim2_ho10_336"}
    with pytest.raises(ValueError):
        get_task("carrot")                       # the short names the release check takes are not registry names


def test_rev3_stops_at_the_deadline(tmp_path):
    done, log, _ = rev3(tmp_path / "a", 0.4)
    assert done.returncode == 0 and started(log) == [] and "QUEUE STOPPED (deadline)" in log
    done, log, _ = rev3(tmp_path / "b", 5)       # the gate fits, the run does not
    assert done.returncode == 0 and started(log) == ["stats_fit"] and "STOP before train_rev: 13.40 h" in log
    assert "QUEUE STOPPED (deadline)" in log and "QUEUE DONE ok" not in log


def test_rev3_is_admitted_only_with_its_checks(tmp_path):
    # training alone (12.6 h + the 15 min margin) would fit in 13.5 h; with its checks (13.4 h) it does not
    done, log, _ = rev3(tmp_path / "a", 13.5)
    assert "train_rev" not in started(log) and "STOP before train_rev: 13.40 h" in log
    done, log, _ = rev3(tmp_path / "b", 13.7)
    assert "train_rev" in started(log)


def test_rev3_failed_stats_report_never_admits_the_run(tmp_path):
    done, log, _ = rev3(tmp_path, 1000, "l1", QUEUE_FAIL_STEP="stats_fit")
    assert done.returncode == 1 and "train_rev" not in started(log) and "stats gate FAILED" in log
    assert "QUEUE DONE FAILED: stats_gate" in log
    assert (tmp_path / "res/piper_sausage/stats_fit_rev3.json").read_text().startswith("failed ")
    done, log, _ = rev3(tmp_path, 1000, "l2")    # the failed report is not trusted: the check reruns
    assert done.returncode == 0 and started(log)[:2] == ["stats_fit", "train_rev"]


def test_rev3_without_the_sausage_checkpoint_fails(tmp_path):
    done, log, _ = rev3(tmp_path, 1000, alone=None)
    assert done.returncode == 1 and started(log) == [] and "no sausage-alone checkpoint" in log
    assert "QUEUE DONE FAILED: stats_gate" in log


def test_rev3_recovers_from_its_last_stage(tmp_path):
    rev = partial_rev3(tmp_path, (0, 1), init=b"sausage-v1")
    done, log, steps = rev3(tmp_path, 1000)
    assert done.returncode == 0, log
    assert "recovered, resuming" in log and "--start-stage 2" in steps["train_rev"]
    assert "7.00 h with checks" in log                        # grape, its capture, the checks
    (first,) = sorted((rev.parent / "interrupted").iterdir())
    assert f"--resume-run {first} " in steps["train_rev"]
    assert str(first / "checkpoints/stage1.pt") in steps["offline_rev_s1_carrot"]   # found through the resume chain
    assert str(rev / "checkpoints/stage2.pt") in steps["offline_rev_s2_grape"]
    assert f"--stage1 {first / 'checkpoints/stage1.pt'}" in steps["release_pair_rev"]


def test_rev3_starts_fresh_when_stage0_is_another_model(tmp_path):
    rev = partial_rev3(tmp_path, (0, 1), init=b"an older sausage model")
    done, log, steps = rev3(tmp_path, 1000)
    assert "starting fresh" in log and "--init-stage0-checkpoint" in steps["train_rev"]
    assert "--resume-run" not in steps["train_rev"] and len(list((rev.parent / "interrupted").iterdir())) == 1


def test_rev3_in_a_window(tmp_path):
    ck = tmp_path / REV3_ALONE_CK
    ck.parent.mkdir(parents=True)
    ck.write_bytes(b"sausage-v1")
    done, text = dry(tmp_path, "queue_window.sh", ["--deadline", iso(1000), "--no-e3", "--piper-queue", "rev3"])
    assert done.returncode == 0, text
    assert started(text) == REV3_ORDER and "QUEUE DONE ok" in text and "WINDOW DONE piper=0 e3=-" in text
    assert (tmp_path / REV3 / "checkpoints" / "stage2.pt").exists()     # the placeholders stay in the scratch root


def test_rev3_curriculum_reverses_the_forward_three():
    from flowcl.data.curriculum import load_curriculum
    from flowcl.data.piper_tasks import get_task

    fwd, rev = load_curriculum("piper_grape_carrot_sausage"), load_curriculum("piper_sausage_carrot_grape")
    assert [s.task_key for s in rev.stages] == [s.task_key for s in fwd.stages][::-1]
    assert [s.steps_factor for s in rev.stages] == [1, 1, 1]
    for stage in rev.stages:
        assert stage.n_demos == get_task(stage.task_key.split("/", 1)[1]).n_train


# ---- the forward three-task design's baselines (11 Dec 2026): seq_ft and LoRA on e999's path (LoRA's stage 2 added
# 14 Dec), per-task LoRA for sausage; validated outputs

BASE_CL = "res/piper_cl"
BASE_SEQ_A = f"{BASE_CL}/piper_grape_carrot__seq_ft__seed0"
BASE_SEQ_B = f"{BASE_CL}/piper_grape_carrot_sausage__seq_ft__seed0"
BASE_LORA_C = f"{BASE_CL}/piper_grape_carrot__lora__seed0"
BASE_LORA_S = f"{BASE_CL}/piper_grape_sausage__lora__seed0"
BASE_LORA_B = f"{BASE_CL}/piper_grape_carrot_sausage__lora__seed0"
BASE_GRAPE_CK = "res/piper_weekend/plus45_shift8/single__piper__new_grape_plus_trim2_ho10_336__seed0/checkpoints/final.pt"
BASE_SEQ_A_CHECKS = ["offline_seqft_s1_grape", "offline_seqft_s1_carrot", "relight_seqft_s1_grape",
                     "relight_seqft_s1_carrot", "start_seqft_s1_grape"]
BASE_SEQ_B_CHECKS = ["offline_seqft_s2_grape", "offline_seqft_s2_carrot", "offline_seqft_s2_sausage",
                     "relight_seqft_s2_grape", "relight_seqft_s2_carrot", "relight_seqft_s2_sausage",
                     "start_seqft_s2_grape", "start_seqft_s2_sausage", "release_pair_seqft"]
BASE_LORA_C_CHECKS = ["offline_lora_carrot", "relight_lora_carrot", "start_lora_carrot",
                      "offline_lora_s1_grape", "relight_lora_s1_grape", "start_lora_s1_grape"]
BASE_LORA_B_CHECKS = ["offline_lora_s2_grape", "offline_lora_s2_carrot", "offline_lora_s2_sausage",
                      "relight_lora_s2_grape", "relight_lora_s2_carrot", "relight_lora_s2_sausage",
                      "start_lora_s2_grape", "start_lora_s2_sausage", "release_pair_lora"]
BASE_LORA_S_CHECKS = ["offline_lora_sausage", "relight_lora_sausage", "start_lora_sausage"]
BASE_REPLAY_A = f"{BASE_CL}/piper_grape_carrot__replay_p20__seed0"
BASE_REPLAY_B = f"{BASE_CL}/piper_grape_carrot_sausage__replay_p20__seed0"
BASE_REPLAY_A_CHECKS = [c.replace("seqft", "replay") for c in BASE_SEQ_A_CHECKS]
BASE_REPLAY_B_CHECKS = [c.replace("seqft", "replay") for c in BASE_SEQ_B_CHECKS]
BASE_ORDER = ["stats_fit", "seqft_a", *BASE_SEQ_A_CHECKS, "seqft_b", *BASE_SEQ_B_CHECKS,
              "lora_carrot", *BASE_LORA_C_CHECKS, "lora_b", *BASE_LORA_B_CHECKS, "lora_sausage", *BASE_LORA_S_CHECKS,
              "replay_a", *BASE_REPLAY_A_CHECKS, "replay_b", *BASE_REPLAY_B_CHECKS]


def replay_need_h() -> tuple[str, str]:
    """replay_a's admission (both halves and their checks) and replay_b's, as the queue computes them."""
    text = (ROOT / "scripts" / "queue_piper_baselines.sh").read_text()
    s_per_step = float(re.search(r"^REPLAY_S_PER_STEP=([0-9.]+)", text, re.M).group(1))
    a, b = round(36200 * s_per_step / 3600, 2), round(72400 * s_per_step / 3600, 2)
    return f"{a + 0.3 + b + 0.6:.2f}", f"{b + 0.6:.2f}"


def outputs_module():
    spec = importlib.util.spec_from_file_location("outputs", ROOT / "scripts/hw/piper_queue_outputs.py")
    out = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(out)
    return out


def baselines(tmp_path, hours, logs="logs", grape: bytes | None = b"grape-v1", **env_extra):
    """One dry launch of queue_piper_baselines.sh in tmp_path (the grape final.pt placed there unless grape is None)."""
    ck = tmp_path / BASE_GRAPE_CK
    if grape is not None and not ck.exists():
        ck.parent.mkdir(parents=True, exist_ok=True)
        ck.write_bytes(grape)
    root = tmp_path / logs
    env = {**os.environ, "QUEUE_DRY_RUN": "1", "QUEUE_NOW": str(NOW), "QUEUE_LOG_ROOT": str(root),
           "QUEUE_RESULTS_ROOT": str(tmp_path / "res"), "GPU_LOCK_FILE": str(tmp_path / "gpu.lock"),
           **{k: str(v) for k, v in env_extra.items()}}
    env.pop("GPU_LOCK_HELD", None)
    done = subprocess.run(["bash", str(ROOT / "scripts" / "queue_piper_baselines.sh"), "--deadline", iso(hours)],
                          env=env, capture_output=True, text=True, timeout=300)
    (qdir,) = sorted(root.glob("queue_*"))
    steps = {p.stem: p.read_text() for p in qdir.glob("*.log") if p.name != "queue.log"}
    return done, (qdir / "queue.log").read_text(), steps


def test_baselines_queue_trains_on_the_forward_path_then_checks(tmp_path):
    done, log, steps = baselines(tmp_path, 1000)
    assert done.returncode == 0, log
    assert started(log) == BASE_ORDER and log.rstrip().endswith("QUEUE DONE ok")
    grape = tmp_path / BASE_GRAPE_CK
    recipe = ("--embodiment agilex_piper_table2_336", "--policy flowpolicy_base_t1300", "--seed 0", "--amp",
              "--steps-per-task 36200", "--no-eval", "--no-t1-check", "--augment-shift-px 8", "--augment-daylight 0.3")
    for step, curriculum, method in (("seqft_a", "piper_grape_carrot", "seq_ft"),
                                     ("seqft_b", "piper_grape_carrot_sausage", "seq_ft"),
                                     ("lora_carrot", "piper_grape_carrot", "lora"),
                                     ("lora_b", "piper_grape_carrot_sausage", "lora"),
                                     ("lora_sausage", "piper_grape_sausage", "lora"),
                                     ("replay_a", "piper_grape_carrot", "replay_p20"),
                                     ("replay_b", "piper_grape_carrot_sausage", "replay_p20")):
        for arg in (*recipe, f"--curriculum {curriculum} ", f"--method {method} ", f"--results-root {tmp_path / BASE_CL}"):
            assert arg in steps[step], (step, arg)
    for step in ("seqft_a", "lora_carrot", "lora_sausage", "replay_a"):
        assert f"--init-stage0-checkpoint {grape}" in steps[step] and "--resume-run" not in steps[step]
    for step, src in (("seqft_b", BASE_SEQ_A), ("lora_b", BASE_LORA_C), ("replay_b", BASE_REPLAY_A)):
        b = steps[step]
        assert f"--resume-run {tmp_path / src} --start-stage 2 --resume-sha256 {sha(b'dry-ckpt')}" in b
        assert "--init-stage0-checkpoint" not in b
    for step, one, two in (("release_pair_seqft", BASE_SEQ_A, BASE_SEQ_B), ("release_pair_lora", BASE_LORA_C, BASE_LORA_B),
                           ("release_pair_replay", BASE_REPLAY_A, BASE_REPLAY_B)):
        pair = steps[step]
        assert f"--stage1 {tmp_path / one}/checkpoints/stage1.pt" in pair
        assert f"--stage2 {tmp_path / two}/checkpoints/stage2.pt" in pair and "after sausage" in pair
        assert "--tasks" not in pair                               # e999's pair check: grape and carrot (the default)
    for step in BASE_SEQ_A_CHECKS:
        assert f"{BASE_SEQ_A}/checkpoints/stage1.pt" in steps[step], step
    for step in BASE_SEQ_B_CHECKS[:-1]:
        assert f"{BASE_SEQ_B}/checkpoints/stage2.pt" in steps[step], step
    for step in BASE_LORA_C_CHECKS:
        assert f"{BASE_LORA_C}/checkpoints/stage1.pt" in steps[step], step
    for step in BASE_LORA_B_CHECKS[:-1]:
        assert f"{BASE_LORA_B}/checkpoints/stage2.pt" in steps[step], step
    for step in BASE_LORA_S_CHECKS:
        assert f"{BASE_LORA_S}/checkpoints/stage1.pt" in steps[step], step
    for step in BASE_REPLAY_A_CHECKS:
        assert f"{BASE_REPLAY_A}/checkpoints/stage1.pt" in steps[step], step
    for step in BASE_REPLAY_B_CHECKS[:-1]:
        assert f"{BASE_REPLAY_B}/checkpoints/stage2.pt" in steps[step], step
    for name in ("seqft_a", "seqft_b", "lora_carrot", "lora_b", "replay_a", "replay_b"):
        assert f"pairing {name}: seed namespace piper_grape_carrot__seq_ft__seed0" in log
    assert "pairing lora_sausage: seed namespace piper_grape_sausage__seq_ft__seed0" in log


def test_baselines_reports_are_the_ones_the_ready_check_reads(tmp_path):
    spec = importlib.util.spec_from_file_location("outputs", ROOT / "scripts/hw/piper_queue_outputs.py")
    out = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(out)
    done, log, _ = baselines(tmp_path, 1000)
    assert done.returncode == 0, log
    cl = tmp_path / BASE_CL
    assert sorted(p.name for p in cl.iterdir()) == sorted(out.BASELINE_RUNS)
    for name, reports in out.BASELINE_REPORTS.items():
        written = sorted(str(p.relative_to(cl / name)) for p in (cl / name).rglob("*.json")
                         if "check" in str(p.relative_to(cl / name)))
        assert written == sorted(reports), name
        stage, task, steps, namespace = out.BASELINE_RUNS[name]
        parent = cl / out.BASELINE_PARENTS[name] / "checkpoints" / "stage1.pt" if name in out.BASELINE_PARENTS else None
        assert out.check_run(cl / name, stage, task, steps, dry=True, parent=parent)[0] == out.VALID
        assert out.check_namespace(cl / name, namespace)[0] == out.VALID


def test_baselines_relaunch_skips_every_valid_output(tmp_path):
    baselines(tmp_path, 1000, "l1")
    done, log, _ = baselines(tmp_path, 1000, "l2")
    assert done.returncode == 0 and started(log) == [] and "QUEUE DONE ok" in log
    assert "stats gate: a valid pass" in log and log.count("SKIP ") == len(BASE_ORDER) - 1   # all but stats_fit
    assert "MOVED" not in log


def test_baselines_stop_at_the_deadline(tmp_path):
    done, log, _ = baselines(tmp_path / "a", 0.4)
    assert done.returncode == 0 and started(log) == [] and "QUEUE STOPPED (deadline)" in log
    done, log, _ = baselines(tmp_path / "b", 5)                  # the gate fits, seq_ft's two halves do not
    assert started(log) == ["stats_fit"] and "STOP before seqft_a: 20.81 h" in log
    assert "QUEUE STOPPED (deadline)" in log and "QUEUE DONE ok" not in log


def test_baselines_seqft_is_admitted_only_with_both_halves_and_their_checks(tmp_path):
    done, log, _ = baselines(tmp_path / "a", 21.0)               # 20.81 h + the 15 min margin does not fit
    assert "seqft_a" not in started(log) and "STOP before seqft_a: 20.81 h" in log
    done, log, _ = baselines(tmp_path / "b", 21.1)
    assert "seqft_a" in started(log)


def test_baselines_failed_stats_gate_trains_nothing(tmp_path):
    done, log, _ = baselines(tmp_path, 1000, "l1", QUEUE_FAIL_STEP="stats_fit")
    assert done.returncode == 1 and set(started(log)) == {"stats_fit"} and "stats gate FAILED" in log
    assert "QUEUE DONE FAILED: stats_gate" in log
    done, log, _ = baselines(tmp_path, 1000, "l2")               # the failed report is not trusted: the check reruns
    assert done.returncode == 0 and started(log)[:2] == ["stats_fit", "seqft_a"]


def test_baselines_preflight_needs_the_pinned_grape_model(tmp_path):
    done, log, _ = baselines(tmp_path / "a", 1000, grape=None)
    assert done.returncode == 1 and started(log) == [] and "QUEUE DONE FAILED: preflight" in log
    done, log, _ = baselines(tmp_path / "b", 1000, grape=b"another grape", QUEUE_GRAPE_SHA=sha(b"grape-v1"))
    assert done.returncode == 1 and started(log) == [] and "QUEUE DONE FAILED: preflight" in log


def test_baselines_partial_runs_are_moved_aside_and_redone(tmp_path):
    baselines(tmp_path, 1000, "l1")
    seq_b, lora_s = tmp_path / BASE_SEQ_B, tmp_path / BASE_LORA_S
    (seq_b / "checkpoints" / "stage2.pt").unlink()               # died during sausage's stage
    (seq_b / "train" / "stage2_record.json").unlink()
    (lora_s / "checkpoints" / "stage1.pt").unlink()
    (lora_s / "train" / "stage1_record.json").unlink()
    done, log, steps = baselines(tmp_path, 1000, "l2")
    assert done.returncode == 0, log
    assert started(log) == ["seqft_b", *BASE_SEQ_B_CHECKS, "lora_sausage", *BASE_LORA_S_CHECKS]
    assert f"MOVED partial {seq_b}" in log and f"MOVED partial {lora_s}" in log
    assert f"--resume-run {tmp_path / BASE_SEQ_A} --start-stage 2" in steps["seqft_b"]
    assert "--init-stage0-checkpoint" in steps["lora_sausage"]
    assert len(list((tmp_path / BASE_CL / "interrupted").iterdir())) == 2


def test_baselines_truncated_checkpoint_and_report_are_redone(tmp_path):
    baselines(tmp_path, 1000, "l1")
    lora_c, seq_b = tmp_path / BASE_LORA_C, tmp_path / BASE_SEQ_B
    (lora_c / "checkpoints" / "stage1.pt").write_bytes(b"dry-")  # a write cut short
    (seq_b / "offline_check_sausage.json").write_text("{\"held_out\": ")
    done, log, _ = baselines(tmp_path, 1000, "l2")
    assert done.returncode == 0, log
    assert started(log) == ["offline_seqft_s2_sausage", "lora_carrot", *BASE_LORA_C_CHECKS, "lora_b", *BASE_LORA_B_CHECKS]
    assert f"MOVED invalid (see validate.log) {lora_c}" in log
    assert f"MOVED stale (lora_carrot is trained again) {tmp_path / BASE_LORA_B}" in log
    assert f"MOVED invalid {seq_b / 'offline_check_sausage.json'}" in log
    assert list(seq_b.glob("offline_check_sausage.json.invalid.*"))


def test_baselines_stale_seqft_b_goes_with_a_redone_seqft_a(tmp_path):
    baselines(tmp_path, 1000, "l1")
    (tmp_path / BASE_SEQ_A / "train" / "stage1_record.json").unlink()   # seqft_a no longer validates
    done, log, _ = baselines(tmp_path, 1000, "l2")
    assert done.returncode == 0, log
    assert started(log) == ["seqft_a", *BASE_SEQ_A_CHECKS, "seqft_b", *BASE_SEQ_B_CHECKS]
    assert "stale (seqft_a is trained again)" in log


def test_baselines_output_that_does_not_validate_fails_its_step(tmp_path):
    done, log, _ = baselines(tmp_path, 1000, QUEUE_DRY_TRUNCATE="lora_carrot")
    assert done.returncode == 1 and "lora_carrot exited 0 but its output does not validate" in log
    assert "QUEUE DONE FAILED: lora_carrot" in log
    assert not set(BASE_LORA_C_CHECKS) & set(started(log))          # no checks on a broken checkpoint
    assert not {"lora_b", *BASE_LORA_B_CHECKS} & set(started(log))   # and no stage 2 on it
    assert "start_lora_sausage" in started(log) and "release_pair_seqft" in started(log)


def test_baselines_stale_lora_b_goes_with_a_redone_lora_carrot(tmp_path):
    baselines(tmp_path, 1000, "l1")
    (tmp_path / BASE_LORA_C / "train" / "stage1_record.json").unlink()  # lora_carrot no longer validates
    done, log, _ = baselines(tmp_path, 1000, "l2")
    assert done.returncode == 0, log
    assert started(log) == ["lora_carrot", *BASE_LORA_C_CHECKS, "lora_b", *BASE_LORA_B_CHECKS]
    assert "stale (lora_carrot is trained again)" in log


def test_baselines_lora_b_alone_after_the_weekend(tmp_path):
    # 14 Dec: every weekend output is there and valid, lora_b and the new checks are not: only they run, and lora_b is
    # admitted only with its 16.89 h (training and checks) and the 15 min margin before the deadline.
    baselines(tmp_path, 1000, "l1")
    for kind in ("offline", "relight", "start"):
        (tmp_path / BASE_LORA_C / f"{kind}_check_grape.json").unlink()
    shutil.rmtree(tmp_path / BASE_LORA_B)
    done, log, _ = baselines(tmp_path, 17.1, "l2")
    assert started(log) == BASE_LORA_C_CHECKS[3:] and "STOP before lora_b: 16.89 h" in log
    assert "QUEUE STOPPED (deadline)" in log
    done, log, _ = baselines(tmp_path, 17.2, "l3")
    assert done.returncode == 0, log
    assert started(log) == ["lora_b", *BASE_LORA_B_CHECKS] and "MOVED" not in log
    assert "lora_b: training 16.29 h, 16.89 h with its checks" in log and log.rstrip().endswith("QUEUE DONE ok")


def test_baselines_retry_recovers_a_failed_run(tmp_path):
    done, log, steps = baselines(tmp_path, 1000, QUEUE_FAIL_ONCE="seqft_b")
    assert done.returncode == 0 and log.rstrip().endswith("QUEUE DONE ok"), log
    assert started(log).count("seqft_b") == 2 and "retry after: seqft_b" in log
    assert started(log).index("lora_sausage") < len(started(log)) - started(log)[::-1].index("seqft_b") - 1


def test_baselines_wrong_seed_namespace_fails_the_queue(tmp_path):
    done, log, _ = baselines(tmp_path, 1000, QUEUE_DRY_BAD_NAMESPACE="seqft_b")
    assert done.returncode == 1 and "pairing seqft_b FAILED" in log and "QUEUE DONE FAILED: pairing_seqft_b" in log
    assert "release_pair_seqft" in started(log)


def test_baselines_pass_registry_task_names(tmp_path):
    from flowcl.data.piper_tasks import get_task

    done, log, steps = baselines(tmp_path, 1000)
    assert done.returncode == 0, log
    for name in ("stats_fit", "stats_verify"):
        (tasks,) = re.findall(r"--tasks (.+?)(?: --out|$)", steps[name].splitlines()[0])
        assert tasks.split() == ["carrot_pot_trim2_ho10_336", "sausage_pan_lid_trim2_ho10_336"], name
    checks = (BASE_SEQ_A_CHECKS + BASE_SEQ_B_CHECKS[:-1] + BASE_LORA_C_CHECKS + BASE_LORA_B_CHECKS[:-1]
              + BASE_LORA_S_CHECKS + BASE_REPLAY_A_CHECKS + BASE_REPLAY_B_CHECKS[:-1])
    named = {s: re.search(r"--(?:eval-)?task (\S+)", steps[s]).group(1) for s in checks}
    for step, task in named.items():
        assert get_task(task).name == task, step
        assert task.startswith({"grape": "new_grape", "carrot": "carrot", "sausage": "sausage"}[step.rsplit("_", 1)[1]])


def test_baselines_in_a_window(tmp_path):
    ck = tmp_path / BASE_GRAPE_CK
    ck.parent.mkdir(parents=True)
    ck.write_bytes(b"grape-v1")
    done, text = dry(tmp_path, "queue_window.sh", ["--deadline", iso(1000), "--no-e3", "--piper-queue", "baselines"])
    assert done.returncode == 0, text
    assert started(text) == BASE_ORDER and "QUEUE DONE ok" in text and "WINDOW DONE piper=0 e3=-" in text


# ---- replay at 20 % on the same path (14 Dec 2026), and the stricter output checks -------------------------------------

def test_baselines_replay_is_admitted_only_with_both_halves_after_lora(tmp_path):
    # Tonight's case: everything but lora_b and replay is done. lora_b (16.89 h) is admitted first; replay_a only with
    # both halves and their checks; at the fixed dry clock the second admission sees the same deadline.
    need_a, _ = replay_need_h()
    baselines(tmp_path, 1000, "l1")
    for d in (BASE_LORA_B, BASE_REPLAY_A, BASE_REPLAY_B):
        shutil.rmtree(tmp_path / d)
    done, log, _ = baselines(tmp_path, float(need_a) + 0.2, "l2")
    assert started(log) == ["lora_b", *BASE_LORA_B_CHECKS] and f"STOP before replay_a: {need_a} h" in log
    assert "QUEUE STOPPED (deadline)" in log
    done, log, steps = baselines(tmp_path, float(need_a) + 0.3, "l3")
    assert done.returncode == 0, log
    assert started(log) == ["replay_a", *BASE_REPLAY_A_CHECKS, "replay_b", *BASE_REPLAY_B_CHECKS]
    assert "--method replay_p20 " in steps["replay_a"] and log.rstrip().endswith("QUEUE DONE ok")


def test_baselines_stale_replay_b_goes_with_a_redone_replay_a(tmp_path):
    baselines(tmp_path, 1000, "l1")
    (tmp_path / BASE_REPLAY_A / "train" / "stage1_record.json").unlink()
    done, log, _ = baselines(tmp_path, 1000, "l2")
    assert done.returncode == 0, log
    assert started(log) == ["replay_a", *BASE_REPLAY_A_CHECKS, "replay_b", *BASE_REPLAY_B_CHECKS]
    assert "stale (replay_a is trained again)" in log


def test_baselines_stage_two_from_another_parent_is_redone(tmp_path):
    baselines(tmp_path, 1000, "l1")
    conf = tmp_path / BASE_REPLAY_B / "config.yaml"
    conf.write_text(conf.read_text().replace(sha(b"dry-ckpt"), "another_parent"))
    done, log, steps = baselines(tmp_path, 1000, "l2")
    assert done.returncode == 0, log
    assert started(log) == ["replay_b", *BASE_REPLAY_B_CHECKS]
    assert f"MOVED invalid (see validate.log) {tmp_path / BASE_REPLAY_B}" in log
    assert f"--resume-run {tmp_path / BASE_REPLAY_A} --start-stage 2" in steps["replay_b"]


def test_baselines_stage_two_written_from_another_parent_fails_its_step(tmp_path):
    done, log, _ = baselines(tmp_path, 1000, QUEUE_DRY_BAD_PARENT="lora_b")
    assert done.returncode == 1 and "lora_b exited 0 but its output does not validate" in log
    assert not set(BASE_LORA_B_CHECKS) & set(started(log)) and "replay_a" in started(log)


def test_check_artifacts_needs_every_named_file_and_a_complete_replay_buffer(tmp_path):
    out = outputs_module()
    run = tmp_path / "run"
    (run / "method").mkdir(parents=True)
    for k in (0, 1):
        (run / "method" / f"replay_task{k}.pt").write_bytes(f"buffer {k}".encode())

    def extra(tasks=(0, 1), named=(0, 1), last="piper/carrot"):
        keys = {0: "piper/grape", 1: last}
        return {"method_registry_name": "replay",
                "method_artifacts": [{"path": f"method/replay_task{k}.pt", "sha256": sha(f"buffer {k}".encode())}
                                     for k in named],
                "method_state": {"buffer": {keys[k]: {"task_idx": k, "fingerprint": "f"} for k in tasks}}}

    assert out.check_artifacts(run, extra(), 1, "piper/carrot")[0] == out.VALID
    assert out.check_artifacts(run, extra(named=(0,)), 1, "piper/carrot")[0] == out.INVALID    # manifest incomplete
    assert out.check_artifacts(run, extra(tasks=(0,), named=(0,)), 1, "piper/carrot")[0] == out.INVALID
    assert out.check_artifacts(run, extra(), 1, "piper/sausage")[0] == out.INVALID             # not this stage's task
    (run / "method" / "replay_task1.pt").write_bytes(b"cut")
    assert out.check_artifacts(run, extra(), 1, "piper/carrot")[0] == out.INVALID              # corrupt
    (run / "method" / "replay_task1.pt").unlink()
    assert out.check_artifacts(run, extra(), 1, "piper/carrot")[0] == out.INVALID              # missing
    assert out.check_artifacts(run, {"method_registry_name": "seq_ft"}, 1, "piper/carrot")[0] == out.VALID


def test_ready_for_lora_alone_when_replay_was_refused(tmp_path, monkeypatch):
    out = outputs_module()
    real = out.check_run
    monkeypatch.setattr(out, "check_run", lambda *a, **k: real(*a, **{**k, "dry": True}))
    need_a, _ = replay_need_h()
    baselines(tmp_path, 1000, "l1")
    for d in (BASE_REPLAY_A, BASE_REPLAY_B):
        shutil.rmtree(tmp_path / d)
    done, log, _ = baselines(tmp_path, float(need_a) + 0.2, "res/piper_queue/baselines")
    assert "STOP before replay_a" in log and "QUEUE STOPPED (deadline)" in log
    window = tmp_path / "window.log"
    window.write_text("WINDOW DONE piper=0 e3=- gpu_idle=yes\n")
    lora = ["piper_grape_carrot__lora__seed0", "piper_grape_carrot_sausage__lora__seed0"]
    assert out.ready(window, tmp_path / "res", runs=lora) == []
    problems = out.ready(window, tmp_path / "res")
    assert any(p.startswith("queue: ") for p in problems) and any("replay_p20" in p for p in problems)
    assert out.ready(window, tmp_path / "res", runs=["piper_grape_carrot__replay_p20__seed0"]) != []
    assert out.ready(window, tmp_path / "res", runs=["nope"]) == ["unknown runs ['nope']"]
    window.write_text("WINDOW DONE piper=0 e3=- gpu_idle=no\n")
    assert out.ready(window, tmp_path / "res", runs=lora) != []


def test_grape_sausage_curriculum_is_the_forward_runs_grape_then_sausage():
    from flowcl.data.curriculum import load_curriculum

    fwd, gs = load_curriculum("piper_grape_carrot_sausage"), load_curriculum("piper_grape_sausage")
    assert [(s.task_key, s.n_demos, s.steps_factor) for s in gs.stages] == \
        [(s.task_key, s.n_demos, s.steps_factor) for s in (fwd.stages[0], fwd.stages[2])]


def test_queue_outputs_exit_codes(tmp_path):
    script = ROOT / "scripts/hw/piper_queue_outputs.py"
    run = tmp_path / "run"

    def status(*args):
        return subprocess.run([str(ROOT / ".venv/bin/python"), str(script), *args], capture_output=True).returncode

    args = ["run", "--dir", str(run), "--stage", "1", "--task", "piper/carrot_pot_trim2_ho10_336", "--steps", "36200"]
    assert status(*args, "--dry") == 11                                         # nothing there
    (run / "checkpoints").mkdir(parents=True)
    (run / "train").mkdir()
    (run / "checkpoints" / "stage1.pt").write_bytes(b"dry-ckpt")
    assert status(*args, "--dry") == 10                                         # no record
    record = run / "train" / "stage1_record.json"
    record.write_text(json.dumps({"stage": 1, "task_key": "piper/carrot_pot_trim2_ho10_336", "steps": 36200}))
    assert status(*args, "--dry") == 0
    record.write_text(json.dumps({"stage": 1, "task_key": "piper/carrot_pot_trim2_ho10_336", "steps": 300}))
    assert status(*args, "--dry") == 10                                         # another run's record
    record.write_text(json.dumps({"stage": 1, "task_key": "piper/carrot_pot_trim2_ho10_336", "steps": 36200}))
    (run / "checkpoints" / "stage1.pt").write_bytes(b"not a torch file")
    assert status(*args) == 10                                                  # real mode: does not load
    report = tmp_path / "r.json"
    assert status("report", str(report)) == 11
    report.write_text("{\"a\": ")
    assert status("report", str(report)) == 10
    report.write_text("{}")
    assert status("report", str(report)) == 10                                  # empty
    report.write_text("{\"a\": 1}")
    assert status("report", str(report)) == 0
    (run / "config.yaml").write_text("seed_namespace_run_id: piper_grape_carrot__seq_ft__seed0\n")
    assert status("namespace", "--dir", str(run), "--expect", "piper_grape_carrot__seq_ft__seed0") == 0
    assert status("namespace", "--dir", str(run), "--expect", "piper_grape_sausage__seq_ft__seed0") == 10
