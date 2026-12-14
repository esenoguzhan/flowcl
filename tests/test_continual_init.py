"""Stage 0 adopted from a trained single-task checkpoint (``run_continual(init_checkpoint=...)``):
the Piper grape -> carrot run of 30 Nov 2026 continues the F1 grape model under GPM.

On the LIBERO fixture: stage 0 is the checkpoint's weights bit for bit, GPM's memory is built on stage 0's
training demos with a nonzero rank in every layer, the probe has a reproducible step-0 baseline, every
mismatch is refused before a run directory exists, and resuming at stage 1 reproduces the uninterrupted run.
"""

from __future__ import annotations

import json

import pytest
import torch
from omegaconf import OmegaConf

from flowcl.analysis.subspace import load_bases
from flowcl.data.config import load_embodiment_spec
from flowcl.data.curriculum import load_curriculum
from flowcl.data.tasks import TaskRef
from flowcl.envs.libero_env import EvalConfig
from flowcl.train.continual import run_continual
from flowcl.train.pipeline import train_on_tasks
from flowcl.train.trainer import TrainConfig
from flowcl.utils.libero_paths import repo_root
from flowcl.utils.run import file_sha256
from test_continual import MILK, SAUCE, TINY_POLICY


def tiny_cfg():
    return TrainConfig(steps=2, batch_size=2, num_workers=0, device="cpu", log_every=0, warmup_steps=1)


def pair():
    return load_curriculum({"name": "test_init_pair", "tasks": [
        {"task_key": MILK, "n_demos": 1}, {"task_key": SAUCE, "n_demos": 1}]})


def single_task_checkpoint(root, dataset_dir, task_key=MILK, n_demos=1):
    """A gate0-style final.pt (pipeline.train_on_tasks, as scripts/gate0.py --no-eval writes it)."""
    trained = train_on_tasks([TaskRef.from_key(task_key)], load_embodiment_spec("libero_franka"), TINY_POLICY,
                             tiny_cfg(), run_id="single", seed=0, n_demos=n_demos, dataset_dir=dataset_dir,
                             results_root=root, pretrained=False)
    return trained.checkpoint


@pytest.fixture(scope="module")
def adopted(tmp_path_factory, dataset_dir):
    root = tmp_path_factory.mktemp("init")
    cfg = OmegaConf.load(repo_root() / "configs" / "analysis" / "subspace.yaml")
    cfg.min_samples_per_dim = 0.01
    cfg.num_workers = 0
    capture = root / "capture.yaml"
    OmegaConf.save(cfg, capture)
    kwargs = {"update_memory": True, "capture_config": str(capture), "log_interval": 1, "eps_later": 0.99}
    init = single_task_checkpoint(root / "single", dataset_dir)
    result = run_continual(pair(), method_name="gpm", method_kwargs=kwargs, spec=load_embodiment_spec("libero_franka"),
                           policy_config=TINY_POLICY, train_cfg=tiny_cfg(), eval_cfg=EvalConfig(n_episodes=1),
                           seed=0, dataset_dir=dataset_dir, results_root=root / "a", pretrained=False,
                           evaluate=False, probe_every=1, init_checkpoint=init)
    return {"root": root, "init": init, "run": root / "a" / result.run_id, "result": result, "kwargs": kwargs,
            "dataset_dir": dataset_dir}


def test_stage0_is_the_checkpoint_untrained_and_gpm_memory_is_built_on_its_demos(adopted):
    run, init = adopted["run"], adopted["init"]
    result = adopted["result"]
    assert result.run_id == "test_init_pair__gpm_projected_adam_e99__seed0"
    mine = torch.load(run / "checkpoints" / "stage0.pt", weights_only=False)
    theirs = torch.load(init, weights_only=False)
    assert mine["state_dict"].keys() == theirs["state_dict"].keys()
    assert all(torch.equal(mine["state_dict"][k], theirs["state_dict"][k]) for k in theirs["state_dict"])
    assert mine["stats"] == theirs["stats"] and mine["task_key"] == MILK and mine["stage"] == 0
    # the identity check ran without any identity flag, and is on disk
    assert result.identity_checks["0"]["passed"] and result.identity_checks["0"]["n_tensors"] > 0
    assert json.loads((run / "identity_stage0.json").read_text())["reference_sha256"] == file_sha256(init)
    record = json.loads((run / "train" / "stage0_record.json").read_text())
    assert record["steps"] == 0 and record["imported_from"] == str(init)
    assert record["init_checkpoint"]["sha256"] == file_sha256(init)
    assert mine["extra"]["init_checkpoint"]["sha256"] == file_sha256(init)
    # GPM's memory after stage 0: every layer, nonzero rank, from every training window of stage 0
    bases, meta = load_bases(run / "method" / "memory_task0.pt")
    assert bases and all(b.numerical_rank > 0 for b in bases.values())
    logs = json.loads((run / "method" / "gpm_logs_task0.json").read_text())
    assert logs["capture_windows"] == record["dataset_size"] == record["adoption"]["capture_windows"] > 0
    assert not logs["projected"]  # task 0 is never projected
    # provenance
    conf = OmegaConf.to_container(OmegaConf.load(run / "config.yaml"))
    assert conf["provenance"]["init_checkpoint"]["sha256"] == file_sha256(init)
    assert conf["method"]["eps_later"] == 0.99


def test_the_probe_baseline_reproduces_and_opens_stage_one(adopted):
    run = adopted["run"]
    record = json.loads((run / "train" / "stage0_record.json").read_text())
    first, second = record["adoption"]["probe_repeat"]
    assert first == second and set(first) == {MILK}
    probes = json.loads((run / "train" / "stage1_probes.json").read_text())
    assert probes["records"][0]["step"] == 0
    assert probes["records"][0]["losses"] == first       # unchanged weights before stage 1's first update
    assert [r["step"] for r in probes["records"]] == [0, 1, 2]


def test_stage_one_trains_under_the_memory(adopted):
    run = adopted["run"]
    stage1 = torch.load(run / "checkpoints" / "stage1.pt", weights_only=False)
    stage0 = torch.load(run / "checkpoints" / "stage0.pt", weights_only=False)
    assert stage1["task_key"] == SAUCE
    assert any(not torch.equal(stage0["state_dict"][k], v) for k, v in stage1["state_dict"].items())
    logs = json.loads((run / "method" / "gpm_logs_task1.json").read_text())
    assert logs["projected"]
    assert all(v["max_residual_over_bound"] <= 1.0 for v in logs["residuals"].values())


def test_resuming_the_adopted_run_at_stage_one_reproduces_it(adopted, tmp_path):
    from flowcl.experiments.resume_check import compare_resume

    result = run_continual(pair(), method_name="gpm", method_kwargs=adopted["kwargs"],
                           spec=load_embodiment_spec("libero_franka"), policy_config=TINY_POLICY,
                           train_cfg=tiny_cfg(), eval_cfg=EvalConfig(n_episodes=1), seed=0,
                           dataset_dir=adopted["dataset_dir"], results_root=tmp_path, pretrained=False,
                           evaluate=False, probe_every=1, resume_run=adopted["run"], start_stage=1)
    run = tmp_path / result.run_id
    mine = torch.load(run / "checkpoints" / "stage1.pt", weights_only=False)["state_dict"]
    theirs = torch.load(adopted["run"] / "checkpoints" / "stage1.pt", weights_only=False)["state_dict"]
    assert all(torch.equal(mine[k], theirs[k]) for k in theirs)
    report = compare_resume(adopted["run"], run, 1)
    assert report["checkpoint"]["n_different"] == 0
    assert report["method_artifacts"]["memory_task1.pt"]["differences"] == []
    restored = json.loads((run / "resume.json").read_text())["method_state"]
    assert restored["memory"] == "method/memory_task0.pt" and restored["tasks_in_memory"] == [0]


def run_kw(dataset_dir, root, init, **overrides):
    kw = dict(method_name="seq_ft", spec=load_embodiment_spec("libero_franka"), policy_config=TINY_POLICY,
              train_cfg=tiny_cfg(), eval_cfg=EvalConfig(n_episodes=1), seed=0, dataset_dir=dataset_dir,
              results_root=root, pretrained=False, evaluate=False, init_checkpoint=init)
    kw.update(overrides)
    return kw


def test_every_mismatch_is_refused_before_a_run_directory_exists(adopted, tmp_path):
    dd, init = adopted["dataset_dir"], adopted["init"]
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="task_key"):  # a checkpoint of another task
        run_continual(pair(), **run_kw(dd, out, single_task_checkpoint(tmp_path / "s", dd, task_key=SAUCE)))
    with pytest.raises(ValueError, match="stats"):     # same task, stats fitted on other demos
        run_continual(pair(), **run_kw(dd, out, single_task_checkpoint(tmp_path / "t", dd, n_demos=2)))
    with pytest.raises(ValueError, match="policy config"):
        run_continual(pair(), **run_kw(dd, out, init, policy_config={**TINY_POLICY, "n_context_tokens": 8}))
    for extra in ({"resume_run": adopted["run"], "start_stage": 1}, {"evaluate": True},
                  {"t1_reference_run": adopted["run"]}):
        with pytest.raises(ValueError, match="init_checkpoint"):
            run_continual(pair(), **run_kw(dd, out, init, **extra))
    single = load_curriculum({"name": "test_init_one", "tasks": [{"task_key": MILK, "n_demos": 1}]})
    with pytest.raises(ValueError, match="at least one stage"):
        run_continual(single, **run_kw(dd, out, init))
    assert not out.exists() or not any(out.iterdir())


def test_cli_requires_no_eval_and_no_t1_check_with_an_init_checkpoint():
    import subprocess
    import sys

    cmd = [sys.executable, str(repo_root() / "scripts" / "run_continual.py"), "--curriculum", "seq_hetero",
           "--init-stage0-checkpoint", "x.pt", "--no-eval"]
    out = subprocess.run(cmd, capture_output=True, text=True)
    assert out.returncode == 2 and "--no-t1-check" in out.stderr


# ---- 8 Dec 2026: the reverse pot_stove run's shape (scripts/queue_piper_potstove.sh) --------------------------------
# Stage 0 adopted, a 2 x steps stage right after it, then two recoveries: a run that died in stage 2 resumed from its
# stage1.pt, and that resumed run, dying in stage 3, resumed from its stage2.pt. Every stage checkpoint must stay
# reachable through the resume chain (scripts/hw/piper_stage_checkpoint.py), stage 0's adopted checkpoint must still be
# readable two links back, and the twice-resumed result must be the uninterrupted run's.

BBQ = "libero_object/pick_up_the_bbq_sauce_and_place_it_in_the_basket"
KETCHUP = "libero_object/pick_up_the_ketchup_and_place_it_in_the_basket"


def four():
    return load_curriculum({"name": "test_init_four", "tasks": [
        {"task_key": MILK, "n_demos": 1}, {"task_key": SAUCE, "n_demos": 1, "steps_factor": 2},
        {"task_key": BBQ, "n_demos": 1}, {"task_key": KETCHUP, "n_demos": 1}]})


def died_in_stage(run, k):
    """Remove what stages >= k wrote, as if the run had died during stage k."""
    import re

    for path in sorted(run.rglob("*"), reverse=True):
        m = re.search(r"(?:stage|task)(\d+)", path.name)
        if path.is_file() and (path.name == "result.json" or (m and int(m.group(1)) >= k)):
            path.unlink()


def stage_helper(*args) -> str:
    import subprocess
    import sys

    out = subprocess.run([sys.executable, str(repo_root() / "scripts/hw/piper_stage_checkpoint.py"), *map(str, args)],
                         capture_output=True, text=True, check=True)
    return out.stdout.strip()


def test_adopted_stage0_a_double_stage_and_two_recoveries(tmp_path, dataset_dir):
    import shutil

    cfg = OmegaConf.load(repo_root() / "configs" / "analysis" / "subspace.yaml")
    cfg.min_samples_per_dim = 0.01
    cfg.num_workers = 0
    capture = tmp_path / "capture.yaml"
    OmegaConf.save(cfg, capture)
    common = dict(method_name="gpm", method_kwargs={"update_memory": True, "capture_config": str(capture),
                                                    "log_interval": 1, "eps_later": 0.999},
                  spec=load_embodiment_spec("libero_franka"), policy_config=TINY_POLICY, train_cfg=tiny_cfg(),
                  eval_cfg=EvalConfig(n_episodes=1), seed=0, dataset_dir=dataset_dir, pretrained=False,
                  evaluate=False, probe_every=1)
    init = single_task_checkpoint(tmp_path / "single", dataset_dir)
    full = tmp_path / "full" / run_continual(four(), results_root=tmp_path / "full", init_checkpoint=init,
                                             **common).run_id
    steps = [json.loads((full / "train" / f"stage{k}_record.json").read_text())["steps"] for k in (1, 2, 3)]
    assert steps == [4, 2, 2]                                   # stage 1 trains 2 x the recipe's 2 steps

    a = tmp_path / "interrupted" / "a"                          # died in stage 2
    shutil.copytree(full, a)
    died_in_stage(a, 2)
    first = tmp_path / "r1" / run_continual(four(), results_root=tmp_path / "r1", resume_run=a, start_stage=2,
                                            **common).run_id
    b = tmp_path / "interrupted" / "b"                          # the resumed run died in stage 3
    shutil.move(first, b)
    died_in_stage(b, 3)
    c = tmp_path / "r2" / run_continual(four(), results_root=tmp_path / "r2", resume_run=b, start_stage=3,
                                        **common).run_id

    assert not (c / "checkpoints" / "stage1.pt").exists()      # a resume does not copy earlier checkpoints
    owners = {0: a, 1: a, 2: b, 3: c}
    for k, owner in owners.items():
        assert stage_helper("path", c, k) == str(owner / "checkpoints" / f"stage{k}.pt")
    assert stage_helper("available", c, 4).splitlines() == [f"{k} {owners[k]}" for k in (3, 2, 1, 0)]
    assert stage_helper("init-sha", c) == file_sha256(init)    # stage 0's record, two links back
    mine = torch.load(c / "checkpoints" / "stage3.pt", weights_only=False)["state_dict"]
    theirs = torch.load(full / "checkpoints" / "stage3.pt", weights_only=False)["state_dict"]
    assert all(torch.equal(mine[k], theirs[k]) for k in theirs)


def test_replay_adopts_stage_zero_buffers_its_demos_and_resumes(tmp_path, dataset_dir):
    """Replay on an adopted stage 0 (the Piper replay_p20 run's path, 14 Dec 2026): stage 0's hooks buffer the adopted
    task's demos and write the artifact, stage 1 names both buffers (as piper_queue_outputs.py requires), and a resume
    at stage 1 restores the buffer and reproduces stage 1 bitwise."""
    import importlib.util

    spec_ = importlib.util.spec_from_file_location("outputs", repo_root() / "scripts/hw/piper_queue_outputs.py")
    outputs = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(outputs)
    init = single_task_checkpoint(tmp_path / "single", dataset_dir)
    kw = run_kw(dataset_dir, tmp_path / "a", init, method_name="replay", method_kwargs={"buffer_fraction": 1.0},
                probe_every=1)
    result = run_continual(pair(), **kw)
    run = tmp_path / "a" / result.run_id
    assert result.run_id.split("__")[1] == "replay_p100"
    assert json.loads((run / "identity_stage0.json").read_text())["passed"]
    assert (run / "method" / "replay_task0.pt").is_file()
    stage1 = torch.load(run / "checkpoints" / "stage1.pt", weights_only=False)
    extra = stage1["extra"]
    assert {k: v["task_idx"] for k, v in extra["method_state"]["buffer"].items()} == {MILK: 0, SAUCE: 1}
    assert outputs.check_artifacts(run, extra, 1, SAUCE)[0] == outputs.VALID
    assert outputs.check_artifacts(run, extra, 1, MILK)[0] == outputs.INVALID      # the last buffer is not the task's
    resumed = run_continual(pair(), **{**kw, "init_checkpoint": None, "results_root": tmp_path / "b",
                                       "resume_run": run, "start_stage": 1})
    mine = torch.load(tmp_path / "b" / resumed.run_id / "checkpoints" / "stage1.pt", weights_only=False)["state_dict"]
    assert all(torch.equal(mine[k], v) for k, v in stage1["state_dict"].items())
