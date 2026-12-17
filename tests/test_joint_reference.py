"""The joint multi-task reference (flowcl/experiments/references.py), as E3 runs it (17 Dec 2026): one policy on the
union of the curriculum's tasks, rollouts in the sequential runs' seed namespace, never over an existing run."""

from __future__ import annotations

import json

import pytest
import torch
from omegaconf import OmegaConf

import flowcl.experiments.references as references
from flowcl.data.config import load_embodiment_spec
from flowcl.data.curriculum import load_curriculum
from flowcl.envs.libero_env import EvalConfig
from flowcl.train.trainer import TrainConfig
from test_continual import MILK, SAUCE, TINY_POLICY, fake_evaluation

NAMESPACE = "seq_hetero__seq_ft__seed0"


def joint(root, dataset_dir, **kwargs):
    pair = load_curriculum({"name": "test_joint", "tasks": [{"task_key": MILK, "n_demos": 1},
                                                            {"task_key": SAUCE, "n_demos": 1}]})
    cfg = TrainConfig(steps=4, batch_size=2, num_workers=0, device="cpu", log_every=0, warmup_steps=1)
    return references.run_joint_reference(pair, load_embodiment_spec("libero_franka"), TINY_POLICY, cfg,
                                          EvalConfig(n_episodes=1), seed=0, dataset_dir=dataset_dir, results_root=root,
                                          pretrained=False, **kwargs)


@pytest.fixture
def namespaces(monkeypatch):
    seen, fake = [], fake_evaluation([])

    def spy(policy, refs, spec, stats, run_id, *args, **kwargs):
        seen.append((run_id, [r.task_key for r in refs]))
        return fake(policy, refs, spec, stats, run_id, *args, **kwargs)

    monkeypatch.setattr(references, "evaluate_tasks", spy)
    return seen


def test_joint_trains_on_the_union_and_pairs_its_rollouts(tmp_path, dataset_dir, namespaces):
    report = joint(tmp_path, dataset_dir, eval_namespace=NAMESPACE)
    run = tmp_path / "joint__test_joint__seed0"
    assert namespaces == [(NAMESPACE, [MILK, SAUCE])]
    saved = json.loads((run / "eval.json").read_text())
    assert saved["run_id"] == saved["seed_namespace_run_id"] == NAMESPACE and saved["method_run_id"] == run.name
    assert set(report.estimates) == {MILK, SAUCE} and (run / "reference.json").is_file()
    conf = OmegaConf.to_container(OmegaConf.load(run / "config.yaml"))
    assert conf["tasks"] == [MILK, SAUCE] and conf["eval_namespace"] == NAMESPACE
    assert conf["role"] == "joint_multitask_reference" and conf["train"]["steps"] == 4


def test_joint_training_does_not_depend_on_the_namespace_and_never_overwrites(tmp_path, dataset_dir, namespaces):
    joint(tmp_path / "a", dataset_dir, eval_namespace=NAMESPACE)
    joint(tmp_path / "b", dataset_dir)
    a, b = (torch.load(tmp_path / k / "joint__test_joint__seed0" / "checkpoints" / "final.pt", weights_only=False)
            ["state_dict"] for k in "ab")
    assert all(torch.equal(a[k], b[k]) for k in a) and namespaces[1][0] == "joint__test_joint__seed0"
    with pytest.raises(FileExistsError):
        joint(tmp_path / "a", dataset_dir)


def test_joint_refuses_a_dirty_tree_before_creating_anything(tmp_path, dataset_dir, monkeypatch):
    monkeypatch.setattr(references, "git_sha", lambda: "abc-dirty")
    with pytest.raises(RuntimeError, match="dirty"):
        joint(tmp_path, dataset_dir, require_clean_tree=True)
    assert not list(tmp_path.iterdir())
