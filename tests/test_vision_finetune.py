"""Opening the last DINOv2 blocks to training (a single-task Piper test of 27 Nov 2026): off by default and
unchanged then; when on, exactly the chosen blocks train, at their own learning rate, and checkpoints carry them."""

from __future__ import annotations

import pytest
import torch

from flowcl.data.stats import compute_stats
from flowcl.train.checkpoint import load_checkpoint, save_checkpoint
from flowcl.train.trainer import TrainConfig, build_optimizer, build_scheduler, train_one_task
from test_low_update import KEYS, TINY_POLICY, episodes, spec, tiny_policy  # noqa: F401


def backbone_trainable(policy) -> set[str]:
    return {n for n, p in policy.vision_encoder.backbone.named_parameters() if p.requires_grad}


def test_zero_blocks_changes_nothing(spec):
    policy = tiny_policy(spec)
    before = policy.parameter_report()
    assert policy.vision_encoder.set_trainable_blocks(0) == []
    assert not backbone_trainable(policy) and policy.vision_encoder.trainable_blocks == 0
    assert policy.parameter_report() == before
    assert len(build_optimizer(policy, TrainConfig()).param_groups) == 2


def test_four_blocks_open_exactly_the_last_four_and_the_final_norm(spec):
    policy = tiny_policy(spec)
    n_layers = len(policy.vision_encoder.backbone.encoder.layer)
    frozen_before = policy.frozen_parameter_count()
    names = policy.vision_encoder.set_trainable_blocks(4)
    opened = {n.split(".")[2] for n in names if n.startswith("encoder.layer.")}
    assert opened == {str(i) for i in range(n_layers - 4, n_layers)}
    assert {n for n in names if not n.startswith("encoder.layer.")} == {"layernorm.weight", "layernorm.bias"}
    assert backbone_trainable(policy) == set(names)
    n_opened = sum(p.numel() for n, p in policy.vision_encoder.backbone.named_parameters() if n in names)
    assert policy.frozen_parameter_count() == frozen_before - n_opened
    with pytest.raises(ValueError, match="k must be in"):
        tiny_policy(spec).vision_encoder.set_trainable_blocks(n_layers + 1)


def test_the_opened_blocks_get_their_own_learning_rate_and_follow_the_schedule(spec):
    policy = tiny_policy(spec)
    policy.vision_encoder.set_trainable_blocks(2)
    cfg = TrainConfig(lr=1e-4, vision_trainable_blocks=2, vision_lr_scale=0.1, warmup_steps=10, steps=100)
    opt = build_optimizer(policy, cfg)
    assert [g["lr"] for g in opt.param_groups] == pytest.approx([1e-4, 1e-4, 1e-5, 1e-5])
    vision = {id(p) for n, p in policy.named_parameters() if n.startswith("vision_encoder.backbone.") and p.requires_grad}
    assert {id(p) for g in opt.param_groups[2:] for p in g["params"]} == vision
    assert not vision & {id(p) for g in opt.param_groups[:2] for p in g["params"]}
    sched = build_scheduler(opt, cfg)
    for _ in range(5):
        opt.step()
        sched.step()
    lrs = [g["lr"] for g in opt.param_groups]
    assert lrs[2] == pytest.approx(lrs[0] * 0.1) and 0 < lrs[0] < 1e-4


def test_gradients_reach_the_opened_blocks_only(spec):
    policy = tiny_policy(spec)
    policy.vision_encoder.set_trainable_blocks(2)
    enc = policy.vision_encoder
    images = torch.randn(2, 3, *spec.observation.image_size)
    enc(images).pow(2).mean().backward()
    layers = enc.backbone.encoder.layer
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in layers[-1].parameters())
    assert all(p.grad is None for p in layers[0].parameters())
    with torch.no_grad():
        assert not enc(images).requires_grad


def test_train_one_task_refuses_a_config_that_does_not_match_the_encoder(spec):
    from flowcl.data.dataset import ChunkedActionDataset

    policy = tiny_policy(spec)
    eps = episodes(spec, KEYS[0])
    stats = compute_stats(eps, embodiment=spec.name, task_id=KEYS[0])
    dataset = ChunkedActionDataset(eps, spec, stats)
    with pytest.raises(ValueError, match="vision_trainable_blocks"):
        train_one_task(policy, dataset, TrainConfig(steps=1, batch_size=2, device="cpu", vision_trainable_blocks=2))


def test_a_checkpoint_carries_the_fine_tuned_backbone(spec, tmp_path):
    policy = tiny_policy(spec)
    policy.vision_encoder.set_trainable_blocks(1)
    with torch.no_grad():
        policy.vision_encoder.backbone.encoder.layer[-1].mlp.fc1.weight.add_(0.5)
    stats = compute_stats(episodes(spec, KEYS[0]), embodiment=spec.name, task_id=KEYS[0])
    path = save_checkpoint(tmp_path / "c.pt", policy, TINY_POLICY, spec, stats, run_id="r")
    loaded = load_checkpoint(path).policy
    a = policy.vision_encoder.backbone.encoder.layer[-1].mlp.fc1.weight
    b = loaded.vision_encoder.backbone.encoder.layer[-1].mlp.fc1.weight
    assert torch.equal(a.detach(), b.detach())
