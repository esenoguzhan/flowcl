"""Single-task training loop — one curriculum stage.

The continual runner (:mod:`flowcl.train.continual`) calls this once per stage rather
than reimplementing optimisation, so the §6 method hooks are threaded through here:

* ``build_batch`` — replay mixes in exemplars
* ``modify_loss`` — EWC, ConSFT
* ``modify_gradients`` — GPM, SGP, §7.5's s-binned method

Hook call order is fixed and identical for every method, including the no-op
``seq_ft``. That is deliberate: a difference between two methods' results must be
attributable to their mechanism and not to a different code path through the trainer.
"""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable

import torch
from torch.utils.data import DataLoader

from flowcl.data.augment import augment_images
from flowcl.data.dataset import ChunkedActionDataset, collate_chunks
from flowcl.models.losses import masked_mse
from flowcl.models.policy import FlowPolicy
from flowcl.utils.gpu_memory import PeakWindow
from flowcl.utils.seeding import derive_seed


@dataclass
class TrainConfig:
    """Optimisation settings for one task stage."""

    steps: int = 2000
    batch_size: int = 32
    lr: float = 1e-4
    weight_decay: float = 1e-4
    grad_clip: float | None = 1.0
    warmup_steps: int = 100
    log_every: int = 50
    num_workers: int = 0
    device: str = "cuda"
    # Gradient accumulation; §7.5 uses this to absorb the 4x backward cost.
    accumulation_steps: int = 1
    amp: bool = False
    # After the linear warmup: "cosine" decays to 0 over the remaining steps (the recipe of
    # every registered run); "constant" holds the peak learning rate (optimizer study).
    schedule: str = "cosine"
    # "adamw" (every registered run) or "sgd": vanilla SGD, no momentum and no weight decay
    # (the SGP update-rule coupling test). Clipping is still ``grad_clip``'s to set.
    optimizer: str = "adamw"
    # Train only the first ``stop_after`` steps of the ``steps``-step schedule (a pilot is
    # then the exact prefix of the full run). ``None`` trains all ``steps``.
    stop_after: int | None = None
    # Image augmentation (flowcl.data.augment): random shifts of up to ``augment_shift_px``
    # pixels, colour jitter of strength ``augment_color`` and daylight relighting of strength
    # ``augment_daylight``. 0 = off, the setting of every registered LIBERO run. Its draws
    # come from a generator of its own.
    augment_shift_px: int = 0
    augment_color: float = 0.0
    augment_daylight: float = 0.0
    # Shadows (flowcl.data.augment.shadow), after daylight: each image is shaded with probability
    # ``augment_shadow``; on the front camera a share ``augment_shadow_map_share`` of those gets a
    # real ratio map from the bank ``augment_shadow_maps`` (an .npz from
    # scripts/hw/piper_shadow_maps.py), the rest a synthetic pattern. ``augment_shadow_cameras``:
    # "all" or comma-separated camera names. 0 / None / 0 / "all" = off, every run before 24 Nov.
    augment_shadow: float = 0.0
    augment_shadow_maps: str | None = None
    augment_shadow_map_share: float = 0.0
    augment_shadow_cameras: str = "all"
    # Write ``checkpoints/step_{N}.pt`` every ``checkpoint_every`` steps besides final.pt
    # (honoured by flowcl.train.pipeline.train_on_tasks). 0 = off.
    checkpoint_every: int = 0
    # The last ``vision_trainable_blocks`` blocks of a DINOv2 backbone (and its final LayerNorm) train at
    # ``lr * vision_lr_scale`` (FrozenVisionEncoder.set_trainable_blocks, applied by train_on_tasks right
    # after the policy is built). A single-task Piper test of 27 Nov 2026; 0 = the frozen encoder of §0,
    # every other run.
    vision_trainable_blocks: int = 0
    vision_lr_scale: float = 0.1


@dataclass
class TrainLog:
    """What one stage produced, for the run registry and the §8.2 systems table."""

    # Per optimiser step, averaged over microbatches (status.md §5 item 1):
    #   losses       the optimised loss, after ``method.modify_loss`` (EWC's penalty, ConSFT's weights);
    #   batch_losses the policy's own loss on the whole batch (replay: current and buffer samples);
    #   task_losses  the policy's loss on the samples of this stage's own tasks only (replay's
    #                new-task curve), from the same outputs, in fp32; None if no such sample.
    losses: list[float] = field(default_factory=list)
    batch_losses: list[float] = field(default_factory=list)
    task_losses: list[float | None] = field(default_factory=list)
    steps: int = 0
    wall_clock_s: float = 0.0
    # Counted right after ``on_task_start`` (where a method freezes parameters or attaches
    # adapters), so a stage reports what it actually trained.
    trainable_params: int | None = None
    # The stage's effective TrainConfig (after any per-stage learning rate).
    config: dict | None = None
    # Peak GPU memory over the training window, from before ``on_task_start`` to after
    # ``on_task_end`` (flowcl.utils.gpu_memory; None without CUDA).
    peak_gpu_allocated_bytes: int | None = None
    peak_gpu_reserved_bytes: int | None = None

    @property
    def final_loss(self) -> float:
        if not self.losses:
            raise ValueError("TrainLog has no recorded losses")
        return self.losses[-1]

    def mean_last(self, n: int = 50) -> float:
        if not self.losses:
            raise ValueError("TrainLog has no recorded losses")
        tail = self.losses[-n:]
        return sum(tail) / len(tail)


def stage_task_loss(outputs: dict, batch: dict, stage_tasks: set[str]) -> float | None:
    """The flow loss of the batch's samples that belong to this stage's tasks, in fp32.

    Recomputed from the forward pass's detached ``velocity`` and ``target_velocity`` under the
    batch's ``action_mask`` (the same masked MSE as the training loss), so no extra forward pass.
    ``stage_tasks`` empty means every sample counts. None if the outputs lack the fields or no
    sample belongs to the stage.
    """
    velocity, target = outputs.get("velocity"), outputs.get("target_velocity")
    ids = batch.get("task_id")
    if velocity is None or target is None or ids is None:
        return None
    keep = [i for i, t in enumerate(ids) if not stage_tasks or t in stage_tasks]
    if not keep:
        return None
    with torch.no_grad():
        idx = torch.as_tensor(keep, device=velocity.device)
        mask = batch["action_mask"].to(velocity.device).float()[idx]
        return float(masked_mse(velocity.detach().float()[idx], target.detach().float()[idx], mask))


def _cycle(loader: Iterable):
    """Infinite iterator over a DataLoader, so training is step- not epoch-bounded."""
    while True:
        for batch in loader:
            yield batch


def build_dataloader(
    dataset: ChunkedActionDataset,
    batch_size: int,
    num_workers: int = 0,
    shuffle: bool = True,
    generator: torch.Generator | None = None,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_chunks,
        drop_last=False,
        generator=generator,
        persistent_workers=num_workers > 0,
    )


def build_optimizer(
    policy: FlowPolicy, cfg: TrainConfig
) -> torch.optim.Optimizer:
    """AdamW over trainable parameters, with no weight decay on 1-D parameters.

    Decaying LayerNorm gains, biases and positional embeddings is a well-known way to
    quietly hurt a transformer, so they go in a separate group.

    ``cfg.optimizer == "sgd"`` is vanilla SGD (``ΔW = −lr·G``): no momentum and no weight
    decay, so a nonzero ``weight_decay`` is refused rather than silently dropped.
    """
    if cfg.optimizer == "sgd":
        if cfg.weight_decay != 0:
            raise ValueError(
                f"optimizer 'sgd' is vanilla SGD: weight_decay must be 0, got {cfg.weight_decay}"
            )
        params = [p for _, p in policy.named_parameters() if p.requires_grad]
        return torch.optim.SGD(params, lr=cfg.lr, momentum=0.0, weight_decay=0.0)
    if cfg.optimizer != "adamw":
        raise ValueError(f"unknown optimizer {cfg.optimizer!r}")
    decay, no_decay, vision_decay, vision_no_decay = [], [], [], []
    for name, param in policy.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("vision_encoder.backbone."):  # only when blocks were opened to training
            (vision_no_decay if param.ndim <= 1 else vision_decay).append(param)
        else:
            (no_decay if param.ndim <= 1 else decay).append(param)

    groups = [
        {"params": decay, "weight_decay": cfg.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    if vision_decay or vision_no_decay:
        vision_lr = cfg.lr * cfg.vision_lr_scale
        groups += [
            {"params": vision_decay, "weight_decay": cfg.weight_decay, "lr": vision_lr},
            {"params": vision_no_decay, "weight_decay": 0.0, "lr": vision_lr},
        ]
    return torch.optim.AdamW(groups, lr=cfg.lr)


def schedule_factor(cfg: TrainConfig, step: int) -> float:
    """The multiplier of ``cfg.lr`` at optimiser step ``step`` (0-based)."""
    import math

    if cfg.warmup_steps > 0 and step < cfg.warmup_steps:
        return (step + 1) / cfg.warmup_steps
    if cfg.steps <= cfg.warmup_steps or cfg.schedule == "constant":
        return 1.0
    progress = (step - cfg.warmup_steps) / (cfg.steps - cfg.warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def build_scheduler(
    optimizer: torch.optim.Optimizer, cfg: TrainConfig
) -> torch.optim.lr_scheduler.LRScheduler:
    """Linear warmup, then cosine decay (``schedule="cosine"``) or the peak held constant."""
    if cfg.schedule not in ("cosine", "constant"):
        raise ValueError(f"unknown learning-rate schedule {cfg.schedule!r}")
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: schedule_factor(cfg, step))


def augment_generator(
    cfg: TrainConfig, generator: torch.Generator | None, device: torch.device
) -> torch.Generator | None:
    """The augmentation's own RNG, or None when the config asks for no augmentation.

    Seeded from the run generator's seed without drawing from it, so batch order, flow
    times and noise are exactly those of the same run without augmentation.
    """
    if (cfg.augment_shift_px < 0 or not 0.0 <= cfg.augment_color < 1.0
            or not 0.0 <= cfg.augment_daylight < 1.0):
        raise ValueError(
            f"augment_shift_px must be >= 0 and augment_color, augment_daylight in [0, 1); got "
            f"{cfg.augment_shift_px}, {cfg.augment_color}, {cfg.augment_daylight}"
        )
    if not 0.0 <= cfg.augment_shadow <= 1.0 or not 0.0 <= cfg.augment_shadow_map_share <= 1.0:
        raise ValueError(f"augment_shadow and augment_shadow_map_share must lie in [0, 1]; got "
                         f"{cfg.augment_shadow}, {cfg.augment_shadow_map_share}")
    if cfg.augment_shadow_map_share and not cfg.augment_shadow_maps:
        raise ValueError("augment_shadow_map_share needs augment_shadow_maps")
    if not (cfg.augment_shift_px or cfg.augment_color or cfg.augment_daylight or cfg.augment_shadow):
        return None
    base = generator.initial_seed() if generator is not None else 0
    return torch.Generator(device=device).manual_seed(derive_seed(str(base), "augment", 0))


def load_shadow_bank(path: str | None, device: torch.device) -> torch.Tensor | None:
    """A ratio-map bank ``(N, H, W, 3)`` (scripts/hw/piper_shadow_maps.py) on ``device``, or None."""
    if not path:
        return None
    import numpy as np

    with np.load(path) as bank:
        maps = bank["maps"]
    if maps.ndim != 4 or maps.shape[-1] != 3 or not np.isfinite(maps).all() or (maps <= 0).any():
        raise ValueError(f"{path}: expected positive finite maps (N, H, W, 3), got {maps.shape}")
    return torch.as_tensor(maps, dtype=torch.float16, device=device)


def move_batch(batch: dict, device: torch.device) -> dict:
    """Move tensors to ``device``, leaving the string fields alone."""
    out = dict(batch)
    out["images"] = {k: v.to(device, non_blocking=True) for k, v in batch["images"].items()}
    for key in ("state", "actions", "action_mask"):
        out[key] = batch[key].to(device, non_blocking=True)
    return out


def train_one_task(
    policy: FlowPolicy,
    dataset: ChunkedActionDataset,
    cfg: TrainConfig,
    method=None,
    task_idx: int = 0,
    generator: torch.Generator | None = None,
    on_step: Callable[[int, dict], None] | None = None,
    context=None,
) -> TrainLog:
    """Train ``policy`` on one task's ``dataset`` for ``cfg.steps`` optimiser steps (only the
    first ``cfg.stop_after`` of them, if set).

    Args:
        policy: The policy to train, already on the target device.
        dataset: Chunked dataset for this stage.
        cfg: Optimisation settings.
        method: A :class:`~flowcl.methods.base.ContinualMethod`. Defaults to a no-op
            ``seq_ft``, so the hook sequence is identical whether or not a method was
            passed.
        task_idx: Curriculum stage index, forwarded to the §6 hooks.
        generator: RNG for ``s`` and ``A_0``, so a stage is reproducible.
        on_step: Callback invoked as ``on_step(step, outputs)`` after each optimiser
            step. Used by the §7.1 analysis hooks to capture activations at an interval.
        context: :class:`~flowcl.methods.base.TaskContext` for the lifecycle hooks,
            built by the continual runner. Other callers get a minimal one with no seed
            namespace; a method that needs one raises.

    Returns:
        A :class:`TrainLog`.
    """
    from flowcl.methods.base import TaskContext
    from flowcl.methods.seq_ft import SeqFT

    vision = getattr(policy, "vision_encoder", None)
    opened = getattr(vision, "trainable_blocks", 0)
    if opened != cfg.vision_trainable_blocks:
        raise ValueError(
            f"cfg.vision_trainable_blocks is {cfg.vision_trainable_blocks} but the policy's vision encoder has "
            f"{opened} blocks open: call policy.vision_encoder.set_trainable_blocks before training "
            "(train_on_tasks does)"
        )

    if method is None:
        method = SeqFT()
    n_steps = cfg.steps if cfg.stop_after is None else int(cfg.stop_after)
    if not 1 <= n_steps <= cfg.steps:
        raise ValueError(f"stop_after must lie in [1, steps={cfg.steps}], got {cfg.stop_after}")

    device = torch.device(cfg.device)
    policy.to(device)
    policy.train()

    if context is None:
        task_ids = getattr(dataset, "task_ids", ())
        context = TaskContext(
            task_key=task_ids[0] if len(task_ids) == 1 else None,
            dataset=dataset,
            device=str(device),
            batch_size=int(cfg.batch_size),
        )

    # The training window opens before on_task_start, so a method's setup (GPM's capture,
    # projected LoRA's design) counts; a reset inside it is folded in (flowcl.utils.gpu_memory).
    peak_window = PeakWindow(device).start()
    stage_tasks = set(getattr(dataset, "task_ids", ()) or ())

    # Before the optimiser is built: a method may freeze parameters here (GPM's §7.4
    # allowlist), and a frozen parameter must never enter AdamW.
    method.on_task_start(policy, task_idx, context=context)
    trainable_params = sum(p.numel() for p in policy.parameters() if p.requires_grad)

    optimizer = build_optimizer(policy, cfg)
    scheduler = build_scheduler(optimizer, cfg)

    loader = build_dataloader(
        dataset,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        generator=generator,
    )
    batches = _cycle(loader)

    scaler = torch.amp.GradScaler(device.type, enabled=cfg.amp and device.type == "cuda")
    log = TrainLog(trainable_params=trainable_params, config=dataclasses.asdict(cfg))
    augment = augment_generator(cfg, generator, device)
    shadow_bank = load_shadow_bank(cfg.augment_shadow_maps, device) if augment is not None else None
    shadow_cameras = (None if cfg.augment_shadow_cameras == "all"
                      else tuple(c.strip() for c in cfg.augment_shadow_cameras.split(",") if c.strip()))
    started = time.perf_counter()

    for step in range(n_steps):
        optimizer.zero_grad(set_to_none=True)
        accumulated = 0.0
        batch_accumulated = 0.0
        task_accumulated, task_micro = 0.0, 0

        for micro in range(cfg.accumulation_steps):
            # §6: a method may own batch construction (replay mixing). Returning None
            # means "use the runner's dataloader", which is what every other method
            # does.
            batch = method.build_batch(dataset, task_idx)
            if batch is None:
                batch = next(batches)
            batch = move_batch(batch, device)
            if augment is not None:
                batch["images"] = augment_images(
                    batch["images"], cfg.augment_shift_px, cfg.augment_color, augment,
                    daylight_strength=cfg.augment_daylight, shadow_p=cfg.augment_shadow,
                    shadow_maps=shadow_bank, shadow_map_share=cfg.augment_shadow_map_share,
                    shadow_cameras=shadow_cameras,
                )

            with torch.autocast(
                device_type=device.type, enabled=cfg.amp and device.type == "cuda"
            ):
                outputs = policy(batch, generator=generator)
                loss = method.modify_loss(
                    outputs["loss"], batch, policy, outputs=outputs
                )
                # Scale so that accumulation is equivalent to one larger mean-reduced
                # batch, not to a sum over microbatches.
                loss = loss / cfg.accumulation_steps

            scaler.scale(loss).backward()
            accumulated += float(loss.detach()) * cfg.accumulation_steps
            batch_accumulated += float(outputs["loss"].detach())
            task_value = stage_task_loss(outputs, batch, stage_tasks)
            if task_value is not None:
                task_accumulated += task_value
                task_micro += 1

        # §7.3: gradient surgery happens after backward() and before step(), on
        # unscaled gradients — projecting AMP-scaled gradients would work by luck
        # (projection is linear) but clipping afterwards would not.
        scaler.unscale_(optimizer)
        method.modify_gradients(
            policy,
            {
                "step": step,
                "task_idx": task_idx,
                "s": outputs["s"].detach(),
                "batch": batch,
            },
        )

        if cfg.grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(
                [p for p in policy.parameters() if p.requires_grad], cfg.grad_clip
            )

        scaler.step(optimizer)
        scaler.update()
        # Documented §6 addition 3: the realised update is final only here, after Adam's
        # per-coordinate scaling and weight decay. A skipped AMP step leaves weights as
        # they were, so the method sees a zero update.
        method.after_step(policy, {"step": step, "task_idx": task_idx})
        scheduler.step()

        mean_loss = accumulated / cfg.accumulation_steps
        log.losses.append(mean_loss)
        log.batch_losses.append(batch_accumulated / cfg.accumulation_steps)
        log.task_losses.append(task_accumulated / task_micro if task_micro else None)
        log.steps = step + 1

        if on_step is not None:
            on_step(step, outputs)
        if cfg.log_every and (step % cfg.log_every == 0 or step == n_steps - 1):
            print(
                f"[flowcl] step {step + 1}/{cfg.steps} loss {mean_loss:.6f} "
                f"lr {scheduler.get_last_lr()[0]:.2e}",
                flush=True,
            )

    method.on_task_end(policy, task_idx, context=context)
    log.wall_clock_s = time.perf_counter() - started
    log.peak_gpu_allocated_bytes, log.peak_gpu_reserved_bytes = peak_window.stop()
    return log
