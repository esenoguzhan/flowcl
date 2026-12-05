"""Gradient Projection Memory with AdamW-safe update projection (§6 item 5, §7.2-§7.4).

Source: Saha, Garg & Roy, "Gradient Projection Memory for Continual Learning", ICLR 2021
(arXiv:2103.09762). For a fully connected layer the new task's gradient is projected onto
the orthogonal complement of the stored input basis (their Eq. 6)::

    ∇W L ← ∇W L − (∇W L) M M^T

and after each task the memory ``M`` is extended with the task's significant input
directions that it does not already contain (their Eq. 8-9,
:func:`flowcl.analysis.subspace.extend_basis`).

**Deviation, and the reported name.** The paper trains with plain SGD, where projecting
the gradient *is* projecting the update. This codebase trains with AdamW (the Gate 1
recipe). Adam's per-coordinate scaling does not preserve subspaces and AdamW's decoupled
weight decay shrinks weights in every direction, so a projected gradient does not give an
orthogonal *applied* update (Gate 3 §6.2; measured at 7-19% of the step's norm in the
pilot). This method therefore projects twice:

1. ``modify_gradients`` — ``G ← G P`` with ``P = I − M M^T``, so Adam's moments only see the
   free-subspace gradient;
2. ``after_step`` — the realised displacement ``ΔW = W − W_ref`` is replaced by ``ΔW P``, so
   the weights never move in protected directions whatever Adam or weight decay did.

Because that is stricter than canonical GPM, the method reports itself as
``gpm_projected_adam`` (``projection: gradient_and_update``), never as plain "GPM". A
gradient-only ablation would be ``gpm_grad_only``; it is not implemented yet.

Details inferred rather than taken from the paper (§11):

* the memory is built from §7.1/§7.2 Gram captures (primary, gradient-reachable view) at
  one fixed ``eps`` for every layer and every task (the paper tunes and anneals ``eps``);
  ``eps_later`` (the ``..._e99`` control) uses a second, fixed value from Task 2 on;
* Task 1 trains unconstrained with every parameter trainable (paper Alg. 1); from Task 2
  on, projection acts on :meth:`~flowcl.models.policy.FlowPolicy.projectable_parameters`
  only and *every* other parameter is frozen (:func:`freeze_to_allowlist`): §7.4's list
  plus the encoder projections, context queries and positional embedding §7.4 does not
  name;
* the memory is updated after *every* task, including the last, so capacity is reported
  at the end of the sequence.
"""

from __future__ import annotations

import json
import math
import statistics
import time
from pathlib import Path

import torch

from flowcl.analysis.subspace import (
    SubspaceBasis,
    extend_basis,
    load_bases,
    save_bases,
)
from flowcl.methods.base import BaseMethod, register_method
from flowcl.utils.run import atomic_write_text, file_sha256

PROJECTION_NAMES = {"gradient_and_update": "gpm_projected_adam"}
MEMORY_KIND = "accumulated_memory"
# rebuild_last_memory's reference check: the release check's rebuild criterion (rebuild_problem).
REBUILD_PROJECTOR_TOL = 1e-3


def eps_tag(eps: float) -> str:
    """The display tag of a threshold: ``99`` for 0.99 (a whole percent, as every existing run
    id has it); three digits for any other (``995`` for 0.995, ``999`` for 0.999), which
    rounding to a percent would both have named ``100``."""
    pct = 100 * float(eps)
    if abs(pct - round(pct)) < 1e-9:
        return str(round(pct))
    return str(round(1000 * float(eps)))


# ---- §7.4 allowlist -----------------------------------------------------------


def allowlist(policy) -> tuple[str, ...]:
    """Parameters allowed to train in projection experiments: registry weights only."""
    return tuple(policy.projectable_parameters())


def freeze_to_allowlist(policy) -> dict:
    """Freeze every parameter outside :func:`allowlist`; return what was done.

    Must run before the optimiser is built, so frozen tensors never enter AdamW (and so
    never receive weight decay).
    """
    allowed = set(allowlist(policy))
    params = dict(policy.named_parameters())
    missing = sorted(allowed - set(params))
    if missing:
        raise RuntimeError(f"allowlisted parameters do not exist: {missing}")
    newly_frozen = []
    for name, param in params.items():
        if name in allowed:
            param.requires_grad_(True)
        elif param.requires_grad:
            param.requires_grad_(False)
            newly_frozen.append(name)
    assert_allowlist(policy)
    return {
        "trainable_tensors": len(allowed),
        "trainable_params": sum(params[n].numel() for n in allowed),
        "newly_frozen": newly_frozen,
        "newly_frozen_params": sum(params[n].numel() for n in newly_frozen),
    }


def assert_allowlist(policy) -> None:
    """Raise unless the trainable set is exactly :func:`allowlist` (§7.4)."""
    allowed = set(allowlist(policy))
    trainable = {n for n, p in policy.named_parameters() if p.requires_grad}
    extra, absent = sorted(trainable - allowed), sorted(allowed - trainable)
    if extra or absent:
        raise RuntimeError(
            "§7.4 projection protocol violated.\n"
            f"  trainable but not allowlisted (forgetting would leak through these): {extra}\n"
            f"  allowlisted but frozen: {absent}"
        )


# ---- runtime projection state -------------------------------------------------


class _ProjectedLayer:
    """Per-layer runtime state: projectors, basis, reference weights, tolerances.

    ``lam = None`` (GPM): one projector ``P = I − M Mᵀ`` for the gradient and the update.
    ``lam`` given (SGP, :mod:`flowcl.methods.sgp`): the gradient projector removes only the
    hard bases (``λ == 1``), the update projector is ``P_Λ = I − M diag(λ) Mᵀ``, and
    ``keep = 1 − λ`` is the factor each basis component of the update must retain.
    """

    def __init__(
        self,
        name: str,
        weight: torch.nn.Parameter,
        M: torch.Tensor,
        weight_atol: float,
        lam: torch.Tensor | None = None,
    ):
        d_in = weight.shape[1]
        if M.shape[0] != d_in:
            raise ValueError(f"{name}: memory d_in {M.shape[0]} != weight d_in {d_in}")
        k = M.shape[1]
        device = weight.device
        self.name = name
        self.weight = weight
        self.k = k
        self.full_rank = k == d_in
        self.keep: torch.Tensor | None = None
        self._P_grad: torch.Tensor | None = None
        if lam is None:
            if self.full_rank:
                # Exactly zero, not a numerically built near-zero matrix: nothing may move.
                self.P = torch.zeros(d_in, d_in, dtype=torch.float32, device=device)
            else:
                M64 = M.to(torch.float64)
                eye = torch.eye(d_in, dtype=torch.float64)
                self.P = (eye - M64 @ M64.T).to(device=device, dtype=torch.float32)
        else:
            self._build_scaled(M, lam, device)
        self.M = M.to(device=device, dtype=torch.float32)
        self.W_ref = weight.detach().clone()
        self.atol = weight_atol * float(self.W_ref.norm())
        self.max_residual = 0.0
        self.max_residual_ratio = 0.0  # ||D M|| / (atol + rtol ||D||); must stay <= 1
        self.displacement = torch.zeros_like(self.W_ref)  # cumulative, for reporting

    @property
    def P_update(self) -> torch.Tensor:
        """Applied to the realised step: ``P`` (``I − M Mᵀ``, or ``I − M Λ Mᵀ`` if scaled)."""
        return self.P

    @property
    def P_grad(self) -> torch.Tensor | None:
        """Applied to the gradient: ``P`` for GPM; the hard bases only if scaled (``None``:
        no hard basis, the gradient passes unchanged)."""
        return self.P if self.keep is None else self._P_grad

    def _build_scaled(self, M: torch.Tensor, lam: torch.Tensor, device) -> None:
        d_in, k = M.shape
        lam64 = lam.to(torch.float64).cpu()
        if lam64.shape != (k,):
            raise ValueError(f"{self.name}: {lam64.numel()} importances for {k} basis vectors")
        if not bool(((lam64 > 0.0) & (lam64 <= 1.0)).all()):
            raise ValueError(f"{self.name}: importances must lie in (0, 1]")
        hard = lam64 == 1.0
        n_hard = int(hard.sum())
        M64 = M.to(torch.float64)
        eye = torch.eye(d_in, dtype=torch.float64)
        if n_hard == d_in:
            self._P_grad = torch.zeros(d_in, d_in, dtype=torch.float32, device=device)
        elif n_hard == 0:
            self._P_grad = None  # nothing is fully protected: the gradient passes unchanged
        else:
            M_h = M64 if n_hard == k else M64[:, hard]
            self._P_grad = (eye - M_h @ M_h.T).to(device=device, dtype=torch.float32)
        if n_hard == k:
            # Λ = I: exactly GPM's projector, so the update projector is the same tensor.
            self.P = self._P_grad
        else:
            self.P = (eye - (M64 * lam64) @ M64.T).to(device=device, dtype=torch.float32)
        self.n_hard = n_hard
        self.keep = (1.0 - lam64).to(device=device, dtype=torch.float32)


@register_method
class GPM(BaseMethod):
    """Hard projection against an accumulated input-subspace memory; see the module docstring."""

    name = "gpm"
    projection_names = PROJECTION_NAMES

    def __init__(
        self,
        eps: float = 0.95,
        projection: str = "gradient_and_update",
        residual_rtol: float = 1e-3,
        residual_weight_atol: float = 1e-6,
        log_interval: int = 100,
        update_memory: bool = False,
        capture_config: str = "subspace",
        new_energy_fraction: float | None = None,
        eps_later: float | None = None,
        allocation_rule: str | None = None,
        capacity_schedule: dict | None = None,
    ) -> None:
        """``capture_config``: a ``configs/analysis/<name>.yaml`` name, or a YAML path.

        ``new_energy_fraction = f`` selects the adaptive memory target
        ``max(eps, p + f (1 - p))`` (:func:`flowcl.analysis.subspace.adaptive_target`), and
        a distinct display name (``..._ne90`` for ``f = 0.9``). ``None`` is plain eps.

        ``eps_later`` replaces ``eps`` for every memory extension after Task 1 (task index
        >= 1), with a distinct display name (``..._e99`` for 0.99). Task 1's memory, and so
        stages 0-1, are those of plain eps. ``None`` is one eps for every task.

        ``allocation_rule`` (a :data:`flowcl.analysis.allocation.RULES` name) with
        ``capacity_schedule`` (``{seed namespace: [C_1, C_2, ...]}``, integer protected counts
        ``Σ d_out k``) matches capacity instead of a threshold: the extension after task ``t >= 1``
        reaches ``C_t`` of the run's namespace with the rule's allocation
        (:func:`flowcl.analysis.allocation.match_capacity`); Task 1 keeps ``eps``. Display name
        ``..._alloc_<rule>``. Exclusive with ``new_energy_fraction`` and ``eps_later``.
        """
        super().__init__()
        if projection not in self.projection_names:
            raise ValueError(
                f"projection {projection!r} not implemented; available "
                f"{sorted(self.projection_names)}"
            )
        if not 0.0 < eps <= 1.0:
            raise ValueError(f"eps must lie in (0, 1], got {eps}")
        if log_interval < 1:
            raise ValueError(f"log_interval must be >= 1, got {log_interval}")
        if new_energy_fraction is not None and not 0.0 < new_energy_fraction < 1.0:
            raise ValueError(
                f"new_energy_fraction must lie in (0, 1), got {new_energy_fraction}"
            )
        if eps_later is not None and not 0.0 < eps_later <= 1.0:
            raise ValueError(f"eps_later must lie in (0, 1], got {eps_later}")
        self.allocation_rule, self.capacity_schedule = _validate_allocation(
            allocation_rule, capacity_schedule, new_energy_fraction, eps_later)
        self.allocation_history: dict[int, dict] = {}
        self.eps_later = None if eps_later is None else float(eps_later)
        self.new_energy_fraction = (
            None if new_energy_fraction is None else float(new_energy_fraction)
        )
        self.eps = float(eps)
        self.projection = projection
        self.residual_rtol = float(residual_rtol)
        self.residual_weight_atol = float(residual_weight_atol)
        self.log_interval = int(log_interval)
        self.update_memory = bool(update_memory)
        self.capture_config = capture_config

        # Memory: layer -> (d_in, k) float64 on CPU, registry order.
        self._memory: dict[str, torch.Tensor] = {}
        self._memory_samples: dict[str, int] = {}
        self._memory_spectra: dict[str, torch.Tensor] = {}
        self.memory_history: dict[int, dict[str, dict]] = {}
        self.memory_extended: dict[int, bool] = {}
        # Per task: dataset windows the memory capture visited (TaskCapture.n_windows).
        self.capture_windows: dict[int, int | None] = {}

        self._layers: list[_ProjectedLayer] = []
        self._active = False
        self._task: int | None = None
        # Per task: gradient_c / update_c (step -> layer -> c), residuals, displacement.
        self.task_logs: dict[int, dict] = {}

    # ---- identity and config ---------------------------------------------------

    @property
    def display_name(self) -> str:
        name = self.projection_names[self.projection]
        if self.new_energy_fraction is not None:
            name += f"_ne{round(100 * self.new_energy_fraction)}"
        if self.eps_later is not None:
            name += f"_e{eps_tag(self.eps_later)}"
        if self.allocation_rule is not None:
            name += f"_alloc_{self.allocation_rule}"
        return name

    def config(self) -> dict:
        config = {
            "eps": self.eps,
            "projection": self.projection,
            "residual_rtol": self.residual_rtol,
            "residual_weight_atol": self.residual_weight_atol,
            "log_interval": self.log_interval,
            "update_memory": self.update_memory,
            "capture_config": self.capture_config,
            "new_energy_fraction": self.new_energy_fraction,
        }
        # Only when set: configurations without it keep the memory metadata they had before.
        if self.eps_later is not None:
            config["eps_later"] = self.eps_later
        if self.allocation_rule is not None:
            config["allocation_rule"] = self.allocation_rule
            config["capacity_schedule"] = {ns: list(c) for ns, c in self.capacity_schedule.items()}
        return config

    def capacity_target(self, namespace: str | None, task_idx: int) -> int:
        """``C_t``: the protected count the extension after task ``task_idx >= 1`` must reach."""
        if self.capacity_schedule is None:
            raise RuntimeError(f"{self.display_name} has no capacity schedule")
        if namespace not in self.capacity_schedule:
            raise KeyError(f"seed namespace {namespace!r} has no capacity schedule (known: "
                           f"{sorted(self.capacity_schedule)})")
        targets = self.capacity_schedule[namespace]
        if not 1 <= task_idx <= len(targets):
            raise KeyError(f"the schedule of {namespace!r} covers the extensions after tasks 1..{len(targets)} "
                           f"(0-based), not {task_idx}")
        return targets[task_idx - 1]

    def eps_for(self, task_idx: int) -> float:
        """The energy threshold of the memory extension after task ``task_idx``."""
        if task_idx == 0 or self.eps_later is None:
            return self.eps
        return self.eps_later

    # ---- memory ----------------------------------------------------------------

    def set_memory(self, bases: dict[str, SubspaceBasis]) -> None:
        """Install a fixed memory (e.g. the Task-1 bases Gate 2 persisted; the pilot)."""
        lacking = sorted(n for n, b in bases.items() if self.eps not in b.ranks)
        if lacking:
            raise ValueError(f"bases lack eps={self.eps} for {lacking}")
        self._memory = {n: b.basis(self.eps).to(torch.float64).cpu() for n, b in bases.items()}
        self._memory_samples = {n: b.n_samples for n, b in bases.items()}

    def memory_rho(self) -> dict[str, float]:
        """Capacity occupancy ``rho_l = k_l / d_l`` of the current memory."""
        return {n: M.shape[1] / M.shape[0] for n, M in self._memory.items()}

    def _update_memory(self, policy, task_idx: int, context) -> None:
        from flowcl.experiments.gate2 import capture_task_grams, load_subspace_config
        from flowcl.utils.libero_paths import repo_root
        from flowcl.utils.seeding import derive_seed

        ns = context.seed_namespace_run_id
        if ns is None:
            raise RuntimeError(
                "GPM memory update needs context.seed_namespace_run_id to seed the capture; "
                "run through run_continual, or set update_memory=false"
            )
        if context.dataset is None or context.task_key is None:
            raise RuntimeError("GPM memory update needs a single-task dataset and task key")
        config_path = Path(self.capture_config)
        if config_path.suffix != ".yaml":
            config_path = repo_root() / "configs" / "analysis" / f"{self.capture_config}.yaml"
        cfg = load_subspace_config(config_path)
        capture = capture_task_grams(
            policy,
            context.dataset,
            cfg,
            context.device,
            probe_seed=derive_seed(ns, f"gpm_memory_probe::{context.task_key}", task_idx),
            capture_seed=derive_seed(ns, f"gpm_memory::{context.task_key}", task_idx),
        )
        self.capture_windows[task_idx] = getattr(capture, "n_windows", None)
        if self.allocation_rule is not None and task_idx >= 1:
            self._extend_allocated(policy, task_idx, capture, cfg, ns)
            return
        history = {}
        for entry in policy.projectable_layers():
            name = entry.name
            acc = capture.accumulators[name]
            view = capture.primary_view(name)
            M_old = self._memory.get(name)
            M_new, info = extend_basis(
                M_old,
                acc.gram[view],
                self.eps_for(task_idx),
                name,
                neg_tol=cfg.neg_tol,
                rank_tol=cfg.rank_tol,
                new_energy_fraction=self.new_energy_fraction,
            )
            spectrum = info.pop("residual_spectrum")
            self._after_extend(name, M_old, acc.gram[view], M_new, info, spectrum)
            self._memory[name] = M_new
            self._memory_samples[name] = self._memory_samples.get(name, 0) + acc.n[view]
            self._memory_spectra[name] = spectrum
            history[name] = {**info, "n_samples": acc.n[view], "view": view}
            acc.gram.clear()
        self.memory_history[task_idx] = history
        self.memory_extended[task_idx] = True

    def _extend_allocated(self, policy, task_idx: int, capture, cfg, ns: str) -> None:
        """The extension after task ``task_idx >= 1`` at the scheduled capacity (``allocation_rule``).

        Every layer's residual statistics come first (the Grams are all captured), then
        :func:`~flowcl.analysis.allocation.match_capacity` picks the allocation, then each layer is
        extended by exactly its ``k`` through :func:`extend_basis` (``k_added``).
        """
        from flowcl.analysis.allocation import LayerStats, match_capacity
        from flowcl.analysis.subspace import residual_stats

        target = self.capacity_target(ns, task_idx)
        registry = policy.projectable_layers()
        stats = []
        for entry in registry:
            acc = capture.accumulators[entry.name]
            view = capture.primary_view(entry.name)
            raw = residual_stats(self._memory.get(entry.name), acc.gram[view], entry.name,
                                 neg_tol=cfg.neg_tol, rank_tol=cfg.rank_tol)
            stats.append(LayerStats.from_residual(entry.name, entry.module.weight.shape[0], raw))
        match = match_capacity(self.allocation_rule, stats, target, eps=self.eps)
        history = {}
        for entry, s in zip(registry, stats):
            name = entry.name
            acc = capture.accumulators[name]
            view = capture.primary_view(name)
            M_old = self._memory.get(name)
            M_new, info = extend_basis(M_old, acc.gram[view], self.eps, name, neg_tol=cfg.neg_tol,
                                       rank_tol=cfg.rank_tol, k_added=match["k_added"][name])
            spectrum = info.pop("residual_spectrum")
            self._after_extend(name, M_old, acc.gram[view], M_new, info, spectrum)
            self._memory[name] = M_new
            self._memory_samples[name] = self._memory_samples.get(name, 0) + acc.n[view]
            self._memory_spectra[name] = spectrum
            history[name] = {**info, "n_samples": acc.n[view], "view": view, "d_out": s.d_out,
                             "allocation_rule": self.allocation_rule}
            acc.gram.clear()
        realised = sum(h["d_out"] * h["k_after"] for h in history.values())
        if realised != match["count"]:
            raise RuntimeError(f"realised protected count {realised} != the matched {match['count']}")
        self.allocation_history[task_idx] = {k: v for k, v in match.items() if k != "k_added"}
        self.memory_history[task_idx] = history
        self.memory_extended[task_idx] = True

    # ---- subclass hooks (no-ops for GPM; SGP adds basis importance) ---------------

    def _after_extend(self, name, M_old, gram, M_new, info: dict, spectrum) -> None:
        """Called once per layer after each memory extension; may add JSON scalars to ``info``."""

    def _layer_scales(self, name: str) -> torch.Tensor | None:
        """Per-basis importance for the projector; ``None`` is GPM's hard projection."""
        return None

    def _basis_meta(self, name: str) -> dict:
        """Extra per-layer entries for the memory artifact."""
        return {}

    def restore_memory(
        self,
        path: str | Path,
        sha256: str,
        *,
        method_run_id: str | None = None,
        task_idx: int | None = None,
        eps_later_unused: bool = False,
    ) -> dict:
        """Reload a memory artifact after verifying its SHA-256 and identity.

        What a resumed run would call with the ``method_artifacts`` entry of the stage
        checkpoint it resumes from. Raises on any mismatch rather than projecting against
        a memory that is not the one the checkpoint was trained with.

        ``eps_later_unused``: skip the ``eps_later`` comparison, allowed only for a memory of
        Task 1 alone (``tasks_in_memory == [0]``), which every ``eps_later`` builds at ``eps``
        (:meth:`eps_for`); used by :meth:`rebuild_last_memory`'s resume.
        """
        path = Path(path)
        actual = file_sha256(path)
        if actual != sha256:
            raise ValueError(f"{path}: SHA-256 {actual} does not match the checkpoint's {sha256}")
        bases, meta = load_bases(path)
        problems = []
        if meta.get("kind") != MEMORY_KIND:
            problems.append(f"kind {meta.get('kind')!r}")
        if meta.get("eps") != self.eps:
            problems.append(f"eps {meta.get('eps')} != {self.eps}")
        stored_f = meta.get("config", {}).get("new_energy_fraction")
        if stored_f != self.new_energy_fraction:
            problems.append(f"new_energy_fraction {stored_f} != {self.new_energy_fraction}")
        stored_later = meta.get("config", {}).get("eps_later")
        if eps_later_unused:
            held = sorted(int(t) for t in meta.get("tasks_in_memory") or [])
            if held != [0]:
                problems.append(f"eps_later_unused needs a memory of task 0 alone, this one holds {held}")
        elif stored_later != self.eps_later:
            problems.append(f"eps_later {stored_later} != {self.eps_later}")
        stored_rule = meta.get("config", {}).get("allocation_rule")
        if stored_rule != self.allocation_rule:
            problems.append(f"allocation_rule {stored_rule} != {self.allocation_rule}")
        stored_schedule = meta.get("config", {}).get("capacity_schedule")
        mine = self.config().get("capacity_schedule")
        if stored_schedule != mine:
            problems.append(f"capacity_schedule {stored_schedule} != {mine}")
        if method_run_id is not None and meta.get("method_run_id") != method_run_id:
            problems.append(f"method_run_id {meta.get('method_run_id')!r} != {method_run_id!r}")
        if task_idx is not None and meta.get("task_idx") != task_idx:
            problems.append(f"task_idx {meta.get('task_idx')} != {task_idx}")
        if problems:
            raise ValueError(f"{path}: memory does not match: {problems}")
        self._memory = {n: b.vectors.to(torch.float64).cpu() for n, b in bases.items()}
        self._memory_samples = {n: b.n_samples for n, b in bases.items()}
        self.memory_history = {int(k): v for k, v in meta["memory_history"].items()}
        self.allocation_history = {int(k): v for k, v in (meta.get("allocation_history") or {}).items()}
        return meta

    def restore_state(self, checkpoint_extra: dict, source_run: Path, task_idx: int) -> dict:
        """Resume after ``task_idx``: the memory artifact the stage checkpoint names (verified
        by :meth:`restore_memory` against its recorded SHA-256 and identity) and the
        per-task ``memory_extended`` flags. The per-task logs belong to the source run."""
        artifacts = {a["path"]: a["sha256"] for a in checkpoint_extra.get("method_artifacts") or []}
        key = f"method/memory_task{task_idx}.pt"
        if key not in artifacts:
            raise ValueError(f"the stage-{task_idx} checkpoint names no {key}; cannot restore "
                             f"{self.display_name}'s memory (artifacts: {sorted(artifacts)})")
        meta = self.restore_memory(Path(source_run) / key, artifacts[key],
                                   method_run_id=checkpoint_extra.get("method_run_id"),
                                   task_idx=task_idx)
        state = checkpoint_extra.get("method_state") or {}
        self.memory_extended = {int(k): bool(v) for k, v in (state.get("memory_extended") or {}).items()}
        return {"memory": key, "sha256": artifacts[key], "tasks_in_memory": meta.get("tasks_in_memory"),
                "memory_extended": {str(k): v for k, v in self.memory_extended.items()}}

    def rebuild_last_memory(
        self,
        policy,
        task_idx: int,
        context,
        *,
        source_memory: str | Path,
        source_sha256: str,
        source_eps_later: float | None,
        source_method_run_id: str | None = None,
        projector_tol: float = REBUILD_PROJECTOR_TOL,
        install: bool = True,
    ) -> dict:
        """Rebuild the memory extension after task ``task_idx`` at this method's threshold.

        For a run resumed at stage ``task_idx + 1`` from a source whose only difference is
        ``eps_later``: the memory of the tasks before ``task_idx`` must already be restored
        (:meth:`restore_memory`), and ``policy`` must hold the source's end-of-``task_idx``
        weights. Task ``task_idx``'s Grams are captured once, with :meth:`_update_memory`'s
        capture call and seeds. Per layer the restored memory is first extended at the
        **source's** threshold and compared with the source's stored memory (SHA-256 checked):
        equal rank, equal sample count and a relative projector difference
        ``||P_re - P_src||_F / ||P_src||_F <= projector_tol``, with the bitwise-equal layers
        counted. Only if every layer passes (and ``install``) is the extension at this method's
        own threshold (:meth:`eps_for`) installed, with :meth:`_update_memory`'s bookkeeping.
        Returns the report; never installs anything when the check fails.

        :meth:`_update_memory` itself is unchanged, so no existing path computes differently.
        """
        if type(self) is not GPM or self.allocation_rule is not None or self.new_energy_fraction is not None:
            raise ValueError("rebuild_last_memory supports plain GPM (eps/eps_later) only")
        if task_idx < 1:
            raise ValueError(f"rebuild_last_memory needs task_idx >= 1, got {task_idx}")
        if sorted(self.memory_history) != list(range(task_idx)):
            raise ValueError(f"restore the memory of tasks 0..{task_idx - 1} first "
                             f"(memory holds {sorted(self.memory_history)})")
        source_memory = Path(source_memory)
        actual = file_sha256(source_memory)
        if actual != source_sha256:
            raise ValueError(f"{source_memory}: SHA-256 {actual} does not match {source_sha256}")
        src_bases, src_meta = load_bases(source_memory)
        src_config = src_meta.get("config", {})
        problems = []
        if src_meta.get("kind") != MEMORY_KIND:
            problems.append(f"kind {src_meta.get('kind')!r}")
        if src_meta.get("eps") != self.eps:
            problems.append(f"eps {src_meta.get('eps')} != {self.eps}")
        if src_meta.get("task_idx") != task_idx:
            problems.append(f"task_idx {src_meta.get('task_idx')} != {task_idx}")
        if sorted(int(t) for t in src_meta.get("tasks_in_memory") or []) != list(range(task_idx + 1)):
            problems.append(f"tasks_in_memory {src_meta.get('tasks_in_memory')}")
        if src_config.get("eps_later") != source_eps_later:
            problems.append(f"source eps_later {src_config.get('eps_later')} != {source_eps_later}")
        for key in ("new_energy_fraction", "allocation_rule"):
            if src_config.get(key) is not None:
                problems.append(f"source {key} {src_config.get(key)}")
        if source_method_run_id is not None and src_meta.get("method_run_id") != source_method_run_id:
            problems.append(f"method_run_id {src_meta.get('method_run_id')!r} != {source_method_run_id!r}")
        if problems:
            raise ValueError(f"{source_memory}: not the source memory to rebuild: {problems}")
        src_history = (src_meta.get("memory_history") or {}).get(str(task_idx), {})
        src_eps = self.eps if source_eps_later is None else float(source_eps_later)
        own_eps = self.eps_for(task_idx)

        started = time.perf_counter()
        capture, cfg = self._capture_task(policy, task_idx, context)
        capture_s = time.perf_counter() - started
        layers, staged, failures = {}, {}, []
        for entry in policy.projectable_layers():
            name = entry.name
            acc = capture.accumulators[name]
            view = capture.primary_view(name)
            gram = acc.gram[view]
            M_old = self._memory.get(name)
            M_ref, _ = extend_basis(M_old, gram, src_eps, name, neg_tol=cfg.neg_tol, rank_tol=cfg.rank_tol)
            if name not in src_bases:
                failures.append(f"{name}: not in the source memory")
                continue
            M_src = src_bases[name].vectors.to(torch.float64).cpu()
            n_src = (src_history.get(name) or {}).get("n_samples")
            row = {
                "d_in": int(gram.shape[0]),
                "view": view,
                "rank_old": 0 if M_old is None else int(M_old.shape[1]),
                "rank_source": int(M_src.shape[1]),
                "rank_rebuilt": int(M_ref.shape[1]),
                "n_samples": int(acc.n[view]),
                "n_samples_source": n_src,
                "bitwise": bool(M_ref.shape == M_src.shape and torch.equal(M_ref, M_src)),
                "projector_rel_diff": None,
            }
            if M_ref.shape == M_src.shape:
                P_ref, P_src = M_ref @ M_ref.T, M_src @ M_src.T
                row["projector_rel_diff"] = float(torch.linalg.norm(P_ref - P_src)
                                                  / max(float(torch.linalg.norm(P_src)), 1e-300))
            ok = (row["rank_rebuilt"] == row["rank_source"] and n_src == row["n_samples"]
                  and row["projector_rel_diff"] is not None and row["projector_rel_diff"] <= projector_tol)
            if not ok:
                failures.append(f"{name}: rank {row['rank_rebuilt']} vs {row['rank_source']}, samples "
                                f"{row['n_samples']} vs {n_src}, projector {row['projector_rel_diff']}")
            M_new, info = extend_basis(M_old, gram, own_eps, name, neg_tol=cfg.neg_tol, rank_tol=cfg.rank_tol,
                                       new_energy_fraction=self.new_energy_fraction)
            row["rank_new"] = int(M_new.shape[1])
            layers[name] = row
            staged[name] = (M_old, M_new, info, acc.n[view], view)  # plain GPM: _after_extend needs no Gram
            acc.gram.clear()
        if sorted(src_bases) != sorted(layers) and not failures:
            failures.append(f"layers differ from the source memory: {sorted(set(src_bases) ^ set(layers))}")
        d_in = sum(r["d_in"] for r in layers.values()) or 1
        report = {
            "task_idx": task_idx,
            "task_key": context.task_key,
            "source_memory": str(source_memory),
            "source_memory_sha256": source_sha256,
            "source_eps": src_eps,
            "eps": own_eps,
            "projector_tol": projector_tol,
            "passed": not failures,
            "failures": failures,
            "n_layers": len(layers),
            "n_bitwise": sum(1 for r in layers.values() if r["bitwise"]),
            "max_projector_rel_diff": max((r["projector_rel_diff"] for r in layers.values()
                                           if r["projector_rel_diff"] is not None), default=None),
            "fill_source": sum(r["rank_source"] for r in layers.values()) / d_in,
            "fill_rebuilt": sum(r["rank_rebuilt"] for r in layers.values()) / d_in,
            "fill_new": sum(r["rank_new"] for r in layers.values()) / d_in,
            "rank_new_below_source": sorted(n for n, r in layers.items() if r["rank_new"] < r["rank_source"]),
            "capture_windows": getattr(capture, "n_windows", None),
            "capture_s": capture_s,
            "layers": layers,
        }
        if failures or not install:
            return report
        history = {}
        for name, (M_old, M_new, info, n, view) in staged.items():
            spectrum = info.pop("residual_spectrum")
            self._after_extend(name, M_old, None, M_new, info, spectrum)
            self._memory[name] = M_new
            self._memory_samples[name] = self._memory_samples.get(name, 0) + n
            self._memory_spectra[name] = spectrum
            history[name] = {**info, "n_samples": n, "view": view}
        self.capture_windows[task_idx] = getattr(capture, "n_windows", None)
        self.memory_history[task_idx] = history
        self.memory_extended[task_idx] = True
        return report

    def _capture_task(self, policy, task_idx: int, context):
        """:meth:`_update_memory`'s capture, exactly (same config, call and seeds); for
        :meth:`rebuild_last_memory`. Returns ``(capture, cfg)``."""
        from flowcl.experiments.gate2 import capture_task_grams, load_subspace_config
        from flowcl.utils.libero_paths import repo_root
        from flowcl.utils.seeding import derive_seed

        ns = context.seed_namespace_run_id
        if ns is None:
            raise RuntimeError("the memory rebuild needs context.seed_namespace_run_id to seed the capture")
        if context.dataset is None or context.task_key is None:
            raise RuntimeError("the memory rebuild needs a single-task dataset and task key")
        config_path = Path(self.capture_config)
        if config_path.suffix != ".yaml":
            config_path = repo_root() / "configs" / "analysis" / f"{self.capture_config}.yaml"
        cfg = load_subspace_config(config_path)
        capture = capture_task_grams(
            policy,
            context.dataset,
            cfg,
            context.device,
            probe_seed=derive_seed(ns, f"gpm_memory_probe::{context.task_key}", task_idx),
            capture_seed=derive_seed(ns, f"gpm_memory::{context.task_key}", task_idx),
        )
        return capture, cfg

    # ---- §6 hooks --------------------------------------------------------------

    def on_task_start(self, policy, task_idx, *, context) -> None:
        self._task = task_idx
        self.task_logs[task_idx] = {"gradient_c": {}, "update_c": {}}
        if not self._memory:
            if task_idx == 0:
                self._active = False  # Task 1 trains unconstrained (paper Alg. 1)
                return
            raise RuntimeError(
                f"GPM at task {task_idx} has no memory; call set_memory() or train task 0 first"
            )
        freeze_to_allowlist(policy)
        registry = policy.projectable_layers()
        names = [e.name for e in registry]
        if sorted(self._memory) != sorted(names):
            raise ValueError(
                "memory layers do not match the registry: missing "
                f"{sorted(set(names) - set(self._memory))}, extra "
                f"{sorted(set(self._memory) - set(names))}"
            )
        self._layers = [
            _ProjectedLayer(e.name, e.module.weight, self._memory[e.name],
                            self.residual_weight_atol, lam=self._layer_scales(e.name))
            for e in registry
        ]
        self._active = True

    def modify_gradients(self, policy, batch_meta) -> None:
        if not self._active:
            return
        step = batch_meta["step"]
        record = step % self.log_interval == 0
        logged = {}
        with torch.no_grad():
            for layer in self._layers:
                G = layer.weight.grad
                if G is None:
                    raise RuntimeError(f"{layer.name}: no gradient at step {step}")
                if record:
                    logged[layer.name] = _ratio(G, layer.M)
                if layer.P_grad is not None:
                    G.copy_(G @ layer.P_grad)
        if record:
            self.task_logs[self._task]["gradient_c"][step] = logged

    def after_step(self, policy, step_meta) -> None:
        if not self._active:
            return
        step = step_meta["step"]
        record = step % self.log_interval == 0
        logged = {}
        residuals, norms, finite = [], [], []
        with torch.no_grad():
            for layer in self._layers:
                W = layer.weight
                delta = W - layer.W_ref
                if record:
                    logged[layer.name] = _ratio(delta, layer.M)
                if layer.keep is not None:
                    target = (delta @ layer.M) * layer.keep  # each component keeps 1 - λ
                W.copy_(torch.addmm(layer.W_ref, delta, layer.P_update))
                applied = W - layer.W_ref
                if layer.keep is None:
                    residuals.append((applied @ layer.M).norm())
                else:
                    residuals.append((applied @ layer.M - target).norm())
                norms.append(applied.norm())
                finite.append(torch.isfinite(W).all())
                layer.displacement.add_(applied)
                layer.W_ref.copy_(W)
            # One device->host transfer per step instead of three per layer.
            residuals = torch.stack(residuals).cpu().tolist()
            norms = torch.stack(norms).cpu().tolist()
            finite = torch.stack(finite).cpu().tolist()
        for layer, residual, norm, ok in zip(self._layers, residuals, norms, finite):
            if not ok:
                raise RuntimeError(f"{layer.name}: non-finite weights at step {step}")
            bound = layer.atol + self.residual_rtol * norm
            if residual > bound:
                what, lhs = (
                    ("not orthogonal to the memory", "||D M||") if layer.keep is None
                    else ("not scaled by 1 - lambda along the memory",
                          "||D M - (D_raw M) diag(1 - lambda)||")
                )
                raise RuntimeError(
                    f"{layer.name}: applied update {what} at step {step}: {lhs} = "
                    f"{residual:.3e} > {bound:.3e} (atol {layer.atol:.3e} + rtol "
                    f"{self.residual_rtol} * ||D|| {norm:.3e})"
                )
            layer.max_residual = max(layer.max_residual, residual)
            if bound > 0:
                layer.max_residual_ratio = max(layer.max_residual_ratio, residual / bound)
        if record:
            self.task_logs[self._task]["update_c"][step] = logged

    def on_task_end(self, policy, task_idx, *, context) -> None:
        logs = self.task_logs.setdefault(task_idx, {"gradient_c": {}, "update_c": {}})
        logs["projected"] = self._active
        logs["residuals"] = {
            layer.name: {
                "max_residual": layer.max_residual,
                "max_residual_over_bound": layer.max_residual_ratio,
                "atol": layer.atol,
                "k": layer.k,
                "full_rank": layer.full_rank,
            }
            for layer in self._layers
        }
        logs["cumulative_displacement_norm"] = {
            layer.name: float(layer.displacement.norm()) for layer in self._layers
        }
        # Release ~0.5 GB of projectors and reference weights; the logs stay.
        self._layers = []
        self._active = False
        if self.update_memory:
            self._update_memory(policy, task_idx, context)
        else:
            self.memory_extended[task_idx] = False

    def save_artifacts(self, directory, task_idx, *, context) -> list[Path]:
        """``memory_task{τ}.pt`` (if any memory) and ``gpm_logs_task{τ}.json``, atomically."""
        directory = Path(directory)
        paths: list[Path] = []
        if self._memory:
            # The basis key is the constructor's eps (Task 1's). With new_energy_fraction or
            # eps_later the later extensions used other targets; each is in the history.
            eps = self.eps
            bases = {}
            for name, M in self._memory.items():
                d_in, k = M.shape
                spectrum = self._memory_spectra.get(name, torch.zeros(0, dtype=torch.float64))
                sigma = torch.zeros(d_in, dtype=torch.float64)
                sigma[: spectrum.numel()] = spectrum.clamp(min=0).sqrt()
                bases[name] = SubspaceBasis(
                    layer=name,
                    d_in=d_in,
                    n_samples=max(int(self._memory_samples.get(name, 0)), 1),
                    numerical_rank=k,
                    singular_values=sigma,
                    thresholds=(eps,),
                    ranks={eps: k},
                    rhos={eps: k / d_in},
                    vectors=M,
                    meta={
                        "kind": MEMORY_KIND,
                        "history": {
                            str(t): h[name] for t, h in self.memory_history.items() if name in h
                        },
                        **self._basis_meta(name),
                    },
                )
            meta = {
                "kind": MEMORY_KIND,
                "method": self.display_name,
                "eps": eps,
                "method_run_id": context.method_run_id,
                "seed_namespace_run_id": context.seed_namespace_run_id,
                "task_idx": task_idx,
                "task_key": context.task_key,
                "tasks_in_memory": sorted(self.memory_history),
                "memory_history": {str(t): h for t, h in self.memory_history.items()},
                "config": self.config(),
                "note": "singular_values hold sqrt of the latest residual spectrum (Eq. 8)",
            }
            if self.allocation_rule is not None:
                meta["allocation_history"] = {str(t): h for t, h in self.allocation_history.items()}
            paths.append(save_bases(directory / f"memory_task{task_idx}.pt", bases, meta))
        logs = {
            "method": self.display_name,
            "method_run_id": context.method_run_id,
            "seed_namespace_run_id": context.seed_namespace_run_id,
            "task_idx": task_idx,
            "task_key": context.task_key,
            "memory_extended": self.memory_extended.get(task_idx),
            "memory": self.memory_history.get(task_idx),
            "capture_windows": self.capture_windows.get(task_idx),
            **_json_logs(self.task_logs.get(task_idx, {})),
        }
        if self.allocation_rule is not None:
            logs["allocation"] = self.allocation_history.get(task_idx)
        paths.append(
            atomic_write_text(
                directory / f"gpm_logs_task{task_idx}.json", json.dumps(logs, indent=2) + "\n"
            )
        )
        return paths

    # ---- reporting -------------------------------------------------------------

    def _latest_logs(self) -> dict:
        return self.task_logs[max(self.task_logs)] if self.task_logs else {}

    @property
    def gradient_c(self) -> dict:
        return self._latest_logs().get("gradient_c", {})

    @property
    def update_c(self) -> dict:
        return self._latest_logs().get("update_c", {})

    @property
    def residuals(self) -> dict:
        return self._latest_logs().get("residuals", {})

    @property
    def cumulative_displacement_norm(self) -> dict:
        return self._latest_logs().get("cumulative_displacement_norm", {})

    def stored_bytes(self) -> int:
        """§8.2: the memory is the bases, k x d_in floats per layer (float32 in use)."""
        return sum(M.numel() * 4 for M in self._memory.values())

    def state_dict(self) -> dict:
        """Summaries plus the latest task's logs (flat, pilot-compatible); no tensors.

        The memory itself is an artifact (``save_artifacts``) that the stage checkpoint
        references by path and SHA-256, so checkpoints do not grow by the basis size.
        """
        latest = self._latest_logs()
        extra = ({"allocation_history": {str(t): h for t, h in self.allocation_history.items()}}
                 if self.allocation_rule is not None else {})
        return {
            **extra,
            "name": self.name,
            "display_name": self.display_name,
            "config": self.config(),
            "memory_layers": len(self._memory),
            "stored_mb": self.stored_bytes() / 1e6,
            "memory_extended": dict(self.memory_extended),
            "memory_summary": {
                str(t): _memory_summary(h) for t, h in self.memory_history.items()
            },
            "gradient_c": {str(k): v for k, v in latest.get("gradient_c", {}).items()},
            "update_c": {str(k): v for k, v in latest.get("update_c", {}).items()},
            "residuals": latest.get("residuals", {}),
            "cumulative_displacement_norm": latest.get("cumulative_displacement_norm", {}),
        }

    def describe(self) -> str:
        return f"{self.display_name} (eps {self.eps}, stores {self.stored_bytes() / 1e6:.2f} MB)"


def _validate_allocation(rule, schedule, new_energy_fraction, eps_later):
    """``(rule, schedule)`` checked: both or neither, a known rule, integer non-decreasing targets."""
    from flowcl.analysis.allocation import RULES

    if rule is None and schedule is None:
        return None, None
    if rule is None or schedule is None:
        raise ValueError("allocation_rule and capacity_schedule go together")
    if rule not in RULES:
        raise ValueError(f"allocation_rule {rule!r} is not one of {sorted(RULES)}")
    if new_energy_fraction is not None or eps_later is not None:
        raise ValueError("allocation_rule is exclusive with new_energy_fraction and eps_later")
    if not isinstance(schedule, dict) or not schedule:
        raise ValueError("capacity_schedule must be a non-empty {namespace: [counts]} mapping")
    clean = {}
    for ns, counts in schedule.items():
        counts = list(counts)
        if not counts or any(isinstance(c, bool) or int(c) != c or c <= 0 for c in counts):
            raise ValueError(f"capacity_schedule[{ns!r}] must be positive integers, got {counts}")
        counts = [int(c) for c in counts]
        if any(b < a for a, b in zip(counts, counts[1:])):
            raise ValueError(f"capacity_schedule[{ns!r}] decreases: {counts}")
        clean[str(ns)] = counts
    return str(rule), clean


def _json_logs(logs: dict) -> dict:
    return {
        "projected": logs.get("projected"),
        "gradient_c": {str(k): v for k, v in logs.get("gradient_c", {}).items()},
        "update_c": {str(k): v for k, v in logs.get("update_c", {}).items()},
        "residuals": logs.get("residuals", {}),
        "cumulative_displacement_norm": logs.get("cumulative_displacement_norm", {}),
    }


def _memory_summary(history: dict[str, dict]) -> dict:
    """Per-half medians of occupancy and energy fractions, plus exhausted-layer counts."""
    out = {}
    for half, prefix in (("trunk", "trunk."), ("decoder", "flow_head.")):
        rows = [h for n, h in history.items() if n.startswith(prefix)]
        if not rows:
            continue
        out[half] = {
            "median_rho_after": statistics.median(r["rho_after"] for r in rows),
            "median_proj_energy_fraction": statistics.median(r["proj_energy_fraction"] for r in rows),
            "k_added_total": sum(r["k_added"] for r in rows),
            "capacity_exhausted": sum(1 for r in rows if r["capacity_exhausted"]),
            "n_layers": len(rows),
        }
    return out


def _ratio(A: torch.Tensor, M: torch.Tensor) -> float:
    """``||A M|| / ||A||`` (NaN for a zero ``A``, e.g. a skipped AMP step)."""
    total = float(A.norm())
    if total == 0.0:
        return math.nan
    return float((A @ M).norm()) / total
