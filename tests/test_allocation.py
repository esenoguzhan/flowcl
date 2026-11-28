"""Allocation rules at matched capacity: the matcher, the forced-k extension, and GPM's allocated mode."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from flowcl.analysis.allocation import (
    RULES,
    LayerStats,
    allocate,
    full_count,
    k_for_target,
    match_capacity,
    protected_count,
    reallocated,
    subspace_overlap,
)
from flowcl.analysis.subspace import basis_from_gram, extend_basis, residual_stats

NEG_TOL = 1e-8


def random_gram(d: int, n: int, seed: int, decay: float = 0.85) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    scales = decay ** torch.arange(d, dtype=torch.float64)
    X = torch.randn(n, d, generator=g, dtype=torch.float64) * scales
    return X.T @ X


def memory_for(d: int, seed: int, eps: float = 0.8) -> torch.Tensor:
    basis = basis_from_gram(random_gram(d, 4 * d, seed), "m", 4 * d, (eps,), neg_tol=NEG_TOL)
    return basis.basis(eps).to(torch.float64)


def stats_of(name, M, K, d_out=3):
    return LayerStats.from_residual(name, d_out, residual_stats(M, K, name, neg_tol=NEG_TOL))


def toy_stats(name, d_in, d_out, k_before, eigenvalues, proj, total=1.0, cap=None):
    lam = torch.tensor(eigenvalues, dtype=torch.float64)
    return LayerStats(name=name, d_in=d_in, d_out=d_out, k_before=k_before, proj=proj, total=total,
                      eigenvalues=lam, cap=len(eigenvalues) if cap is None else cap)


# ---- k_for_target and the forced-k extension ------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_k_for_target_is_extend_basis_arithmetic(seed):
    d = 24
    K, M = random_gram(d, 200, 100 + seed), memory_for(d, seed)
    s = stats_of("l", M, K)
    for eps in (0.95, 0.97, 0.99):
        _, info = extend_basis(M, K, eps, "l", neg_tol=NEG_TOL)
        assert k_for_target(s, eps) == info["k_added"], eps
        assert RULES["flat"].k_added(s, eps, 0.95) == info["k_added"]
    for f in (0.5, 0.7, 0.9):
        _, info = extend_basis(M, K, 0.95, "l", neg_tol=NEG_TOL, new_energy_fraction=f)
        assert RULES["novelty"].k_added(s, f, 0.95) == info["k_added"], f


@pytest.mark.parametrize("seed", [0, 1])
def test_forced_k_extension_is_bitwise_the_default_path_at_its_k(seed):
    d = 24
    K, M = random_gram(d, 200, 200 + seed), memory_for(d, 10 + seed)
    for kwargs in ({}, {"new_energy_fraction": 0.9}):
        M_def, info_def = extend_basis(M, K, 0.97, "l", neg_tol=NEG_TOL, **kwargs)
        M_k, info_k = extend_basis(M, K, 0.97, "l", neg_tol=NEG_TOL, k_added=info_def["k_added"])
        assert torch.equal(M_def, M_k)
        assert torch.equal(info_def.pop("residual_spectrum"), info_k.pop("residual_spectrum"))
        assert info_k.pop("target_fraction") is None
        info_def.pop("target_fraction")
        assert info_def == info_k


def test_forced_k_bounds_and_zero():
    d = 16
    K, M = random_gram(d, 120, 7), memory_for(d, 3)
    s = residual_stats(M, K, "l", neg_tol=NEG_TOL)
    M0, info = extend_basis(M, K, 0.95, "l", neg_tol=NEG_TOL, k_added=0)
    assert torch.equal(M0, M.to(torch.float64)) and info["k_added"] == 0
    assert torch.equal(info["residual_spectrum"], s["eigenvalues"])  # spectrum kept for k = 0
    with pytest.raises(ValueError, match="exceeds"):
        extend_basis(M, K, 0.95, "l", neg_tol=NEG_TOL, k_added=s["cap"] + 1)
    with pytest.raises(ValueError, match="non-negative"):
        extend_basis(M, K, 0.95, "l", neg_tol=NEG_TOL, k_added=-1)
    with pytest.raises(ValueError, match="exclusive"):
        extend_basis(M, K, 0.95, "l", neg_tol=NEG_TOL, k_added=1, new_energy_fraction=0.9)
    full, _ = extend_basis(M, K, 0.95, "l", neg_tol=NEG_TOL, k_added=s["cap"])
    assert full.shape[1] == M.shape[1] + s["cap"]


# ---- rules and the matcher --------------------------------------------------------------------------


def three_layers():
    out = []
    for i, (d, seed) in enumerate([(20, 1), (24, 2), (16, 3)]):
        out.append(stats_of(f"l{i}", memory_for(d, 30 + seed, eps=0.7), random_gram(d, 160, seed), d_out=4 + i))
    return out


@pytest.mark.parametrize("rule", sorted(RULES))
def test_every_rule_is_monotone_in_its_knob_direction(rule):
    stats, r = three_layers(), RULES[rule]
    if r.geometric:
        grid = np.geomspace(r.least, r.most, 60)
    else:
        grid = np.linspace(r.least, r.most, 60)
    counts = [protected_count(stats, allocate(r, stats, float(x))) for x in grid]
    assert counts == sorted(counts), rule
    assert counts[0] < counts[-1], rule


def test_size_knob_runs_reversed():
    stats = three_layers()
    small = protected_count(stats, allocate("size", stats, 1e-6))
    large = protected_count(stats, allocate("size", stats, 1e-1))
    assert small > large  # a larger delta protects less


@pytest.mark.parametrize("rule", sorted(RULES))
def test_match_picks_the_nearest_end_of_a_bracket(rule):
    stats = three_layers()
    r = RULES[rule]
    lo = protected_count(stats, allocate(r, stats, r.least))
    hi = protected_count(stats, allocate(r, stats, r.most))
    target = lo + (hi - lo) // 3
    m = match_capacity(rule, stats, target)
    assert m["status"] == "matched"
    assert m["lower"] < target <= m["upper"]
    assert m["count"] in (m["lower"], m["upper"])
    nearest = min((m["lower"], m["upper"]), key=lambda c: (abs(c - target), -c))
    assert m["count"] == nearest
    assert m["count"] == protected_count(stats, m["k_added"])
    assert m["error_pp"] == pytest.approx(100 * (m["count"] - target) / full_count(stats))
    assert m["jump_layers"]  # the layers whose k differs between the bracket's ends


def test_an_exact_tie_goes_to_the_upper_end():
    # proj 0.9: the 0.95 floor takes 2 directions, eps = 1 all 4; counts step by d_out = 2.
    s = toy_stats("a", d_in=6, d_out=2, k_before=0, eigenvalues=[0.04, 0.03, 0.02, 0.01], proj=0.9)
    lower = protected_count([s], {"a": 2})
    m = match_capacity("flat", [s], lower + 1)  # midway between two steps
    assert (m["lower"], m["upper"]) == (lower, lower + 2)
    assert m["count"] == lower + 2


def test_a_simultaneous_jump_widens_the_bracket():
    twin = dict(d_in=8, d_out=1, k_before=0, eigenvalues=[0.04, 0.03, 0.02, 0.01], proj=0.9)
    stats = [toy_stats("a", **twin), toy_stats("b", **twin)]
    m = match_capacity("flat", stats, 5)  # floor 2 + 2; both layers step together: 4 -> 6
    assert (m["lower"], m["upper"]) == (4, 6)
    assert m["jump_layers"] == ["a", "b"]
    assert abs(m["error_pp"]) > 0.05  # the 0.05 pp gate would catch this


def test_floor_and_ceiling_bounds_record_the_endpoint():
    # proj 0.5 under the 0.95 floor: the floor alone takes all three residual directions.
    s = toy_stats("a", d_in=10, d_out=1, k_before=2, eigenvalues=[0.3, 0.1, 0.05], proj=0.5, cap=3)
    floor = protected_count([s], allocate("novelty", [s], 0.0))
    ceiling = protected_count([s], allocate("novelty", [s], RULES["novelty"].most))
    assert floor == ceiling == 2 + 3
    m = match_capacity("novelty", [s], 4)
    assert m["status"] == "floor_bound" and m["count"] == 5 and m["error"] == 1
    m = match_capacity("novelty", [s], 8)  # below the registry's 10 but above what the rule reaches
    assert m["status"] == "ceiling_bound" and m["count"] == 5 and m["error"] == -3
    with pytest.raises(ValueError, match="below the current"):
        match_capacity("novelty", [s], 1)
    with pytest.raises(ValueError, match="exceeds"):
        match_capacity("novelty", [s], 11)


def test_floor_above_target_sets_floor_bound():
    # proj below the 0.95 floor: the floor alone adds directions, so the minimum exceeds a target
    # just above the current count.
    s = toy_stats("a", d_in=10, d_out=1, k_before=1, eigenvalues=[0.4, 0.3, 0.1, 0.05], proj=0.15, cap=4)
    m = match_capacity("room", [s], 2)
    assert m["floor_count"] > 2
    assert m["status"] == "floor_bound" and m["count"] == m["floor_count"]


def test_reallocated_counts_a_moved_direction_once_and_overlap():
    dims = {"a": (2, 4), "b": (2, 4)}
    assert reallocated({"a": 2, "b": 1}, {"a": 1, "b": 2}, dims) == pytest.approx(2 / 16)
    assert reallocated({"a": 2, "b": 1}, {"a": 2, "b": 1}, dims) == 0.0
    I = torch.eye(4, dtype=torch.float64)
    assert subspace_overlap({"a": I[:, :2]}, {"a": I[:, :3]}, {"a": 2}) == pytest.approx(1.0)
    assert subspace_overlap({"a": I[:, :2]}, {"a": I[:, 2:]}, {"a": 2}) == pytest.approx(0.0)


# ---- GPM's allocated mode -------------------------------------------------------------------------


@pytest.fixture(scope="module")
def spec():
    from flowcl.data.config import load_embodiment_spec

    return load_embodiment_spec("libero_franka")


@pytest.fixture()
def capture_yaml(tmp_path):
    from omegaconf import OmegaConf

    from flowcl.utils.libero_paths import repo_root

    cfg = OmegaConf.load(repo_root() / "configs" / "analysis" / "subspace.yaml")
    cfg.min_samples_per_dim = 0.01
    cfg.num_workers = 0
    cfg.batch_size = 16
    path = tmp_path / "capture.yaml"
    OmegaConf.save(cfg, path)
    return str(path)


def run_three_tasks(spec, capture_yaml, **method_kwargs):
    from flowcl.data.dataset import ChunkedActionDataset
    from flowcl.data.episode import Episode
    from flowcl.data.stats import compute_stats
    from flowcl.methods.base import TaskContext
    from flowcl.methods.gpm import GPM
    from flowcl.models.build import build_policy
    from flowcl.train.trainer import TrainConfig, train_one_task

    def episode(task, seed):
        rng = np.random.default_rng(seed)
        h, w = spec.observation.image_size
        return Episode(images={c: rng.integers(0, 255, (18, h, w, 3), dtype=np.uint8) for c in spec.cameras},
                       state=rng.normal(size=(18, spec.d_state)).astype(np.float32),
                       action=rng.uniform(-1, 1, size=(18, spec.d_action)).astype(np.float32),
                       language=f"do {task}", task_id=task, embodiment=spec.name)

    keys = ["toy/one", "toy/two", "toy/three"]
    episodes = {k: [episode(k, 10 * i + s) for s in range(2)] for i, k in enumerate(keys)}
    stats = compute_stats(episodes[keys[0]], embodiment=spec.name, task_id=keys[0])
    torch.manual_seed(0)
    policy = build_policy("flowpolicy_small", spec, pretrained=False)
    for p in policy.parameters():
        if p.requires_grad:
            nn.init.normal_(p, std=0.05)
    method = GPM(update_memory=True, capture_config=capture_yaml, log_interval=1, **method_kwargs)
    snaps = []
    for idx, key in enumerate(keys):
        data = ChunkedActionDataset(episodes[key], spec, stats)
        ctx = TaskContext(task_key=key, dataset=data, device="cpu", seed_namespace_run_id="toy_ns",
                          method_run_id="toy_run")
        cfg = TrainConfig(steps=3, batch_size=4, device="cpu", amp=False, num_workers=0, warmup_steps=1,
                          log_every=0)
        train_one_task(policy, data, cfg, method=method, task_idx=idx,
                       generator=torch.Generator().manual_seed(idx), context=ctx)
        snaps.append({n: p.detach().clone() for n, p in policy.named_parameters()})
    return policy, method, snaps, keys


def counts_of(method, task):
    return sum(h["d_out"] * h["k_after"] for h in method.memory_history[task].values())


def test_allocated_gpm_keeps_task1_and_hits_the_scheduled_counts(spec, capture_yaml, tmp_path):
    from flowcl.methods.base import TaskContext
    from flowcl.methods.gpm import GPM
    from flowcl.utils.run import file_sha256

    policy, plain, plain_snaps, keys = run_three_tasks(spec, capture_yaml)
    dims = {e.name: tuple(e.module.weight.shape) for e in policy.projectable_layers()}
    c0 = sum(dims[n][0] * plain.memory_history[0][n]["k_after"] for n in dims)
    full = sum(do * di for do, di in dims.values())
    schedule = {"toy_ns": [c0 + (full - c0) // 4, c0 + (full - c0) // 3]}
    for rule in ("novelty", "room"):
        _, alloc, snaps, _ = run_three_tasks(spec, capture_yaml, allocation_rule=rule,
                                             capacity_schedule=schedule)
        for stage in (0, 1):  # trained under no memory, then under T1's (0.95) memory
            for n, t in plain_snaps[stage].items():
                assert torch.equal(t, snaps[stage][n]), (rule, stage, n)
        for n in plain.memory_history[0]:
            assert plain.memory_history[0][n] == alloc.memory_history[0][n]
        assert sorted(alloc.allocation_history) == [1, 2]
        for task in (1, 2):
            a = alloc.allocation_history[task]
            target = schedule["toy_ns"][task - 1]
            assert a["target"] == target and a["count"] == counts_of(alloc, task)
            assert a["status"] in ("matched", "floor_bound", "ceiling_bound")
            if a["status"] == "matched":
                assert a["lower"] < target <= a["upper"]
        assert alloc.display_name == f"gpm_projected_adam_alloc_{rule}"

        ctx = TaskContext(task_key=keys[2], dataset=None, device="cpu", seed_namespace_run_id="toy_ns",
                          method_run_id="toy_run")
        memory_path = alloc.save_artifacts(tmp_path / rule, 2, context=ctx)[0]
        sha = file_sha256(memory_path)
        again = GPM(allocation_rule=rule, capacity_schedule=schedule)
        again.restore_memory(memory_path, sha, task_idx=2)
        assert again.allocation_history == alloc.allocation_history
        with pytest.raises(ValueError, match="allocation_rule"):
            GPM().restore_memory(memory_path, sha)
        with pytest.raises(ValueError, match="capacity_schedule"):
            GPM(allocation_rule=rule, capacity_schedule={"toy_ns": [schedule["toy_ns"][0] + 1,
                                                                    schedule["toy_ns"][1]]}
                ).restore_memory(memory_path, sha)


def test_allocated_gpm_needs_a_known_namespace(spec, capture_yaml):
    with pytest.raises(KeyError, match="no capacity schedule"):
        run_three_tasks(spec, capture_yaml, allocation_rule="novelty", capacity_schedule={"other_ns": [10**9]})


def test_allocation_kwargs_validation_name_and_config():
    from flowcl.methods.gpm import GPM

    sched = {"ns": [10, 20]}
    assert "allocation_rule" not in GPM().config()  # unset: the metadata plain GPM always had
    g = GPM(allocation_rule="size", capacity_schedule=sched)
    assert g.display_name == "gpm_projected_adam_alloc_size"
    assert g.config()["allocation_rule"] == "size" and g.config()["capacity_schedule"] == sched
    assert g.capacity_target("ns", 1) == 10 and g.capacity_target("ns", 2) == 20
    with pytest.raises(KeyError):
        g.capacity_target("ns", 3)
    with pytest.raises(KeyError):
        g.capacity_target("ns", 0)
    for bad in ({"allocation_rule": "novelty"}, {"capacity_schedule": sched},
                {"allocation_rule": "nope", "capacity_schedule": sched},
                {"allocation_rule": "novelty", "capacity_schedule": sched, "new_energy_fraction": 0.9},
                {"allocation_rule": "novelty", "capacity_schedule": sched, "eps_later": 0.99},
                {"allocation_rule": "novelty", "capacity_schedule": {"ns": [20, 10]}},
                {"allocation_rule": "novelty", "capacity_schedule": {"ns": [1.5]}},
                {"allocation_rule": "novelty", "capacity_schedule": {}}):
        with pytest.raises(ValueError):
            GPM(**bad)


@pytest.mark.parametrize("rule", ["novelty", "size", "room"])
def test_method_yamls_are_gpm_plus_the_rule_and_schedule(rule):
    from flowcl.data.config import load_method_config
    from flowcl.methods.gpm import GPM

    name, kwargs = load_method_config(f"gpm_alloc_{rule}")
    plain_name, plain = load_method_config("gpm")
    assert name == plain_name == "gpm"
    assert kwargs.pop("allocation_rule") == rule
    schedule = kwargs.pop("capacity_schedule")
    assert sorted(schedule) == ["seq_hetero__seq_ft__seed0"]  # env B: seed 0 only (rule amendment, 22 Nov)
    assert all(len(c) == 3 for c in schedule.values())
    assert kwargs == plain
    assert GPM(**load_method_config(f"gpm_alloc_{rule}")[1]).display_name == f"gpm_projected_adam_alloc_{rule}"


# ---- the pilot's analysis and queue checks ---------------------------------------------------------


def test_acc_ci_pairs_states_with_their_repetitions():
    from flowcl.experiments.allocation_rules import acc_state_paired_ci

    boot = {"n_resamples": 2000, "confidence": 0.95, "seed": 0}
    rng = np.random.default_rng(0)
    a = {k: rng.integers(0, 2, size=(3, 50)).astype(float) for k in "wxyz"}
    same = acc_state_paired_ci(a, {k: v.copy() for k, v in a.items()}, boot)
    assert same["diff"] == 0.0 and same["low"] == same["high"] == 0.0
    ones = {k: np.ones((3, 50)) for k in "wxyz"}
    zeros = {k: np.zeros((3, 50)) for k in "wxyz"}
    assert acc_state_paired_ci(ones, zeros, boot)["diff"] == 1.0
    # One task better by 0.4 on every state, the others equal: dACC = 0.1 exactly, zero width.
    better = {**a, "w": np.full((3, 50), 1.0)}
    b = {**a, "w": np.full((3, 50), 0.6)}
    ci = acc_state_paired_ci(better, b, boot)
    assert ci["diff"] == pytest.approx(0.1) and ci["low"] == pytest.approx(0.1)
    assert (ci["n_states"], ci["repetitions"], ci["n_tasks"]) == (50, 3, 4)
    with pytest.raises(ValueError):
        acc_state_paired_ci({"w": np.ones((3, 50))}, {"w": np.ones((2, 50))}, boot)


def test_labels_and_the_across_arm_sentence():
    from flowcl.experiments.allocation_rules import label, overall

    assert label({"low": 0.01, "high": 0.2}) == "allocation_helps"
    assert label({"low": -0.2, "high": -0.01}) == "allocation_hurts"
    assert label({"low": -0.1, "high": 0.1}) == "unresolved"
    null = {a: {"label": "unresolved"} for a in ("novelty", "size", "room")}
    assert overall(null)["outcome"] == "no_resolvable_difference"
    assert overall({**null, "room": {"label": "allocation_hurts"}})["outcome"] == "per_arm"
    assert overall({"novelty": {"label": "unresolved"}})["outcome"] == "per_arm"


def test_config_diff_allows_only_neutral_new_keys(tmp_path):
    from omegaconf import OmegaConf

    from flowcl.experiments.allocation_rules import config_diff

    base = {"run_id": "old", "method": {"eps_later": 0.99}, "train": {"steps": 30000},
            "provenance": {"identity_stages": [0, 1]}}
    newer = {"run_id": "new", "method": {"allocation_rule": "room"}, "train": {"steps": 30000,
             "augment_color": 0.0, "checkpoint_every": 0, "augment_shadow": 0.0, "augment_shadow_maps": None,
             "augment_shadow_map_share": 0.0, "augment_shadow_cameras": "all",
             "vision_trainable_blocks": 0, "vision_lr_scale": 0.1},
             "provenance": {"identity_stages": [0, 1],
             "identity_reference_checkpoints": {}}}
    for name, cfg in (("old", base), ("new", newer)):
        (tmp_path / name).mkdir()
        OmegaConf.save(OmegaConf.create(cfg), tmp_path / name / "config.yaml")
    assert config_diff(tmp_path / "new", tmp_path / "old")["passed"]
    newer["train"]["augment_color"] = 0.3
    OmegaConf.save(OmegaConf.create(newer), tmp_path / "new" / "config.yaml")
    assert not config_diff(tmp_path / "new", tmp_path / "old")["passed"]
    newer["train"]["augment_color"], newer["train"]["steps"] = 0.0, 200
    OmegaConf.save(OmegaConf.create(newer), tmp_path / "new" / "config.yaml")
    assert not config_diff(tmp_path / "new", tmp_path / "old")["passed"]


def test_rule_file_registers_env_b_seed_0_and_keeps_gamma_superseded():
    from flowcl.experiments.alloc_queue import REFERENCE_PINS, config_check, pin_files
    from flowcl.experiments.allocation_rules import ARMS, load_rule, results_root
    from flowcl.utils.libero_paths import repo_root

    rule = load_rule()
    assert rule["arms"] == list(ARMS) and rule["comparator"] == "e99"
    assert rule["environment"]["torch"] == "2.9.1+cu128" and rule["prediction_source"] == "e99"
    assert results_root(rule) == repo_root() / "results" / "envB"
    assert sorted(rule["pins"]) == sorted(rule["predictions"]) == ["0"]
    assert sorted(rule["pins"]["0"]) == sorted([*pin_files(rule), *REFERENCE_PINS])
    for arm in ARMS:
        p = rule["predictions"]["0"][arm]
        assert len(p["k_hash"]) == 64 and p["jump_layers"] and p["status"] == "matched"
        assert abs(p["error_pp"]) <= rule["gates"]["matching_tol_pp"]
        assert p["reallocated_vs_e99_pp"] >= rule["gates"]["distinct_min_pp"]
    old = rule["superseded_envA"]
    assert sorted(old["pins"]) == sorted(old["predictions"]) == ["0", "1", "2"]
    assert all("ne90_memory1" in old["pins"][s] for s in old["pins"])
    assert config_check([0])["passed"]
    assert not config_check([1])["passed"]  # no env-B schedule for seed 1 yet
    # amendment 2: T4's rep-0 rerun is checked by tolerance
    assert rule["evaluation"]["rep0_tolerance"] == {"tasks": [3], "test": "mcnemar_exact_two_sided", "alpha": 0.05}


def test_mcnemar_exact_p_values():
    from flowcl.experiments.allocation_rules import mcnemar_exact_p

    assert mcnemar_exact_p(0, 0) == 1.0
    assert mcnemar_exact_p(4, 0) == mcnemar_exact_p(0, 4) == 0.125
    assert mcnemar_exact_p(5, 0) == 0.0625
    assert mcnemar_exact_p(6, 0) == 0.03125
    assert mcnemar_exact_p(2, 1) == 1.0
    assert mcnemar_exact_p(10, 2) == pytest.approx(2 * (1 + 12 + 66) / 4096)


def test_tolerant_reproduction_check_takes_seeds_exactly_and_outcomes_by_mcnemar():
    from types import SimpleNamespace as NS

    from flowcl.experiments.allocation_rules import tolerant_reproduction_check

    tol = {"tasks": [3], "test": "mcnemar_exact_two_sided", "alpha": 0.05}
    n = 50
    stored = NS(successes=[True] * 45 + [False] * 5, n_steps=[200] * 45 + [600] * 5, seeds=list(range(n)))
    # 4 rerun-only successes and other step counts: passes the tolerance, not the bitwise check
    rerun = NS(successes=[True] * 49 + [False], n_steps=[201] * 45 + [300] * 4 + [600], seeds=list(range(n)))
    out = tolerant_reproduction_check(rerun, stored, n, tol)
    assert out["passed"] and out["mode"] == "tolerance"
    assert (out["stored_only_success"], out["rerun_only_success"], out["p_value"]) == (0, 4, 0.125)
    assert not out["bitwise"]["passed"] and out["n_steps_differ"] == 49
    # 6 stored-only successes: rejected
    worse = NS(successes=[False] * 6 + [True] * 39 + [False] * 5, n_steps=[600] * 6 + [200] * 39 + [600] * 5,
               seeds=list(range(n)))
    rejected = tolerant_reproduction_check(worse, stored, n, tol)
    assert not rejected["passed"] and "McNemar" in rejected["problems"][0]
    # identical outcomes, one seed differs: fails
    reseeded = NS(successes=stored.successes, n_steps=stored.n_steps, seeds=[99] + list(range(1, n)))
    bad = tolerant_reproduction_check(reseeded, stored, n, tol)
    assert not bad["passed"] and "seeds differ" in bad["problems"][0]
    with pytest.raises(ValueError):
        tolerant_reproduction_check(rerun, stored, n, {"test": "chi2", "alpha": 0.05})


def test_pin_files_follow_the_prediction_source():
    from flowcl.experiments.alloc_queue import pin_files

    assert pin_files({"prediction_source": "e99"})["e99_memory1"] == ("e99", "method/memory_task1.pt")
    assert "ne90_memory1" not in pin_files({"prediction_source": "e99"})
    assert pin_files({})["ne90_memory1"] == ("ne90", "method/memory_task1.pt")


def test_environment_check_refuses_a_run_from_another_torch(tmp_path):
    import torch as _torch

    from flowcl.experiments.alloc_queue import environment_check

    here = _torch.__version__
    good, old, bare = tmp_path / "good", tmp_path / "old", tmp_path / "bare"
    for d in (good, old, bare):
        d.mkdir()
    (good / "requirements.txt").write_text(f"numpy==1.26.4\ntorch=={here}\ntorchvision==0.0\n")
    (old / "requirements.txt").write_text("torch==2.4.1+cu121\n")
    rule = {"environment": {"name": "envB", "torch": here}}
    assert environment_check(rule, [good])["passed"]
    bad = environment_check(rule, [good, old, bare])
    assert not bad["passed"] and len(bad["problems"]) == 2
    assert not environment_check({"environment": {"name": "x", "torch": "0.0"}}, [])["passed"]
    assert environment_check({}, [old])["passed"]  # env A rule: no environment block


def test_env_b_report_config_derives_every_seq_ft_reference():
    from omegaconf import OmegaConf

    from flowcl.utils.libero_paths import repo_root

    cfg = repo_root() / "configs" / "analysis"
    envb = OmegaConf.to_container(OmegaConf.load(cfg / "sequence_report_envb.yaml"))["criteria"]
    base = OmegaConf.to_container(OmegaConf.load(cfg / "sequence_report.yaml"))["criteria"]
    assert envb["margin_pp"] == base["margin_pp"] and envb["fallback_tasks"] == base["fallback_tasks"]
    entries = envb["expected_thresholds_by_reference"]
    assert sorted(entries) == [f"seq_hetero__seq_ft__seed{s}" for s in range(3)]
    assert all(e == {"mode": "derived", "margin": base["margin_pp"] / 100} for e in entries.values())


def test_smoke_preflight_needs_no_production_schedule_for_its_seed(tmp_path):
    import torch as _torch

    from flowcl.experiments.alloc_queue import preflight

    refs = tmp_path / "refs"
    for run, files in (("seq_hetero__seq_ft__seed2", ["checkpoints/stage0.pt"]),
                       ("seq_hetero__gpm_projected_adam__seed2",
                        ["checkpoints/stage0.pt", "checkpoints/stage1.pt", "method/memory_task0.pt"])):
        for f in files:
            (refs / run / f).parent.mkdir(parents=True, exist_ok=True)
            (refs / run / f).write_bytes(b"x")
        (refs / run / "requirements.txt").write_text(f"torch=={_torch.__version__}\n")
    rule = tmp_path / "rule.yaml"
    rule.write_text(f"environment: {{name: envB, torch: '{_torch.__version__}'}}\n")
    out = preflight([2], results=tmp_path / "smoke", smoke=True, refs=refs, rule_file=rule,
                    gpu_pids=lambda: [], disk=lambda p: 100.0)
    assert out["passed"], out["checks"]
    assert not preflight([2], results=tmp_path / "smoke", smoke=True, refs=refs, rule_file=rule,
                         gpu_pids=lambda: [123], disk=lambda p: 100.0)["passed"]


def test_evaluation_report_keeps_the_runner_text_cache_and_the_pilot_requires_it(tmp_path):
    from flowcl.envs.evaluation import EvaluationReport
    from flowcl.experiments.allocation_rules import text_cache_problems

    keys = ["libero_spatial/pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate",
            "libero_10/KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it"]
    tc = {"curriculum": "seq_hetero", "amp": True,
          "tasks": {keys[0]: {"text": "a", "precision": "amp"}, keys[1]: {"text": "b", "precision": "fp32"}}}
    report = EvaluationReport(run_id="ns", stage=3, text_cache=tc)
    again = EvaluationReport.load(report.save(tmp_path / "e.json"))
    assert again.text_cache == tc and text_cache_problems(again, keys) == []
    assert "text_cache" not in EvaluationReport(run_id="ns", stage=3).as_dict()
    assert text_cache_problems(EvaluationReport(run_id="ns", stage=3), keys)
    wrong = {**tc, "tasks": {**tc["tasks"], keys[0]: {"text": "a", "precision": "fp32"}}}
    assert len(text_cache_problems(EvaluationReport(run_id="ns", stage=3, text_cache=wrong), keys)) == 1
    assert text_cache_problems(EvaluationReport(run_id="ns", stage=3, text_cache={**tc, "amp": False}), keys)


def test_rebuild_runner_text_cache_refuses_a_used_cache():
    from types import SimpleNamespace

    from flowcl.train.continual import rebuild_runner_text_cache

    policy = SimpleNamespace(text_encoder=SimpleNamespace(_cache={"already": None}))
    with pytest.raises(RuntimeError, match="not fresh"):
        rebuild_runner_text_cache(policy, "seq_hetero", "cpu", amp=True)


ENVB = __import__("pathlib").Path(__file__).resolve().parents[1] / "results" / "envB"


@pytest.mark.skipif(not (ENVB / "seq_hetero__gpm_projected_adam_e99__seed0" / "result.json").is_file(),
                    reason="env-B reference runs not on this machine")
def test_env_b_comparator_checks_on_the_retrained_runs():
    from flowcl.experiments.alloc_queue import archived_e99_check
    from flowcl.experiments.allocation_rules import load_rule

    rule = load_rule()
    assert archived_e99_check(0, ENVB, rule)["passed"]
    wrong = {**rule, "pins": {"0": {**rule["pins"]["0"], "gpm_stage0": "0" * 64}}}
    assert not archived_e99_check(0, ENVB, wrong)["passed"]
