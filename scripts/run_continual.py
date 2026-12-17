"""Thin CLI: run one sequential continual-learning experiment.

Spec §1: no logic in scripts/. See :mod:`flowcl.train.continual`.

Examples::

    uv run python scripts/run_continual.py --curriculum seq_hetero --method seq_ft
    uv run python scripts/run_continual.py --curriculum seq_hetero --reverse --seed 1
    uv run python scripts/run_continual.py --curriculum seq_hetero --joint-reference
"""

from __future__ import annotations

import argparse
from pathlib import Path

from omegaconf import OmegaConf

from flowcl.data.config import load_embodiment_spec, load_method_config
from flowcl.data.curriculum import load_curriculum
from flowcl.envs.evaluation import eval_config_from_dict
from flowcl.train.continual import run_continual
from flowcl.train.trainer import TrainConfig
from flowcl.utils.libero_paths import repo_root


def parse_identity_checkpoints(parser, values: list[str]) -> dict[int, Path]:
    """``["1=path", ...]`` -> ``{1: Path("path")}``; a malformed or repeated stage is an error."""
    out: dict[int, Path] = {}
    for value in values:
        stage, sep, path = value.partition("=")
        if not sep or not stage.strip().isdigit() or not path:
            parser.error(f"--identity-reference-checkpoint expects STAGE=PATH, got {value!r}")
        if int(stage) in out:
            parser.error(f"--identity-reference-checkpoint gives stage {stage} twice")
        out[int(stage)] = Path(path)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curriculum", required=True)
    parser.add_argument(
        "--reverse",
        action="store_true",
        help=(
            "Derive the reverse-order curriculum (§5). Note this also changes which "
            "task §3.3 fits normalization statistics on."
        ),
    )
    parser.add_argument("--method", default="seq_ft", help="configs/method/<name>.yaml")
    parser.add_argument("--embodiment", default="libero_franka")
    parser.add_argument("--policy", default="flowpolicy_base")
    parser.add_argument("--eval-config", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")

    parser.add_argument(
        "--steps-per-task",
        type=int,
        default=30000,
        help="Optimiser steps per curriculum stage.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--n-episodes", type=int, default=None)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument(
        "--no-eval",
        action="store_true",
        help=(
            "Train without rollouts. Exercises the training path where no GL context "
            "exists; produces no retention matrix and therefore no metrics."
        ),
    )
    parser.add_argument(
        "--joint-reference",
        action="store_true",
        help=(
            "Train the §10.4 joint multi-task reference on the union instead of "
            "running the curriculum sequentially."
        ),
    )
    parser.add_argument(
        "--joint-eval-namespace",
        default=None,
        metavar="RUN_ID",
        help="With --joint-reference: take the rollout seeds from this run's namespace (e.g. "
             "seq_hetero__seq_ft__seed0), so its episodes pair with the sequential runs'.",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Run on an uncommitted tree (recorded). Final Stage A runs must not use this.",
    )
    parser.add_argument(
        "--exist-ok",
        action="store_true",
        help="Write into an existing run directory. Off by default: never overwrite a run.",
    )
    parser.add_argument(
        "--single-task-baseline",
        action="store_true",
        help="Write FWT against the Gate 0 single-task references (must exist).",
    )
    parser.add_argument(
        "--t1-reference-run",
        type=Path,
        default=None,
        help=(
            "Run directory to compare the stage-0 model against (fail fast on a broken "
            "pairing). Default for non-seq_ft methods: the seed-namespace (seq_ft) run, "
            "if it exists."
        ),
    )
    parser.add_argument("--no-t1-check", action="store_true")
    parser.add_argument(
        "--identity-reference-run",
        type=Path,
        default=None,
        help="Run whose checkpoints this run must equal bitwise at --identity-stages.",
    )
    parser.add_argument("--identity-stages", type=int, nargs="*", default=[])
    parser.add_argument(
        "--identity-reference-checkpoint",
        action="append",
        default=[],
        metavar="STAGE=PATH",
        help="A checkpoint file this run's stage STAGE must equal bitwise (e.g. a bracket arm's "
             "checkpoints/final.pt). Repeatable.",
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=None,
        help="Write the run under this directory instead of results/ (smoke runs only).",
    )
    parser.add_argument("--t1-pairing-max-rel-diff", type=float, default=None)
    parser.add_argument(
        "--no-eval-unseen",
        action="store_true",
        help="A3: after each stage evaluate only the tasks trained so far (8-task and hardware runs). "
             "Recorded in config.yaml and result.json; refuses --single-task-baseline (FWT).",
    )
    parser.add_argument(
        "--probe-every",
        type=int,
        default=None,
        metavar="N",
        help="Measure every earlier task's flow loss on a fixed probe batch at each stage's start and every "
             "N steps (train/stage{K}_probes.json). Off by default.",
    )
    parser.add_argument(
        "--resume-run",
        type=Path,
        default=None,
        help=(
            "Resume this run at a stage boundary (with --start-stage K): start from its "
            "checkpoints/stage{K-1}.pt, restore the method state, keep its seed namespace and "
            "stats, import its evaluations of stages < K, and train stages K.. into a new run "
            "directory (never the source's)."
        ),
    )
    parser.add_argument("--start-stage", type=int, default=0)
    parser.add_argument(
        "--init-stage0-checkpoint",
        type=Path,
        default=None,
        help="A trained single-task checkpoint of stage 0's task (e.g. a gate0 final.pt) that stands in for "
             "stage 0 instead of training it: its weights and stats, then the method's task-0 hooks (GPM's "
             "memory). Training starts at stage 1. Needs --no-eval and --no-t1-check.",
    )
    # Image augmentation, as scripts/gate0.py (flowcl.data.augment; 0 = off, every registered LIBERO run).
    parser.add_argument("--augment-shift-px", type=int, default=0,
                        help="Random image shifts of up to this many pixels while training (0 = off).")
    parser.add_argument("--augment-color", type=float, default=0.0,
                        help="Brightness/contrast/saturation jitter in [1-c, 1+c] while training (0 = off).")
    parser.add_argument("--augment-daylight", type=float, default=0.0,
                        help="Daylight relighting of this strength while training (0 = off).")
    parser.add_argument("--augment-shadow", type=float, default=0.0,
                        help="Probability per image of a shadow (flowcl.data.augment.shadow; 0 = off).")
    parser.add_argument("--augment-shadow-maps", default=None,
                        help="Ratio-map bank (.npz, scripts/hw/piper_shadow_maps.py) for the front camera.")
    parser.add_argument("--augment-shadow-map-share", type=float, default=0.0,
                        help="Share of the front camera's shadows drawn from the map bank.")
    parser.add_argument("--augment-shadow-cameras", default="all",
                        help="'all' or comma-separated cameras that get shadows.")
    parser.add_argument(
        "--resume-sha256",
        default=None,
        help="Expected SHA-256 of the resume checkpoint (recorded either way).",
    )
    parser.add_argument(
        "--check-resume-only",
        action="store_true",
        help="With --resume-run: run every resume check under this command's exact recipe (the source "
             "loaded on CPU), print the resume record (namespace and its origin included) as JSON, and "
             "create nothing. Exit 1 if the source would be refused.",
    )
    parser.add_argument(
        "--rebuild-memory",
        action="store_true",
        help="With --resume-run at --start-stage 2 from a GPM run that differs only in eps_later: rebuild the "
             "memory after task 1 at this method's threshold on the source's stage-1 weights (refused unless the "
             "rebuild at the source's own threshold reproduces its stored memory); see memory_rebuild.json.",
    )
    parser.add_argument(
        "--rebuild-check-only",
        type=Path,
        default=None,
        metavar="OUT",
        help="With --rebuild-memory: run the capture and the reference check on the GPU, write the validation "
             "report (commit, source SHAs, thresholds) to OUT and create no run. Exit 1 if the check fails.",
    )
    args = parser.parse_args()
    if args.joint_eval_namespace is not None and not args.joint_reference:
        parser.error("--joint-eval-namespace needs --joint-reference")
    if (args.resume_run is None) != (args.start_stage == 0):
        parser.error("--resume-run and --start-stage K (K >= 1) go together")
    if args.check_resume_only and args.resume_run is None:
        parser.error("--check-resume-only needs --resume-run")
    if args.rebuild_memory and args.resume_run is None:
        parser.error("--rebuild-memory needs --resume-run")
    if args.rebuild_check_only is not None and (not args.rebuild_memory or args.check_resume_only):
        parser.error("--rebuild-check-only needs --rebuild-memory and not --check-resume-only")
    if args.init_stage0_checkpoint is not None and not (args.no_eval and args.no_t1_check):
        parser.error("--init-stage0-checkpoint needs --no-eval and --no-t1-check (stage 0 is adopted, not trained)")

    spec = load_embodiment_spec(args.embodiment)
    curriculum = load_curriculum(args.curriculum)
    if args.reverse:
        curriculum = curriculum.reversed()

    eval_path = args.eval_config or (
        repo_root() / "configs" / "eval" / "libero_eval.yaml"
    )
    eval_payload = OmegaConf.to_container(OmegaConf.load(eval_path), resolve=True)
    if args.n_episodes is not None:
        eval_payload["n_episodes"] = args.n_episodes
    eval_cfg = eval_config_from_dict(eval_payload)

    train_cfg = TrainConfig(
        steps=args.steps_per_task,
        batch_size=args.batch_size,
        lr=args.lr,
        num_workers=args.num_workers,
        device=args.device,
        amp=args.amp,
        augment_shift_px=args.augment_shift_px,
        augment_color=args.augment_color,
        augment_daylight=args.augment_daylight,
        augment_shadow=args.augment_shadow,
        augment_shadow_maps=(str(Path(args.augment_shadow_maps).resolve()) if args.augment_shadow_maps else None),
        augment_shadow_map_share=args.augment_shadow_map_share,
        augment_shadow_cameras=args.augment_shadow_cameras,
    )

    if args.joint_reference:
        from flowcl.experiments.references import run_joint_reference

        # Scale the budget with the task count so each task gets the same number of
        # gradient steps as one sequential stage.
        train_cfg.steps = args.steps_per_task * len(curriculum)
        reference = run_joint_reference(
            curriculum,
            spec=spec,
            policy_config=args.policy,
            train_cfg=train_cfg,
            eval_cfg=eval_cfg,
            seed=args.seed,
            bootstrap=eval_payload.get("bootstrap"),
            results_root=args.results_root,
            pretrained=not args.no_pretrained,
            eval_namespace=args.joint_eval_namespace,
            exist_ok=args.exist_ok,
            require_clean_tree=not args.allow_dirty,
        )
        print(f"[flowcl] joint reference mean success {reference.mean_rate():.3f}")
        return

    from flowcl.train.continual import T1_PAIRING_MAX_REL_DIFF, seed_namespace_run_id

    method_name, method_kwargs = load_method_config(args.method)
    t1_reference = args.t1_reference_run
    if t1_reference is None and not args.no_t1_check and method_name != "seq_ft":
        candidate = repo_root() / "results" / seed_namespace_run_id(curriculum.name, args.seed)
        if (candidate / "checkpoints" / "stage0.pt").is_file():
            t1_reference = candidate
    if args.no_t1_check or args.resume_run is not None:  # a resumed run does not retrain T1
        t1_reference = None
    outcome = run_continual(
        curriculum,
        method_name=method_name,
        spec=spec,
        policy_config=args.policy,
        train_cfg=train_cfg,
        eval_cfg=eval_cfg,
        method_kwargs=method_kwargs,
        seed=args.seed,
        bootstrap=eval_payload.get("bootstrap"),
        pretrained=not args.no_pretrained,
        evaluate=not args.no_eval,
        exist_ok=args.exist_ok,
        single_task_baseline=args.single_task_baseline,
        require_clean_tree=not args.allow_dirty,
        t1_reference_run=t1_reference,
        t1_pairing_max_rel_diff=(
            args.t1_pairing_max_rel_diff
            if args.t1_pairing_max_rel_diff is not None
            else T1_PAIRING_MAX_REL_DIFF
        ),
        identity_reference_run=args.identity_reference_run,
        identity_stages=tuple(args.identity_stages),
        identity_reference_checkpoints=parse_identity_checkpoints(
            parser, args.identity_reference_checkpoint
        ),
        results_root=args.results_root,
        resume_run=args.resume_run,
        start_stage=args.start_stage,
        resume_sha256=args.resume_sha256,
        eval_unseen=not args.no_eval_unseen,
        probe_every=args.probe_every,
        check_resume_only=args.check_resume_only,
        init_checkpoint=args.init_stage0_checkpoint,
        rebuild_memory=args.rebuild_memory,
        rebuild_check_out=args.rebuild_check_only,
    )
    if args.check_resume_only:
        import json

        print(json.dumps({"passed": True, **outcome}, indent=2))
    if args.rebuild_check_only is not None:
        import json

        print(json.dumps({k: v for k, v in outcome.items() if k != "layers"}, indent=2))
        if not outcome["passed"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
