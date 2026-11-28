"""Thin CLI: run §10.3 Gate 0 -- is single-task success adequate?

Spec §1: no logic in scripts/. Argument parsing and delegation only; the experiment
lives in :mod:`flowcl.experiments.gate0`.

Example::

    uv run python scripts/gate0.py --curriculum seq_hetero --train-steps 30000

Smoke runs (``--n-episodes`` set, or ``--train-steps`` below 30000) must pass both
``--results-root`` and ``--out-dir`` outside the repository's ``results/``: otherwise the
single-task run directory and the report (default ``results/gate0/``) would overwrite real ones.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from omegaconf import OmegaConf

from flowcl.data.config import load_embodiment_spec
from flowcl.data.curriculum import load_curriculum
from flowcl.data.tasks import resolve_tasks
from flowcl.envs.evaluation import eval_config_from_dict
from flowcl.experiments.gate0 import run_gate0, train_single_task_reference
from flowcl.train.trainer import TrainConfig
from flowcl.utils.libero_paths import repo_root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--curriculum",
        help="Curriculum config name, e.g. seq_hetero. Gate 0 covers its tasks.",
    )
    source.add_argument(
        "--tasks",
        nargs="+",
        metavar="SUITE/TASK_NAME",
        help="Explicit task keys, for evaluating a single task in isolation.",
    )

    parser.add_argument("--embodiment", default="libero_franka")
    parser.add_argument("--policy", default="flowpolicy_base")
    parser.add_argument("--eval-config", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--results-root",
        type=Path,
        default=None,
        help="Where the single-task run directory goes (default: the repository's results/).",
    )

    parser.add_argument("--train-steps", type=int, default=30000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--accumulation-steps", type=int, default=1,
                        help="Batches per optimiser step: a smaller batch keeps the same effective one.")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument(
        "--n-demos",
        type=int,
        default=None,
        help="Demos per task; default is all 50 (§3.2).",
    )
    parser.add_argument(
        "--n-episodes",
        type=int,
        default=None,
        help="Override the §8.1 rollout count. Smoke tests only.",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Skip pretrained encoder weights. Wiring smoke tests only -- a Gate 0 "
        "verdict from randomly initialised encoders is meaningless.",
    )
    parser.add_argument(
        "--no-eval",
        action="store_true",
        help="Train the single-task policies and stop: no rollouts and no Gate 0 verdict. "
        "For embodiments without a simulator (the piper suite).",
    )
    parser.add_argument("--augment-shift-px", type=int, default=0,
                        help="Random image shifts of up to this many pixels while training (0 = off).")
    parser.add_argument("--augment-color", type=float, default=0.0,
                        help="Brightness/contrast/saturation jitter in [1-c, 1+c] while training (0 = off).")
    parser.add_argument("--augment-daylight", type=float, default=0.0,
                        help="Daylight relighting of this strength while training: colour temperature, "
                        "an illumination ramp and colour jitter (flowcl.data.augment; 0 = off).")
    parser.add_argument("--augment-shadow", type=float, default=0.0,
                        help="Probability per image of a shadow: a synthetic window pattern, or a real "
                        "ratio map on the front camera (flowcl.data.augment.shadow; 0 = off).")
    parser.add_argument("--augment-shadow-maps", default=None,
                        help="Ratio-map bank (.npz, scripts/hw/piper_shadow_maps.py) for the front camera.")
    parser.add_argument("--augment-shadow-map-share", type=float, default=0.0,
                        help="Share of the front camera's shadows drawn from the map bank.")
    parser.add_argument("--augment-shadow-cameras", default="all",
                        help="'all' or comma-separated cameras that get shadows.")
    parser.add_argument("--checkpoint-every", type=int, default=0,
                        help="Also write checkpoints/step_N.pt every N steps (0 = final.pt only).")
    parser.add_argument("--vision-trainable-blocks", type=int, default=0,
                        help="Train the last N blocks of the DINOv2 backbone (a Piper test; 0 = frozen, as in §0).")
    parser.add_argument("--vision-lr-scale", type=float, default=0.1,
                        help="The opened blocks' learning rate as a multiple of --lr.")
    args = parser.parse_args()

    if args.n_episodes is not None or args.train_steps < 30000:
        results = (repo_root() / "results").resolve()
        for flag, path in (("--results-root", args.results_root), ("--out-dir", args.out_dir)):
            if path is None or path.resolve() == results or results in path.resolve().parents:
                parser.error(
                    f"a smoke run needs {flag} outside the repository's results/ "
                    "(it would overwrite a real run or report)"
                )

    spec = load_embodiment_spec(args.embodiment)

    if args.curriculum:
        curriculum = load_curriculum(args.curriculum)
        refs = curriculum.refs
        n_demos = args.n_demos or curriculum.stages[0].n_demos
    else:
        refs = resolve_tasks(args.tasks)
        n_demos = args.n_demos

    train_cfg = TrainConfig(
        steps=args.train_steps,
        batch_size=args.batch_size,
        accumulation_steps=args.accumulation_steps,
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
        checkpoint_every=args.checkpoint_every,
        vision_trainable_blocks=args.vision_trainable_blocks,
        vision_lr_scale=args.vision_lr_scale,
    )
    if args.no_eval:
        for ref in refs:
            print(f"\n[flowcl] === single task (no eval): {ref.task_key} ===", flush=True)
            trained = train_single_task_reference(
                ref, spec=spec, policy_config=args.policy, train_cfg=train_cfg, seed=args.seed,
                n_demos=n_demos, results_root=args.results_root, pretrained=not args.no_pretrained,
            )
            print(f"[flowcl] {ref.task_key}: checkpoint {trained.checkpoint}", flush=True)
            del trained
        return

    eval_path = args.eval_config or (
        repo_root() / "configs" / "eval" / "libero_eval.yaml"
    )
    eval_payload = OmegaConf.to_container(OmegaConf.load(eval_path), resolve=True)
    if args.n_episodes is not None:
        eval_payload["n_episodes"] = args.n_episodes

    run_gate0(
        refs,
        spec=spec,
        policy_config=args.policy,
        train_cfg=train_cfg,
        eval_cfg=eval_config_from_dict(eval_payload),
        seed=args.seed,
        n_demos=n_demos,
        bootstrap=eval_payload.get("bootstrap"),
        pretrained=not args.no_pretrained,
        out_dir=args.out_dir,
        results_root=args.results_root,
    )


if __name__ == "__main__":
    main()
