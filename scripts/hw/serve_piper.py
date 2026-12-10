"""Serve one Piper checkpoint to PiperStudio over HTTP (contract: docs/piper_deploy_spec.md §2).

    uv run python scripts/hw/serve_piper.py \
        --checkpoint results/piper_aug/single__piper__sausage_pot_lid__seed0/checkpoints/final.pt

The server listens on 127.0.0.1:8765 (PiperStudio itself is on 8000). Open
http://127.0.0.1:8765/ for the status page and /metadata for what the robot side reads.
Every request is logged to ``results/piper_serve/<run>__<checkpoint>/requests.jsonl``
unless ``--log-dir`` says otherwise.

The number of training demos comes from the run's ``config.yaml`` (``data.n_demos``),
two levels above the checkpoint; ``--n-demos`` overrides it. Pause any training on the
GPU first (``kill -STOP <pid>``), so inference latency stays steady.

Frames go through the recorder's video before the policy sees them, as training saw them
(runs/2026-11-06_piper_compression.md); ``--video-crf none`` gives it the frames as sent.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from flowcl.deploy.piper_server import (  # noqa: E402
    DEFAULT_PORT,
    VIDEO_CRF,
    PiperPolicyService,
    make_server,
    video_crf_arg,
)
from flowcl.utils.libero_paths import repo_root  # noqa: E402


def trained_n_demos(checkpoint: Path, task_key: str | None = None) -> int | None:
    """Training demos of ``task_key`` (default: the checkpoint's own task) in the run that wrote the
    checkpoint: ``data.n_demos`` of a single-task run, the stage's ``n_demos`` of a continual run, or
    None without a config (the registry's ``n_train`` is then used)."""
    import torch
    from omegaconf import OmegaConf

    config = checkpoint.resolve().parent.parent / "config.yaml"
    if not config.is_file():
        return None
    conf = OmegaConf.to_container(OmegaConf.load(config), resolve=True)
    if "curriculum" in conf:
        if task_key is None:
            task_key = torch.load(checkpoint, map_location="cpu", weights_only=False).get("task_key")
        stages = [t for t in conf["curriculum"]["tasks"] if t["task_key"] == task_key]
        return stages[0]["n_demos"] if stages else None
    return (conf.get("data") or {}).get("n_demos")


GPU_LOCK = Path("results") / "gpu_window" / "gpu.lock"


def take_gpu_lock(path: Path | None = None):
    """The exclusive GPU lock that GPU windows and smokes hold (scripts/lib_window.sh): serving on a GPU that trains
    risks Xid 8. Returns the open lock file (kept open while serving; the kernel releases it on exit), or exits with a
    message when a window or smoke holds it."""
    import fcntl

    path = path or repo_root() / GPU_LOCK
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, "w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        active = path.parent / "ACTIVE"
        detail = active.read_text().strip().replace("\n", ", ") if active.is_file() else "no ACTIVE file"
        handle.close()
        raise SystemExit(f"[serve_piper] the GPU is in use by a training window or smoke ({detail}); stop it first, "
                         "or pass --force to serve anyway (Xid 8 risk)")
    return handle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1",
                        help="0.0.0.0 to accept other machines; the default serves this PC only.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0, help="Noise for requests that send no seed.")
    parser.add_argument("--n-demos", type=int, default=None,
                        help="Training demos (cache episodes 0..n-1); default: the run's config.yaml.")
    parser.add_argument("--log-dir", type=Path, default=None)
    parser.add_argument("--video-crf", type=video_crf_arg, default=VIDEO_CRF,
                        help="Pass frames through the recorder's video at this crf, as training saw them, or 'none'.")
    parser.add_argument("--task", default=None,
                        help="Serve this registry task's instruction (with its start pose, envelope and held-out "
                             "list) instead of the checkpoint's own: Task 1 of a continual run, whose final stage "
                             "is another task. Its embodiment must be the checkpoint's.")
    parser.add_argument("--fixed-noise", type=int, default=None, metavar="SEED",
                        help="Sample every request with this one noise seed, ignoring the request's (a variant, "
                             "reported apart from zero-shot runs; default: per-request noise).")
    parser.add_argument("--force", action="store_true",
                        help="Serve even while a GPU window or smoke holds the GPU lock (logged; Xid 8 risk).")
    args = parser.parse_args()
    lock = None
    if args.force:
        print("[serve_piper] --force: the GPU lock is not taken", flush=True)
    elif args.device != "cpu":
        lock = take_gpu_lock()

    task_key = None if args.task is None else f"piper/{args.task}"
    n_demos = args.n_demos if args.n_demos is not None else trained_n_demos(args.checkpoint, task_key)
    run = args.checkpoint.resolve().parent.parent.name
    fixed = "" if args.fixed_noise is None else f"__fixednoise{args.fixed_noise}"
    served = "" if args.task is None else f"__task_{args.task}"
    log_dir = args.log_dir or repo_root() / "results" / "piper_serve" / f"{run}__{args.checkpoint.stem}{served}{fixed}"
    service = PiperPolicyService(args.checkpoint, device=args.device, n_demos=n_demos, seed=args.seed,
                                 log_path=log_dir / "requests.jsonl", video_crf=args.video_crf,
                                 fixed_noise_seed=args.fixed_noise, task=args.task)
    meta = service.metadata()
    print(f"[serve_piper] {meta['checkpoint']} (sha256 {meta['checkpoint_sha256'][:16]}…), "
          f"run {meta['run_id']}, {meta['n_demos_trained']} training demos", flush=True)
    print(f"[serve_piper] instruction: {meta['instruction']!r}", flush=True)
    if meta["task_override"]:
        print(f"[serve_piper] TASK OVERRIDE: serving {meta['task_override']['served_task']} from a checkpoint of "
              f"{meta['task_override']['checkpoint_task']}", flush=True)
    print(f"[serve_piper] start pose {meta['start_pose']}; held out "
          f"{[(h['dataset'], h['episode_index']) for h in meta['held_out']]}", flush=True)
    for r in meta["held_out_replaced"]:
        print(f"[serve_piper] ARM SCENE REPLACED: {r['replaced']['dataset']} #{r['replaced']['episode_index']} -> "
              f"{r['with']['dataset']} #{r['with']['episode_index']} ({r['decided']}): {r['reason']}", flush=True)
    print(f"[serve_piper] logging to {log_dir / 'requests.jsonl'}", flush=True)
    if args.fixed_noise is not None:
        print(f"[serve_piper] FIXED NOISE: every request sampled with seed {args.fixed_noise}", flush=True)
    server = make_server(service, args.host, args.port)
    print(f"[serve_piper] listening on http://{args.host}:{server.server_address[1]}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if lock is not None:
            lock.close()


if __name__ == "__main__":
    main()
