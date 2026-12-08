"""Where a continual run's stage checkpoints are, through its resume chain.

A run resumed at stage K (run_continual --resume-run) imports its source's records, not its checkpoint files, so its own
directory holds stage{K}.pt and later only; earlier ones stay in the source, possibly several links back. This follows
resume.json links (flowcl.experiments.sequence_report.resume_chain) to the directory that owns each stage.

    piper_stage_checkpoint.py path RUN K        # the owner's checkpoints/stageK.pt; exit 1 if it does not exist
    piper_stage_checkpoint.py available RUN N   # "K OWNER_DIR" for each K < N whose checkpoint exists, highest first
    piper_stage_checkpoint.py init-sha RUN      # sha256 of the checkpoint adopted as stage 0 (--init-stage0-checkpoint),
                                                # from stage 0's owner's train/stage0_record.json; exit 1 if none

A resumed run's config.yaml does not keep init_checkpoint, so the stage-0 record is where it is read.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from flowcl.experiments.sequence_report import resume_chain  # noqa: E402


def owner(run: Path, k: int) -> Path:
    owners, _ = resume_chain(run, k + 1)
    return owners[k]


def stage_path(run: Path, k: int) -> Path:
    return owner(run, k) / "checkpoints" / f"stage{k}.pt"


def available(run: Path, n: int) -> list[tuple[int, Path]]:
    owners, _ = resume_chain(run, n)
    return [(k, owners[k]) for k in range(n - 1, -1, -1) if (owners[k] / "checkpoints" / f"stage{k}.pt").is_file()]


def init_sha(run: Path) -> str | None:
    record = owner(run, 0) / "train" / "stage0_record.json"
    if not record.is_file():
        return None
    init = json.loads(record.read_text()).get("init_checkpoint") or {}
    return init.get("sha256")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("path"); a.add_argument("run", type=Path); a.add_argument("k", type=int)
    b = sub.add_parser("available"); b.add_argument("run", type=Path); b.add_argument("n", type=int)
    c = sub.add_parser("init-sha"); c.add_argument("run", type=Path)
    args = p.parse_args()
    if not args.run.is_dir():
        print(f"no run directory {args.run}", file=sys.stderr); sys.exit(1)
    if args.cmd == "path":
        path = stage_path(args.run, args.k)
        if not path.is_file():
            print(f"{args.run}: no stage{args.k}.pt (owner {path.parent.parent})", file=sys.stderr); sys.exit(1)
        print(path)
    elif args.cmd == "available":
        for k, own in available(args.run, args.n):
            print(k, own)
    else:
        sha = init_sha(args.run)
        if not sha:
            print(f"{args.run}: stage 0 was not adopted from a checkpoint, or its record is missing", file=sys.stderr)
            sys.exit(1)
        print(sha)


if __name__ == "__main__":
    main()
