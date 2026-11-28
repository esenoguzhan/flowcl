"""The weekend's final-recipe rule (fixed on 27 Nov 2026, before any result), applied to the checks on disk.

Candidates are runs 1-4 of the weekend queue (plus45, plus30, plus45_dino4, plus45_shift8), each judged against B's
own checks (b3_mix, relight rerun with the release measures). Eligible if all hold: demo-light departure within
2 s >= 0.9; premature opening <= B's + 0.05; carry-time opening <= B's + 0.05; release recall >= B's - 0.1 (the
release measures count an opening within 1 s of the recorded release as on time; scripts/hw/piper_relight_check.py).
Among the eligible the lowest relit approach MAE wins; those within 5 % of it are ranked plus45, plus30,
plus45_shift8, plus45_dino4 (simplest first). A run with missing checks is not eligible; with none eligible, or B's
checks missing, B's recipe on the 128 demos at B's passes. The rule itself is flowcl.experiments.piper_weekend.choose_final; the
queue applies it before the final fit and writes results/piper_weekend/final_choice.json.

    .venv/bin/python scripts/hw/piper_choose_final.py [--root results/piper_weekend] [--out FILE]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from flowcl.experiments import piper_weekend as W  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=W.ROOT, help="the weekend's runs")
    p.add_argument("--b-run", type=Path, default=W.B_RUN, help="B's run directory (its relight_check_v2.json)")
    p.add_argument("--out", type=Path, default=None, help="also write the report here (default: print only)")
    args = p.parse_args()

    report = W.choose_from_disk(args.root, args.b_run)
    for name, c in report["candidates"].items():
        print(f"[choose_final] {name:14s} " + ("eligible" if not c["why_not"] else "; ".join(c["why_not"])), flush=True)
    print(f"[choose_final] choice {report['choice']} at {report['steps']} steps ({report['reason']})", flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1) + "\n")
        print(f"[choose_final] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
