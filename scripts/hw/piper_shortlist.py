"""The Sunday shortlist of the weekend queue: per held-out scene and run, the relight check against B.

Rows: B, b0 and s3_mix (their relight rerun with the release measures, relight_check_v2.json), then runs 1-5 of
results/piper_weekend/ (relight_check.json); a run not yet checked shows as missing. Two tables: the scenes B
missed on the arm on 27 Nov (28: approach MAE, with its change against B; 70, 69, 64: release recall and carry-time
opening), and the four scenes B placed (3, 16, 34, 64), with a flag where a run's approach MAE is more than 10 %
over B's or its release recall more than 0.10 under it. Offline only: which policies go on the arm on Monday is
decided from this by hand, and Monday's paired trials against B are the placement test.

    .venv/bin/python scripts/hw/piper_shortlist.py [--root results/piper_weekend] [--condition front_maps_wrist]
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
    p.add_argument("--condition", default="front_maps_wrist", choices=("clean", "front_maps", "front_maps_wrist"))
    p.add_argument("--out", type=Path, default=None, help="default: <root>/shortlist.md and shortlist.json")
    args = p.parse_args()

    report = W.shortlist(args.root, args.condition)
    md = W.shortlist_markdown(report)
    out = args.out or args.root / "shortlist.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md)
    out.with_suffix(".json").write_text(json.dumps(report, indent=1) + "\n")
    print(md, flush=True)
    print(f"[shortlist] wrote {out} and {out.with_suffix('.json')}", flush=True)


if __name__ == "__main__":
    main()
