"""E3's readings (configs/analysis/main_eval.yaml; flowcl/experiments/main_eval.py).

    .venv/bin/python scripts/main_eval.py status      # which runs are finished and valid; prints no success rate
    .venv/bin/python scripts/main_eval.py close adaptive_f07    # leave the optional arm unfinished, on the record
    .venv/bin/python scripts/main_eval.py evaluate    # open the results; refused until every run is finished or the freeze.
                                                      # The queue trains nothing after this
"""

from __future__ import annotations

import argparse
import json

from flowcl.experiments import main_eval as me


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="Finished and structurally valid runs, without any success rate.")
    ev = sub.add_parser("evaluate", help="Open the results and write the readings.")
    ev.add_argument("--accept-invalid", action="store_true",
                    help="Open although a run is invalid (on the record); its comparisons are then incomplete for good.")
    cl = sub.add_parser("close", help="Close an optional arm unfinished, before opening; the queue then skips it.")
    cl.add_argument("arm")
    args = parser.parse_args()
    rule = me.load_rule()
    if args.command == "status":
        print(me.format_status(me.status(rule)))
        print("(from the saved reports; `evaluate` repeats the checks on the files)")
        for arm, record in me.closed_arms(me.results_root(rule)).items():
            print(f"{arm}: closed on the record {record['closed_at']}; not trained any further")
        return
    if args.command == "close":
        try:
            print(f"{args.arm} closed: {me.close_arm(rule, None, args.arm)}")
        except ValueError as err:
            raise SystemExit(f"NOT CLOSED: {err}") from None
        return
    try:
        report = me.evaluate(rule, accept_invalid=args.accept_invalid)
    except me.Sealed as err:
        raise SystemExit(f"CLOSED: {err}") from None
    out = me.results_root(rule) / rule["out"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    for name, c in report["comparisons"].items():
        seeds = ", ".join(f"seed {s} " + ("-" if e is None else f"{100 * e['value']:+.1f} [{100 * e['low']:+.1f}, "
                                          f"{100 * e['high']:+.1f}]") for s, e in c["per_seed"].items())
        reverse = f", reverse noninferior {c['reverse_noninferior']}" if "reverse_noninferior" in c else ""
        print(f"{name}: {c['metric']} {c['a']} - {c['b']} (pp): {seeds} -> {c['label']}, "
              f"noninferior {c['noninferior']}{reverse}")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
