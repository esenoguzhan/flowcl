"""Grape -> carrot under GPM (Piper, 30 Nov 2026): the offline comparison after scripts/queue_piper_carrot.sh.

Descriptive only: no pass/fail on offline numbers; the arm decides. Three blocks, each per held-out raw episode in
physical units (joint rad, gripper mm) and with the relight measures under the weekend's condition
(``front_maps_wrist``):

* **grape retention:** the F1 grape model (shift8, the GPM run's stage 0) against GPM's stage 1 on new_grape's ten
  held-out scenes, plus the start check per light group;
* **carrot:** the carrot-only shift8 policy against GPM's stage 1 on carrot's ten held-out demos;
* **grape probe loss:** grape's flow loss on a fixed probe batch while carrot trains, from step 0 (not "retention").

Before any table it asserts that the runs were scored on the same raw episodes (grape: the F1 gate's ten; carrot:
every 11th from 5). A missing file is reported as missing.

    .venv/bin/python scripts/hw/piper_cl_summary.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

GPM_RUN = Path("results/piper_cl/piper_grape_carrot__gpm_projected_adam_e99__seed0")
SHIFT8_RUN = Path("results/piper_weekend/plus45_shift8/single__piper__new_grape_plus_trim2_ho10_336__seed0")
CARROT_RUN = Path("results/piper_carrot/shift8/single__piper__carrot_pot_trim2_ho10_336__seed0")
GRAPE_HELD = (3, 7, 16, 23, 28, 34, 64, 69, 70, 73)
CARROT_HELD = tuple(range(5, 114, 11))
CONDITION = "front_maps_wrist"


def load(path: Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return None


def offline(path: Path):
    d = load(path)
    if d is None:
        return None
    return d["held_out"]["summary"], {int(r["raw_episode_index"]): r for r in d["held_out"]["per_episode"]}


def relight(path: Path):
    d = load(path)
    if d is None:
        return None
    return d["summary"][CONDITION], {int(r["raw_episode_index"]): r[CONDITION] for r in d["per_episode"]}


def same_episodes(named: dict, expected: tuple[int, ...]) -> list[str]:
    """Problems: any loaded check whose held-out raw episodes are not ``expected``."""
    return [f"{name}: raw episodes {sorted(v[1])} != {sorted(expected)}"
            for name, v in named.items() if v is not None and sorted(v[1]) != sorted(expected)]


def fmt(v, nd=3) -> str:
    return "–" if v is None else f"{v:.{nd}f}"


def pair_table(title: str, names: tuple[str, str], off: tuple, rel: tuple, episodes: tuple[int, ...]) -> list[str]:
    a, b = names
    head = ["raw ep", f"joint rad {a}", b, f"gripper mm {a}", b, f"approach rad {a}", b, f"release recall {a}", b]
    lines = [f"**{title}**", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]

    def cell(src, ep, key, nd=3):
        return fmt(src[1].get(ep, {}).get(key), nd) if src is not None else "missing"

    for ep in episodes:
        row = [str(ep)]
        for key, nd, srcs in (("joint_mae_executed_rad", 4, off), ("gripper_mae_executed_mm", 1, off),
                              ("approach_mae", 4, rel), ("release_recall", 2, rel)):
            row += [cell(srcs[0], ep, key, nd), cell(srcs[1], ep, key, nd)]
        lines.append("| " + " | ".join(row) + " |")
    row = ["**all**"]
    for key, nd, srcs in (("joint_mae_executed_rad", 4, off), ("gripper_mae_executed_mm", 1, off),
                          ("approach_mae", 4, rel), ("release_recall", 2, rel)):
        row += [fmt(s[0].get(key), nd) if s is not None else "missing" for s in srcs]
    lines.append("| " + " | ".join(row) + " |")
    hold = [s[0].get("hold_last_command_mae_executed_rad") if s is not None else None for s in off]
    lines += ["", f"Holding the last command (offline, joint rad): {a} {fmt(hold[0], 4)}, {b} {fmt(hold[1], 4)}.", ""]
    return lines


def probe_lines(path: Path) -> list[str]:
    d = load(path)
    if d is None:
        return ["**Grape probe loss:** missing", ""]
    recs = d["records"]
    task = d["tasks"][0]
    first = recs[0]["losses"][task]
    marks = [r for r in recs if r["step"] in (0, 1000, 2000, 5000) or r["step"] % 10000 == 0] + [recs[-1]]
    seen, rows = set(), []
    for r in marks:
        if r["step"] not in seen:
            seen.add(r["step"])
            rows.append(f"| {r['step']} | {r['losses'][task]:.4f} | {r['losses'][task] / first:.2f} |")
    return [f"**Grape probe loss** ({task}, fixed batch of {d['batch_size']}, every {d['probe_every']} steps of carrot)",
            "", "| carrot step | loss | / step 0 |", "|---|---|---|", *rows, ""]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gpm-run", type=Path, default=GPM_RUN)
    p.add_argument("--shift8-run", type=Path, default=SHIFT8_RUN)
    p.add_argument("--carrot-run", type=Path, default=CARROT_RUN)
    p.add_argument("--out", type=Path, default=None, help="default: summary.md in the GPM run directory")
    args = p.parse_args()
    g, s8, c = args.gpm_run, args.shift8_run, args.carrot_run

    grape_off = (offline(s8 / "offline_check.json"), offline(g / "offline_check_grape.json"))
    grape_rel = (relight(s8 / "relight_check.json"), relight(g / "relight_check_grape.json"))
    carrot_off = (offline(c / "offline_check.json"), offline(g / "offline_check_carrot.json"))
    carrot_rel = (relight(c / "relight_check.json"), relight(g / "relight_check_carrot.json"))
    problems = same_episodes({"shift8 offline": grape_off[0], "GPM offline (grape)": grape_off[1],
                              "shift8 relight": grape_rel[0], "GPM relight (grape)": grape_rel[1]}, GRAPE_HELD)
    problems += same_episodes({"carrot offline": carrot_off[0], "GPM offline (carrot)": carrot_off[1],
                               "carrot relight": carrot_rel[0], "GPM relight (carrot)": carrot_rel[1]}, CARROT_HELD)
    if problems:
        raise SystemExit("the runs were not scored on the same episodes:\n  " + "\n  ".join(problems))

    lines = ["# Grape -> carrot under GPM (e99): offline comparison", "",
             f"GPM run `{g}`; grape model (its stage 0) `{s8}`; carrot alone `{c}`. Relight condition `{CONDITION}`. "
             "Descriptive: the arm decides.", ""]
    lines += pair_table("Grape retention: new_grape's 10 held-out scenes (shift8 = before carrot; GPM = after)",
                        ("shift8", "GPM"), grape_off, grape_rel, GRAPE_HELD)
    starts = (load(s8 / "start_check.json"), load(g / "start_check_grape.json"))
    lines += ["**Grape start check** (departed within 2 s, share of seeds; refused)", "",
              "| light | shift8 | GPM |", "|---|---|---|"]
    for group in ("sun", "transition", "demo_light"):
        cells = []
        for s in starts:
            r = (s or {}).get("summary", {}).get(group)
            cells.append("missing" if r is None else f"{fmt(r['departed_2s'], 2)} (refused {fmt(r['refused'], 2)})")
        lines.append(f"| {group} | {cells[0]} | {cells[1]} |")
    if starts[1] is not None:
        lines += ["", f"GPM start check served `{starts[1].get('task')}` with instruction "
                      f"\"{starts[1].get('instruction')}\" (override {starts[1].get('task_override')})."]
    lines.append("")
    lines += pair_table("Carrot: 10 held-out demos (carrot alone vs GPM after carrot)", ("alone", "GPM"),
                        carrot_off, carrot_rel, CARROT_HELD)
    lines += probe_lines(g / "train" / "stage1_probes.json")
    out = args.out or g / "summary.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"[piper_cl_summary] wrote {out}")


if __name__ == "__main__":
    main()
