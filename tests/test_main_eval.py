"""E3's readings (flowcl/experiments/main_eval.py) on synthetic runs: the cell-mean bootstrap, the labels, validity,
missing seeds, the reverse noninferiority, and that nothing opens early or leaks a success rate."""

from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pytest

from flowcl.analysis.metrics import Estimate
from flowcl.analysis.rollout_bootstrap import (RunRollouts, cells_bootstrap, paired_cells_bootstrap,
                                               paired_rollout_bootstrap, rollout_bootstrap)
from flowcl.experiments import main_eval as me
from flowcl.utils.run import file_sha256

N, EPISODES = 8, 50
KEYS = [f"suite/task{j}" for j in range(N)]
RULE = me.load_rule()
BOOT = {"n_resamples": 400, "seed": 0}
BEFORE, FREEZE = dt.date(2026, 12, 28), dt.date(2027, 1, 25)


def successes(rate: float, j: int) -> list[bool]:
    """``rate`` of 50 episodes, the same episodes failing first in every run (as paired rollouts tend to)."""
    order = np.random.default_rng(j).permutation(EPISODES)
    return [bool(x) for x in order < round(rate * EPISODES)]


def seeds_of(ns: str, j: int, n: int = EPISODES) -> list[int]:
    return [hash((ns, j, e)) % 10**9 for e in range(n)]


def payload(ns: str, final: float, learned: float) -> dict:
    """R[j][j] = learned, every later cell = final (the last task's final cell is its learned one)."""
    stages = [{"stage": i, "evaluation": {"tasks": [
        {"task_key": KEYS[j], "successes": successes(learned if i == j else final, j), "seeds": seeds_of(ns, j)}
        for j in range(i + 1)]}} for i in range(N)]
    return {"task_keys": KEYS, "stages": stages, "seed_namespace_run_id": ns}


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def config(run, steps=30000):
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.yaml").write_text(f"train:\n  steps: {steps}\n  batch_size: 64\n  lr: 0.0001\n  amp: true\n")
    (run / "git_sha").write_text("abc\n")


RATES = {"seq_ft": (0.0, 0.9), "plain": (0.4, 0.9), "flat999": (0.8, 0.86), "adaptive": (0.8, 0.8), "flat99": (0.7, 0.9),
         "replay": (0.8, 0.9), "adaptive_f07": (0.6, 0.9)}


@pytest.fixture
def tree(tmp_path, monkeypatch):
    """Every E3 run of the rule, finished and valid. seq_ft's own checks are tested apart."""
    def live(run, reference=None):                      # the real checks need checkpoints: git_sha stands for them
        return ["clean_git_sha: failed"] if (run / "git_sha").read_text().strip().endswith("-dirty") else []

    monkeypatch.setattr(me, "structural_checks", live)
    for s in RULE["seeds"]:
        ns = me.namespace(RULE, s)
        for role in RULE["arms"]:                       # seq_ft first: the reports record its hash
            d = me.run_dirs(RULE, tmp_path, role, s)
            for key in ("four", "eight"):
                config(d[key])
                write(d[key] / "result.json", payload(ns, *RATES[role]))
            if role != "seq_ft":
                ref = me.run_dirs(RULE, tmp_path, "seq_ft", s)
                for rep, key in (("report4", "four"), ("report8", "eight")):
                    write(d[rep], {"method_run_id": d[key].name, "provenance_required": ["clean_git_sha"],
                                   "provenance_checks": {"clean_git_sha": {"passed": True}},
                                   "threshold_block": {"reference_run_id": ref[key].name, "reference_result_sha256":
                                                       file_sha256(ref[key] / "result.json")}})
        joint = me.run_dirs(RULE, tmp_path, me.JOINT, s)["eight"]
        config(joint, RULE["production"]["joint_steps"])
        write(joint / "eval.json", {"seed_namespace_run_id": ns, "tasks": [
            {"task_key": KEYS[j], "successes": successes(0.9, j), "seeds": seeds_of(ns, j)} for j in range(N)]})
        write(joint / "reference.json", {})
    return tmp_path


def rollouts(ns="ns", final=0.6, learned=0.9, label="a"):
    return RunRollouts.from_payload(payload(ns, final, learned), label=label)


# ---- the cell-mean bootstrap --------------------------------------------------------------------------------------


def test_acc_over_cells_is_the_existing_acc_exactly():
    a, b = rollouts(), rollouts(final=0.3, label="b")
    acc = me.metric_cells(RULE, "ACC")
    assert cells_bootstrap(a, acc, n_bootstrap=300) == rollout_bootstrap(a, ("ACC",), n_bootstrap=300)["ACC"]
    assert paired_cells_bootstrap(a, b, acc, n_bootstrap=300) == paired_rollout_bootstrap(a, b, ("ACC",), 300)["ACC"]


def test_plasticity_is_the_mean_diagonal_of_t5_to_t8_and_ignores_other_cells():
    cells = me.metric_cells(RULE, "plasticity")
    assert cells == [(4, 4), (5, 5), (6, 6), (7, 7)]
    a, b = rollouts(final=0.1, learned=0.9), rollouts(final=0.8, learned=0.7, label="b")
    assert cells_bootstrap(a, cells, 300).value == pytest.approx(0.9)
    d = paired_cells_bootstrap(a, b, cells, 300)
    assert d.value == pytest.approx(0.2) and d.n == 200 and 0 < d.low < 0.2 < d.high
    for i, j in [(7, 0), (3, 3)]:
        a.cells[(i, j)][:] = 1 - a.cells[(i, j)]
    assert paired_cells_bootstrap(a, b, cells, 300) == d


def test_cells_need_the_same_namespace_seeds_and_cells():
    a = rollouts()
    with pytest.raises(ValueError, match="namespaces"):
        paired_cells_bootstrap(a, rollouts(ns="other"), [(7, 0)])
    b = rollouts(label="b")
    b.seeds[(7, 0)] = tuple(reversed(b.seeds[(7, 0)]))
    with pytest.raises(ValueError, match="different"):
        paired_cells_bootstrap(a, b, [(7, 0)])
    del a.cells[(5, 5)]
    with pytest.raises(ValueError, match="not evaluated"):
        cells_bootstrap(a, [(5, 5)])


# ---- labels --------------------------------------------------------------------------------------------------------


def est(value, half):
    return Estimate(value, value - half, value + half, 400)


@pytest.mark.parametrize("values, label, noninferior", [
    ([(0.2, 0.3), (0.2, 0.1), (0.2, 0.1)], "higher_replicated", True),      # seed 0's interval does not matter
    ([(0.2, 0.1), (0.2, 0.1), (0.05, 0.1)], "higher_direction", True),
    ([(-0.01, 0.1), (0.2, 0.1), (0.2, 0.1)], "not_shown", True),            # seed 0's sign does
    ([(0.0, 0.1), (0.2, 0.1), (0.2, 0.1)], "not_shown", True),
    ([(-0.2, 0.1), (-0.05, 0.04), (-0.05, 0.04)], "lower_replicated", True),  # a real loss within the margin: both
    ([(-0.2, 0.1), (-0.2, 0.1), (-0.2, 0.1)], "lower_replicated", False),
    ([(-0.1, 0.2), (-0.01, 0.02), (-0.02, 0.1)], "lower_direction", False),   # one replication seed beyond the margin
    ([(0.1, 0.1), (0.0, 0.1), (0.0, 0.1)], "not_shown", False),             # a bound exactly at the margin is not above
])
def test_labels(values, label, noninferior):
    out = me.label_difference(RULE, {s: est(*v) for s, v in enumerate(values)})
    assert out == {"label": label, "noninferior": noninferior}


def test_a_missing_seed_is_incomplete_and_only_a_missing_replication_seed_blocks_the_flag():
    full = {s: est(0.2, 0.1) for s in (0, 1, 2)}
    assert me.label_difference(RULE, {**full, 0: None}) == {"label": "incomplete", "noninferior": True}
    assert me.label_difference(RULE, {**full, 2: None}) == {"label": "incomplete", "noninferior": None}


# ---- the whole evaluation -----------------------------------------------------------------------------------------


def test_evaluate_reads_every_comparison(tree):
    out = me.evaluate(RULE, tree, today=BEFORE, bootstrap=BOOT)
    c = out["comparisons"]
    assert c["primary"]["label"] == "higher_replicated"
    acc = {r: (7 * f + learned) / 8 for r, (f, learned) in RATES.items()}
    assert c["primary"]["per_seed"]["1"]["value"] == pytest.approx(acc["flat999"] - acc["plain"], abs=0.01)
    assert c["price"]["per_seed"]["2"]["value"] == pytest.approx(0.86 - 0.9) and c["price"]["label"].startswith("lower")
    assert c["price"]["noninferior"] is True and "reverse_noninferior" not in c["price"]
    assert c["schedule"]["reverse_noninferior"] is True          # flat 0.999 is within 10 pp of adaptive
    pairs = {(d["metric"], d["a"], d["b"]) for d in out["descriptive"]}
    assert ("plasticity", "flat999", "plain") in pairs and ("ACC", "joint", "flat999") in pairs
    assert "plasticity" not in out["per_run"]["joint"]["0"] and "NBT" in out["per_run"]["plain"]["0"]
    assert out["rule_sha256"] == file_sha256(me.rule_path()) and len(out["per_run"]["plain"]["0"]["final"]) == N


def test_an_invalid_seed_is_left_out_not_filled_in(tree):
    path = me.run_dirs(RULE, tree, "flat999", 2)["report8"]
    report = json.loads(path.read_text())
    report["provenance_checks"]["clean_git_sha"]["passed"] = False
    path.write_text(json.dumps(report))
    with pytest.raises(me.Sealed, match="cannot be repaired once the results are open: flat999 seed 2"):
        me.evaluate(RULE, tree, today=BEFORE, bootstrap=BOOT)
    assert not me.opened_path(tree).exists()
    out = me.evaluate(RULE, tree, today=BEFORE, bootstrap=BOOT, accept_invalid=True)
    assert out["structure"]["flat999"]["2"] == {"state": "invalid", "problems": ["report8: clean_git_sha: failed"]}
    primary = out["comparisons"]["primary"]
    assert primary["label"] == "incomplete" and primary["per_seed"]["2"] is None and primary["per_seed"]["1"] is not None
    assert primary["noninferior"] is None and "2" not in out["per_run"]["flat999"]


def test_results_stay_closed_until_every_run_is_finished_or_the_freeze(tree):
    import shutil

    shutil.rmtree(me.run_dirs(RULE, tree, "adaptive_f07", 1)["eight"])
    with pytest.raises(me.Sealed, match="adaptive_f07 seed 1"):
        me.evaluate(RULE, tree, today=BEFORE, bootstrap=BOOT)
    assert not me.opened_path(tree).exists()
    with pytest.raises(ValueError, match="may not be closed"):
        me.close_arm(RULE, tree, "plain")
    record = me.close_arm(RULE, tree, "adaptive_f07")
    assert record["method"] == "gpm_ne70" and record["states"] == {"0": "valid", "1": "unfinished", "2": "valid"}
    assert me.close_arm(RULE, tree, "adaptive_f07") == record                   # closing twice changes nothing
    out = me.evaluate(RULE, tree, today=BEFORE, bootstrap=BOOT)
    assert list(out["closed_early"]) == ["adaptive_f07"]
    assert sorted(out["per_run"]["adaptive_f07"]) == ["0", "2"]                 # the seeds it has stay
    assert out["comparisons"]["primary"]["label"] == "higher_replicated"
    opened = json.loads(me.opened_path(tree).read_text())
    assert opened["closed"] == {"adaptive_f07": record} and opened["rule_sha256"] == out["rule_sha256"]
    with pytest.raises(ValueError, match="already open"):
        me.close_arm(RULE, tree, "adaptive_f07")


def test_at_the_freeze_the_results_open_with_what_is_there(tree):
    import shutil

    shutil.rmtree(me.run_dirs(RULE, tree, "plain", 1)["eight"])
    out = me.evaluate(RULE, tree, today=FREEZE, bootstrap=BOOT)
    assert out["comparisons"]["primary"]["label"] == "incomplete"
    assert out["comparisons"]["price"]["label"].startswith("lower")


def test_a_run_changed_after_its_report_is_caught_at_opening(tree):
    (me.run_dirs(RULE, tree, "flat999", 1)["eight"] / "git_sha").write_text("abc-dirty")
    assert me.structure(RULE, tree, "flat999", 1)["state"] == "valid"           # the saved report still says so
    assert me.structure(RULE, tree, "flat999", 1, recheck=True) == {
        "state": "invalid", "problems": ["eight now: clean_git_sha: failed"]}
    with pytest.raises(me.Sealed, match="flat999 seed 1"):
        me.evaluate(RULE, tree, today=BEFORE, bootstrap=BOOT)


def test_damaged_runs_are_invalid_and_the_rest_is_still_read(tree):
    (me.run_dirs(RULE, tree, me.JOINT, 0)["eight"] / "git_sha").unlink()
    me.run_dirs(RULE, tree, "replay", 0)["report8"].write_text('{"success_rate": 0.123, broken')
    (me.run_dirs(RULE, tree, "flat99", 1)["eight"] / "result.json").write_text('{"successes": [0.456')
    (me.run_dirs(RULE, tree, "adaptive", 2)["four"] / "config.yaml").unlink()
    table = me.status(RULE, tree)
    assert table["joint"][0] == {"state": "invalid", "problems": ["cannot be read: FileNotFoundError (git_sha)"]}
    assert table["replay"][0] == {"state": "invalid", "problems": ["cannot be read: JSONDecodeError"]}
    assert table["flat99"][1]["state"] == "invalid" and table["adaptive"][2]["state"] == "invalid"
    assert not any(x in json.dumps(table) for x in ("0.123", "0.456"))
    out = me.evaluate(RULE, tree, today=BEFORE, bootstrap=BOOT, accept_invalid=True)
    assert out["comparisons"]["primary"]["label"] == "higher_replicated"        # not touched by any of them
    assert out["comparisons"]["schedule"]["label"] == "incomplete"
    joint = [d for d in out["descriptive"] if d["a"] == "joint" and d["b"] == "plain"][0]
    assert joint["per_seed"]["0"] is None and joint["per_seed"]["1"] is not None


def test_a_missing_reference_result_makes_its_seed_unfinished_not_a_crash(tree):
    (me.run_dirs(RULE, tree, "seq_ft", 0)["eight"] / "result.json").unlink()
    table = me.status(RULE, tree)
    assert table["seq_ft"][0]["state"] == "unfinished" and table["plain"][0]["state"] == "invalid"
    assert table["plain"][1]["state"] == "valid"


def test_rollouts_that_do_not_pair_drop_that_difference_only(tree):
    d = me.run_dirs(RULE, tree, "flat999", 1)["eight"]
    data = json.loads((d / "result.json").read_text())
    for stage in data["stages"]:
        for t in stage["evaluation"]["tasks"]:
            t["seeds"] = [x + 1 for x in t["seeds"]]
    write(d / "result.json", data)
    out = me.evaluate(RULE, tree, today=BEFORE, bootstrap=BOOT)
    assert out["comparisons"]["primary"]["per_seed"]["1"] is None and out["comparisons"]["primary"]["label"] == "incomplete"
    assert "ACC flat999 - plain, seed 1: the rollouts do not pair" in out["unpaired"]
    assert all(v is not None for p in out["descriptive"] if (p["a"], p["b"]) == ("adaptive", "plain")
               for v in p["per_seed"].values())


# ---- structure, and no leaks --------------------------------------------------------------------------------------


def test_status_finds_each_structural_problem_and_prints_no_rate(tree):
    assert {r["state"] for row in me.status(RULE, tree).values() for r in row.values()} == {"valid"}
    d = me.run_dirs(RULE, tree, "replay", 0)
    broken = payload(me.namespace(RULE, 0), 0.8, 0.9)
    broken["stages"][7]["evaluation"]["tasks"][3]["successes"].pop()
    broken["stages"][7]["evaluation"]["tasks"][3]["seeds"].pop()
    write(d["eight"] / "result.json", broken)
    write(me.run_dirs(RULE, tree, "plain", 1)["eight"] / "result.json", payload("elsewhere", 0.4, 0.9))
    config(me.run_dirs(RULE, tree, "flat99", 2)["eight"], steps=200)
    me.run_dirs(RULE, tree, "adaptive", 0)["report8"].unlink()
    write(me.run_dirs(RULE, tree, "seq_ft", 2)["eight"] / "result.json", payload(me.namespace(RULE, 2), 0.02, 0.9))
    table = me.status(RULE, tree)
    assert "cells without 50 distinct rollouts, first (7, 3)" in " ".join(table["replay"][0]["problems"])
    assert "namespace elsewhere" in " ".join(table["plain"][1]["problems"])
    assert "steps is 200, not 30000" in " ".join(table["flat99"][2]["problems"])
    assert table["adaptive"][0] == {"state": "unfinished", "problems": ["report8 not written"]}
    assert "its reference run has changed since" in " ".join(table["flat999"][2]["problems"])
    assert table["flat999"][0]["state"] == "valid"
    text = me.format_status(table)
    assert "%" not in text and not any(f"{r}" in text for pair in RATES.values() for r in pair if 0 < r < 1)
    assert not {"successes", "success_rate"} & set(json.dumps(table).replace('"', " ").split())


def test_joint_structure(tree):
    run = me.run_dirs(RULE, tree, me.JOINT, 0)["eight"]
    (run / "git_sha").write_text("abc-dirty")
    assert me.structure(RULE, tree, me.JOINT, 0)["problems"] == ["joint: uncommitted code"]
    (run / "reference.json").unlink()
    assert me.structure(RULE, tree, me.JOINT, 0)["state"] == "unfinished"


def test_the_reference_is_checked_like_a_report_but_for_t1_pairing(monkeypatch):
    from flowcl.experiments import sequence_report as sr

    checks = {"clean_git_sha": {"passed": True}, "t1_pairing": None, "memory_chained": sr.not_applicable("no memory")}
    monkeypatch.setattr(sr, "load_run", lambda run: run)
    monkeypatch.setattr(sr, "provenance_checks", lambda a, b: dict(checks))
    monkeypatch.setattr(sr, "required_provenance", lambda view: list(checks))
    assert me.structural_checks("run") == []
    checks["clean_git_sha"] = {"passed": False}
    assert me.structural_checks("run") == ["clean_git_sha: failed"]
    assert me.structural_checks("run", "reference") == ["clean_git_sha: failed", "t1_pairing: absent"]
