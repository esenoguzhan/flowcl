"""The weekend queue's scheduling and final-recipe rule (flowcl/experiments/piper_weekend.py), on a simulated
clock: the cutoff is never passed, timeouts are per attempt, and retries rerun only what failed."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from flowcl.experiments import piper_weekend as W

HOUR = 3600.0
TIMING = {"base": 0.57, "dino4": 0.75}
B = {"approach_mae": 0.027, "premature": 0.0, "release_premature": 0.0, "release_recall": 0.7, "departed_2s": 1.0}


def make(hours: float, fail: dict | None = None):
    clock = W.SimClock(0.0)
    lines: list[str] = []
    q = W.Queue(cutoff=hours * HOUR, clock=clock, runner=W.sim_runner(clock, fail or {}), log=lines.append)
    return q, clock, lines


def started(lines: list[str]) -> list[str]:
    return [line.split()[1] for line in lines if line.startswith("start ")]


def test_a_clean_weekend_runs_everything_once_in_order(tmp_path):
    q, clock, lines = make(65)
    report = W.weekend(q, TIMING, root=tmp_path, fillers=None, shortlist_job=None)
    jobs = started(lines)
    assert [j for j in jobs if j.startswith("train_")] == [
        "train_plus45", "train_plus30", "train_plus45_dino4", "train_plus45_shift8", "train_plus45_s1", "train_plus_all"]
    assert len(jobs) == len(set(jobs)) == 6 * 4 and not q.failed()
    assert clock.now() <= q.cutoff and report["choice"] == "b_recipe"


def test_nothing_starts_that_would_end_after_the_cutoff(tmp_path):
    q, clock, lines = make(6)
    W.weekend(q, TIMING, root=tmp_path, fillers=None, shortlist_job=None)
    assert "train_plus45" not in started(lines) and "train_plus30" in started(lines)
    assert clock.now() <= q.cutoff
    assert all(not rc or rc == [None] or rc[-1] in (0, None) for rc in q.results.values())


def test_a_timeout_is_per_attempt_and_never_past_the_cutoff():
    q, clock, _ = make(10)
    job = W.Job("train_x", [], 2 * HOUR, "train")
    assert q.timeout(job) == pytest.approx(1.25 * 2 * HOUR + W.TRAIN_OVERHEAD_S)
    clock.advance(9 * HOUR)
    assert q.timeout(job) == pytest.approx(HOUR)
    assert q.timeout(W.Job("check", [], 60, "check")) == pytest.approx(W.CHECK_TIMEOUT_S)


def test_a_failed_check_after_a_good_training_reruns_only_the_check_before_the_choice(tmp_path):
    q, _, lines = make(65, {"relight_plus45_dino4": {1}})
    seen = []
    W.weekend(q, TIMING, root=tmp_path, fillers=None, shortlist_job=None,
              choose=lambda: seen.append(started(lines)[:]) or W.choose_final({}, None))
    before_choice = seen[0]
    assert before_choice.count("relight_plus45_dino4") == 2 and before_choice.count("train_plus45_dino4") == 1
    assert not q.failed()


def test_a_failed_training_is_retried_and_cleared(tmp_path):
    q, _, lines = make(65, {"train_plus30": {1}})
    W.weekend(q, TIMING, root=tmp_path, fillers=None, shortlist_job=None)
    jobs = started(lines)
    assert jobs.count("train_plus30") == 2 and jobs.count("offline_plus30") == 1
    assert not q.failed()


def test_a_training_that_keeps_failing_is_reported(tmp_path):
    q, _, _ = make(65, {"train_plus45_shift8": {1, 2, 3}})
    W.weekend(q, TIMING, root=tmp_path, fillers=None, shortlist_job=None)
    assert q.failed() == ["train_plus45_shift8"]


def test_the_rule_prefers_the_simplest_of_near_ties_and_needs_every_check():
    good = dict(B, approach_mae=0.024)
    fields = {"plus45": dict(good, approach_mae=0.0250), "plus30": dict(good, approach_mae=0.0255),
              "plus45_dino4": dict(good, approach_mae=0.0240), "plus45_shift8": None}
    r = W.choose_final(fields, B)
    assert r["choice"] == "plus45" and r["steps"] == W.final_steps(45_000) == 50_300
    fields["plus45_dino4"]["approach_mae"] = 0.0200
    r = W.choose_final(fields, B)
    assert r["choice"] == "plus45_dino4" and "--vision-trainable-blocks" in r["flags"] and r["timing"] == "dino4"
    assert r["candidates"]["plus45_shift8"]["why_not"] == ["checks missing"]


@pytest.mark.parametrize("field,value", [("departed_2s", 0.8), ("premature", 0.1), ("release_premature", 0.1),
                                         ("release_recall", 0.55)])
def test_every_candidate_must_pass_every_guard_the_baseline_included(field, value):
    fields = {n: dict(B) for n in W.CANDIDATES}
    fields["plus45"][field] = value
    r = W.choose_final(fields, B)
    assert r["choice"] == "plus30" and r["candidates"]["plus45"]["why_not"]


def test_no_eligible_candidate_or_no_baseline_falls_back_to_b_recipe():
    bad = {n: dict(B, departed_2s=0.5) for n in W.CANDIDATES}
    for r in (W.choose_final(bad, B), W.choose_final({n: dict(B) for n in W.CANDIDATES}, None)):
        assert r["choice"] == "b_recipe" and r["flags"] == [] and r["steps"] == 46_700


def test_check_fields_reads_the_rule_inputs(tmp_path: Path):
    import json

    (tmp_path / "relight_check.json").write_text(json.dumps({"summary": {"front_maps_wrist": {
        "approach_mae": 0.03, "premature": 0.0, "release_premature": 0.1, "release_recall": 0.6}}}))
    assert W.check_fields(tmp_path) is None  # no start check yet
    (tmp_path / "start_check.json").write_text(json.dumps({"summary": {"demo_light": {"departed_2s": 1.0}}}))
    assert W.check_fields(tmp_path)["release_premature"] == 0.1


def test_train_jobs_carry_b_s_flags_and_the_recipe_s_own():
    job = W.train_job(W.RECIPES["plus45_dino4"], TIMING, Path("r"))
    assert "--vision-trainable-blocks" in job.argv and "--augment-shadow" in job.argv and job.kind == "train"
    assert job.argv[job.argv.index("--train-steps") + 1] == "45000"
    assert job.argv[job.argv.index("--n-demos") + 1] == "114"
    assert job.est_s == pytest.approx(45_000 * 0.75 + 300)


def touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x")


def test_a_relaunch_skips_what_is_on_disk_and_counts_it_done(tmp_path):
    run = W.RECIPES["plus45"].run_dir(tmp_path)
    for f in ("checkpoints/final.pt", "offline_check.json", "relight_check.json"):
        touch(run / f)
    touch(W.RECIPES["plus30"].run_dir(tmp_path) / "offline_check.json")  # no final.pt: does not count
    q, _, lines = make(65)
    W.weekend(q, TIMING, root=tmp_path, fillers=None, shortlist_job=None)
    jobs = started(lines)
    assert "train_plus45" not in jobs and "offline_plus45" not in jobs and "relight_plus45" not in jobs
    assert jobs.count("start_plus45") == 1
    assert jobs.count("train_plus30") == 1 and jobs.count("offline_plus30") == 1
    assert "done already train_plus45: " + str(run / "checkpoints" / "final.pt") in lines and not q.failed()


def test_train_and_check_jobs_point_at_the_same_run_directory(tmp_path):
    for n in W.HELD_OUT_RUNS:
        train = W.train_job(W.RECIPES[n], TIMING, tmp_path)
        assert train.run_dir == W.RECIPES[n].run_dir(tmp_path)
        assert train.argv[train.argv.index("--results-root") + 1] == str(train.run_dir.parent)
        assert {c.done_file.parent for c in W.check_jobs(n, W.RECIPES[n].run_dir(tmp_path))} == {train.run_dir}
    final = W.train_job(W.Recipe("plus_all", 46_700), TIMING, tmp_path, task=W.ALL_TASK, n_demos=W.ALL_DEMOS)
    assert final.run_dir == tmp_path / "plus_all" / f"single__piper__{W.ALL_TASK}__seed0"


def test_the_fillers_run_first_when_missing_and_not_when_present(tmp_path):
    fillers = (("B", tmp_path / "B"), ("b0", tmp_path / "b0"))
    q, _, lines = make(65)
    W.weekend(q, TIMING, root=tmp_path / "r1", fillers=fillers, shortlist_job=None)
    jobs = started(lines)
    assert jobs[:3] == ["relight_B", "relight_b0", "train_plus45"]
    assert next(line for line in lines if line.startswith("start relight_B")).endswith(
        f"--out {tmp_path / 'B' / W.B_RELIGHT}")
    touch(tmp_path / "B" / W.B_RELIGHT)
    q, _, lines = make(65)
    W.weekend(q, TIMING, root=tmp_path / "r2", fillers=fillers, shortlist_job=None)
    assert started(lines)[:2] == ["relight_b0", "train_plus45"] and not q.failed()


def test_the_default_fillers_put_b_first_and_match_the_rule_s_baseline():
    assert W.FILLERS[0] == ("B", W.B_RUN) and [n for n, _ in W.FILLERS] == ["B", "b0", "s3_mix"]


def test_the_shortlist_runs_after_the_choice_and_at_the_end(tmp_path):
    q, _, lines = make(65)
    W.weekend(q, TIMING, root=tmp_path, fillers=None)
    jobs = started(lines)
    choice = next(i for i, line in enumerate(lines) if line.startswith("final recipe"))
    assert started(lines[choice:])[:2] == ["shortlist", "train_plus_all"] and jobs[-1] == "shortlist_end"


def relight_json(path: Path, per_episode: dict[int, dict]) -> None:
    import json

    rows = [{"raw_episode_index": e, "clean": m, "front_maps": m, "front_maps_wrist": m} for e, m in per_episode.items()]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"summary": {}, "per_episode": rows}))


def test_the_shortlist_reads_every_run_and_flags_regressions_against_b(tmp_path):
    eps = sorted(set(W.FOCUS_APPROACH + W.FOCUS_RELEASE + W.B_PLACED))
    b = {e: {"approach_mae": 0.020, "release_recall": 0.8, "release_premature": 0.1, "opening_recall": 1.0} for e in eps}
    relight_json(tmp_path / "B" / W.B_RELIGHT, b)
    run = {e: dict(m) for e, m in b.items()}
    run[28]["approach_mae"] = 0.015                 # better on the focus scene
    run[16]["approach_mae"] = 0.0225                # 12.5 % worse on a placed scene
    run[34]["release_recall"] = 0.6                 # 0.2 under B
    relight_json(W.RECIPES["plus45"].run_dir(tmp_path / "r") / "relight_check.json", run)
    report = W.shortlist(tmp_path / "r", refs=(("B", tmp_path / "B"),))
    assert report["runs"]["plus45"][28]["approach_mae"] == 0.015 and report["runs"]["plus30"] is None
    md = W.shortlist_markdown(report)
    plus45 = [line for line in md.splitlines() if line.startswith("| plus45 |")]
    assert "0.015 (-25 %)" in plus45[0]
    assert plus45[1].endswith("| approach 16, release 34 |")
    assert all("missing" in line for line in md.splitlines() if line.startswith("| plus30 |"))
    assert [line for line in md.splitlines() if line.startswith("| B |")][1].endswith("| – |")


def test_choose_from_disk_reads_b_s_v2_and_the_candidates_checks(tmp_path):
    import json

    def checks(run: Path, relight: str, **kw) -> None:
        run.mkdir(parents=True, exist_ok=True)
        (run / relight).write_text(json.dumps({"summary": {"front_maps_wrist": {**B, **kw}}}))
        (run / "start_check.json").write_text(json.dumps({"summary": {"demo_light": {"departed_2s": 1.0}}}))

    checks(tmp_path / "B", W.B_RELIGHT)
    assert W.choose_from_disk(tmp_path / "r", tmp_path / "B")["reason"] == "no eligible candidate"
    checks(W.RECIPES["plus30"].run_dir(tmp_path / "r"), "relight_check.json", approach_mae=0.02)
    r = W.choose_from_disk(tmp_path / "r", tmp_path / "B")
    assert r["choice"] == "plus30" and r["candidates"]["plus45"]["why_not"] == ["checks missing"]
    assert W.choose_from_disk(tmp_path / "r", tmp_path / "nowhere")["reason"] == "B's checks missing"


def test_move_aside_keeps_every_failed_attempt(tmp_path):
    run = tmp_path / "single__x__seed0"
    assert W.move_aside(run) is None
    touch(run / "a")
    assert W.move_aside(run) == tmp_path / "single__x__seed0.failed1" and not run.exists()
    touch(run / "b")
    assert W.move_aside(run).name == "single__x__seed0.failed2"
    assert (tmp_path / "single__x__seed0.failed1" / "a").is_file()


def test_the_real_runner_moves_a_failed_run_aside_before_retrying(tmp_path):
    run = tmp_path / "res" / "single__x__seed0"
    touch(run / "checkpoints" / "step_15000.pt")
    lines: list[str] = []
    runner = W.subprocess_runner(tmp_path / "logs", python=sys.executable, log=lines.append)
    (tmp_path / "logs").mkdir()
    job = W.Job("train_x", ["-c", "pass"], 1.0, "train", run_dir=run)
    assert runner(job, 30.0) == 0
    assert (run.parent / "single__x__seed0.failed1" / "checkpoints" / "step_15000.pt").is_file()
    assert any(line.startswith("moved ") for line in lines)
    check = W.Job("relight_x", ["-c", "pass"], 1.0, "check", run_dir=run)
    run.mkdir()
    assert runner(check, 30.0) == 0 and run.is_dir()  # checks never move anything
