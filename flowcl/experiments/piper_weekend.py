"""The Piper weekend queue of 27-30 Nov 2026 (``scripts/queue_piper_weekend.py``): new_grape with the 27 Nov
targeted demos, and the levers tested before the arm session of Mon 30 Nov 13:00.

Runs, in order (seed 0 unless named; every one B's recipe: both trims, daylight 0.3, shadows 0.5 mix, AMP):
``plus45`` (the new demos, 45k steps), ``plus30`` (30k, B's steps), ``plus45_dino4`` (+ the last 4 DINOv2 blocks
at lr x 0.1), ``plus45_shift8`` (+ 8 px random shift), ``plus45_s1`` (seed 1), then ``plus_all``: the recipe
:func:`choose_final` picks, trained on everything (128 demos) for real use. Each held-out run gets the offline,
relight (with release) and start checks.

Scheduling: a job starts only if its estimate ends by the cutoff, and runs under its own timeout (training:
1.25 x the estimate + 10 min; check: 30 min), never past the cutoff. Before the choice, failed checks of runs 1-4
are rerun and failed trainings of runs 1-4 retried if they and the final fit still fit; after it, a last pass
retries what is left. A failed check after a good training reruns only that check. A retried training first
moves the failed attempt's run directory aside (gate0 will not reuse one). A relaunched queue (after a reboot or
a logout) counts as done every training with a final.pt and every check with its JSON. The queue starts with the
fillers whose files are missing (B's, b0's and s3_mix's relight with the release measures, an opening within
1 s of the recorded release counting as on time; B's is the rule's baseline), and writes the Sunday shortlist
(:func:`shortlist`) after the choice and again at the end. ``Clock`` and ``Runner`` are injectable, so the dry run
and the tests use a simulated clock and failures.
"""

from __future__ import annotations

import dataclasses
import json
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

ROOT = Path("results/piper_weekend")
MAPS = "datasets/piper/shadow_maps/table2_train.npz"
B_FLAGS = ("--augment-daylight", "0.3", "--augment-shadow", "0.5", "--augment-shadow-maps", MAPS,
           "--augment-shadow-map-share", "0.5")
HO_TASK, ALL_TASK = "new_grape_plus_trim2_ho10_336", "new_grape_plus_trim2_336"
HO_DEMOS, ALL_DEMOS = 114, 128
HO_SAMPLES, ALL_SAMPLES, B_SAMPLES = 28_710, 32_108, 20_614  # trimmed training samples (B: b3_mix's log)
B_RUN = Path("results/piper_shadow/b3_mix/single__piper__new_grape_trim2_ho10_336__seed0")
B_RELIGHT = "relight_check_v2.json"  # a relight rerun with the release measures (27-28 Nov), next to the old one
# The fillers: B (the rule's baseline), b0 (both trims, no shadows) and s3_mix (start trim + shadows), the three
# recipes on the arm on 27 Nov, rechecked with the release measures; b0 and s3_mix are references only.
FILLERS = (("B", B_RUN),
           ("b0", Path("results/piper_shadow/b0/single__piper__new_grape_trim2_ho10_336__seed0")),
           ("s3_mix", Path("results/piper_shadow/s3_mix/single__piper__new_grape_trim_ho10_336__seed0")))
# The Sunday shortlist's scenes (raw new_grape episodes, all held out): B's misses on the arm, 27 Nov (28: the
# approach; 70, 69, 64: the release by the base, 69 not run) and the four B placed, for regressions.
FOCUS_APPROACH, FOCUS_RELEASE, B_PLACED = (28,), (70, 69, 64), (3, 16, 34, 64)


@dataclass(frozen=True)
class Recipe:
    name: str
    steps: int
    seed: int = 0
    flags: tuple[str, ...] = ()
    timing: str = "base"  # key into the smokes' seconds per step

    def run_dir(self, root: Path, task: str = HO_TASK, name: str | None = None, seed: int | None = None) -> Path:
        return root / (name or self.name) / f"single__piper__{task}__seed{self.seed if seed is None else seed}"


RECIPES = {
    "plus45": Recipe("plus45", 45_000),
    "plus30": Recipe("plus30", 30_000),
    "plus45_dino4": Recipe("plus45_dino4", 45_000, flags=("--vision-trainable-blocks", "4", "--vision-lr-scale", "0.1"),
                           timing="dino4"),
    "plus45_shift8": Recipe("plus45_shift8", 45_000, flags=("--augment-shift-px", "8")),
    "plus45_s1": Recipe("plus45_s1", 45_000, seed=1),
}
HELD_OUT_RUNS = ("plus45", "plus30", "plus45_dino4", "plus45_shift8", "plus45_s1")
CANDIDATES = ("plus45", "plus30", "plus45_dino4", "plus45_shift8")  # runs 1-4: inputs of the choice
RANK = ("plus45", "plus30", "plus45_shift8", "plus45_dino4")       # simplest first, for near ties
DEFAULT_S_PER_STEP = {"base": 0.57, "dino4": 0.75}
CHECK_EST_S = {"offline": 120, "relight": 420, "start": 120}
CHECK_TIMEOUT_S = 1800
TRAIN_OVERHEAD_S = 600
MIN_FREE_GB = 25


def final_steps(recipe_steps: int, samples: int = HO_SAMPLES) -> int:
    """The final fit's steps: the chosen recipe's passes over the 128 demos' samples, to the nearest 100."""
    return int(round(recipe_steps * ALL_SAMPLES / samples, -2))


# ---- the final recipe (fixed before any result) ----------------------------------------------------------

def check_fields(run_dir: Path, relight_name: str = "relight_check.json") -> dict | None:
    """The rule's inputs from a run's checks, or None if any file or field is missing."""
    try:
        relight = json.loads((run_dir / relight_name).read_text())["summary"]["front_maps_wrist"]
        start = json.loads((run_dir / "start_check.json").read_text())["summary"]["demo_light"]
    except (OSError, KeyError, json.JSONDecodeError):
        return None
    out = {k: relight.get(k) for k in ("approach_mae", "premature", "release_premature", "release_recall")}
    out["departed_2s"] = start.get("departed_2s")
    return None if any(v is None for v in out.values()) else out


def eligible(c: dict, b: dict) -> list[str]:
    """Why candidate ``c`` fails the rule against B's ``b`` (empty: eligible)."""
    why = []
    if c["departed_2s"] < 0.9:
        why.append(f"demo-light departure {c['departed_2s']:.2f} < 0.9")
    if c["premature"] > b["premature"] + 0.05:
        why.append(f"premature opening {c['premature']:.3f} > B's {b['premature']:.3f} + 0.05")
    if c["release_premature"] > b["release_premature"] + 0.05:
        why.append(f"carry-time opening {c['release_premature']:.3f} > B's {b['release_premature']:.3f} + 0.05")
    if c["release_recall"] < b["release_recall"] - 0.1:
        why.append(f"release recall {c['release_recall']:.3f} < B's {b['release_recall']:.3f} - 0.1")
    return why


def choose_final(fields: dict[str, dict | None], b: dict | None) -> dict:
    """The recipe for the final fit. Eligible candidates (``eligible``) compete on held-out relit approach
    MAE; those within 5 % of the lowest are ranked by ``RANK`` (simplest first). A candidate with missing
    checks is not eligible; with none eligible, or B's own checks missing, B's recipe at B's passes."""
    report = {"b": b, "candidates": {}}
    if b is not None:
        for name in CANDIDATES:
            f = fields.get(name)
            report["candidates"][name] = {"fields": f, "why_not": ["checks missing"] if f is None else eligible(f, b)}
    ok = {n: r["fields"] for n, r in report["candidates"].items() if not r["why_not"]}
    if not ok:
        report.update(choice="b_recipe", steps=int(round(30_000 * ALL_SAMPLES / B_SAMPLES, -2)), flags=[],
                      timing="base", reason="no eligible candidate" if b is not None else "B's checks missing")
        return report
    best = min(f["approach_mae"] for f in ok.values())
    near = [n for n in RANK if n in ok and ok[n]["approach_mae"] <= best * 1.05]
    choice = RECIPES[near[0]]
    report.update(choice=choice.name, steps=final_steps(choice.steps), flags=list(choice.flags), timing=choice.timing,
                  reason=f"lowest approach MAE {best:.4f}; within 5 %: {near}")
    return report


def choose_from_disk(root: Path = ROOT, b_run: Path = B_RUN) -> dict:
    """The rule applied to the checks on disk (the queue's choice; scripts/hw/piper_choose_final.py)."""
    fields = {n: check_fields(RECIPES[n].run_dir(root)) for n in CANDIDATES}
    return choose_final(fields, check_fields(b_run, B_RELIGHT))


# ---- the Sunday shortlist (scripts/hw/piper_shortlist.py) --------------------------------------------------

SHORTLIST_KEYS = ("approach_mae", "release_recall", "release_premature", "opening_recall")


def relight_per_episode(path: Path, condition: str = "front_maps_wrist") -> dict[int, dict] | None:
    """A relight check's per-episode measures under one condition, by raw episode; None if unreadable."""
    try:
        rows = json.loads(path.read_text())["per_episode"]
        return {int(r["raw_episode_index"]): {k: r[condition].get(k) for k in SHORTLIST_KEYS} for r in rows}
    except (OSError, KeyError, TypeError, json.JSONDecodeError):
        return None


def shortlist(root: Path = ROOT, condition: str = "front_maps_wrist",
              refs: tuple[tuple[str, Path], ...] = FILLERS) -> dict:
    """Per held-out scene and run: the references' relight v2 (B first) and runs 1-5's relight check."""
    runs = {name: relight_per_episode(run / B_RELIGHT, condition) for name, run in refs}
    runs.update({n: relight_per_episode(RECIPES[n].run_dir(root) / "relight_check.json", condition)
                 for n in HELD_OUT_RUNS})
    return {"condition": condition, "baseline": refs[0][0] if refs else None, "runs": runs}


def _fmt(v, nd: int = 3) -> str:
    return "–" if v is None else f"{v:.{nd}f}"


def shortlist_markdown(report: dict, approach_tol: float = 0.10, recall_tol: float = 0.10) -> str:
    """Two tables: the focus scenes against the baseline, and the baseline's placed scenes, where a run is
    flagged when its approach MAE is over the baseline's by more than ``approach_tol`` (relative) or its release
    recall under it by more than ``recall_tol``. The flags are for reading, not a rule."""
    runs, base = report["runs"], report["baseline"]
    b = runs.get(base) or {}

    def m(eps, ep, k):
        return (eps or {}).get(ep, {}).get(k)

    def vs_b(eps, ep):
        v, ref = m(eps, ep, "approach_mae"), m(b, ep, "approach_mae")
        return _fmt(v) if v is None or ref in (None, 0) or eps is b else f"{v:.3f} ({100 * (v / ref - 1):+.0f} %)"

    head = (["run"] + [f"approach {e}" for e in FOCUS_APPROACH] + [f"release {e}" for e in FOCUS_RELEASE]
            + [f"carry opening {e}" for e in FOCUS_RELEASE])
    lines = [f"Relight check per held-out scene, condition `{report['condition']}`, against {base}.", "",
             "**Focus scenes** (approach MAE in rad, its change against the baseline; release recall and carry-time "
             "opening as shares of the relit variants)", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, eps in runs.items():
        if eps is None:
            lines.append(f"| {name} | " + " | ".join(["missing"] * (len(head) - 1)) + " |")
            continue
        cells = ([vs_b(eps, e) for e in FOCUS_APPROACH] + [_fmt(m(eps, e, "release_recall"), 2) for e in FOCUS_RELEASE]
                 + [_fmt(m(eps, e, "release_premature"), 2) for e in FOCUS_RELEASE])
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    head = ["run"] + [f"{e}: approach / release" for e in B_PLACED] + ["flagged"]
    lines += ["", f"**{base}'s placed scenes** (flagged: approach MAE more than {100 * approach_tol:.0f} % over "
              f"{base}'s, or release recall more than {recall_tol:.2f} under it)", "",
              "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, eps in runs.items():
        if eps is None:
            lines.append(f"| {name} | " + " | ".join(["missing"] * (len(head) - 1)) + " |")
            continue
        cells, flags = [], []
        for e in B_PLACED:
            a, r = m(eps, e, "approach_mae"), m(eps, e, "release_recall")
            cells.append(f"{_fmt(a)} / {_fmt(r, 2)}")
            if eps is not b:
                if a is not None and m(b, e, "approach_mae") is not None and a > m(b, e, "approach_mae") * (1 + approach_tol):
                    flags.append(f"approach {e}")
                if r is not None and m(b, e, "release_recall") is not None and r < m(b, e, "release_recall") - recall_tol:
                    flags.append(f"release {e}")
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {', '.join(flags) or '–'} |")
    return "\n".join(lines) + "\n"


# ---- scheduling -----------------------------------------------------------------------------------------

class Clock:
    def now(self) -> float:
        return time.time()

    def advance(self, seconds: float) -> None:  # the real clock advances by itself
        pass


class SimClock(Clock):
    def __init__(self, start: float) -> None:
        self.t = float(start)

    def now(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


@dataclass
class Job:
    name: str
    argv: list[str]
    est_s: float
    kind: str  # "train" | "check" | "misc"
    run: str = ""
    # The file whose presence means the job is done (a training's final.pt, a check's JSON): a relaunched queue
    # skips such jobs (``resume``). A training's run directory, which gate0 refuses to reuse: the real runner
    # moves a failed attempt's directory aside before trying again (``move_aside``).
    done_file: Path | None = None
    run_dir: Path | None = None


@dataclass
class Queue:
    """Runs jobs against a cutoff; ``runner(job, timeout_s) -> rc`` does the work (a subprocess, or a
    simulation that advances the clock)."""

    cutoff: float
    clock: Clock
    runner: Callable[[Job, float], int]
    log: Callable[[str], None] = print
    free_gb: Callable[[], float] = lambda: float("inf")
    results: dict[str, list[int]] = field(default_factory=dict)  # name -> rc per attempt (None: skipped)

    def timeout(self, job: Job) -> float:
        cap = 1.25 * job.est_s + TRAIN_OVERHEAD_S if job.kind == "train" else CHECK_TIMEOUT_S
        return max(0.0, min(cap, self.cutoff - self.clock.now()))

    def fits(self, est_s: float) -> bool:
        return self.clock.now() + est_s <= self.cutoff

    def ok(self, name: str) -> bool:
        return bool(self.results.get(name)) and self.results[name][-1] == 0

    def run(self, job: Job) -> bool:
        if not self.fits(job.est_s):
            self.log(f"skip {job.name}: {job.est_s / 3600:.1f} h would end after the cutoff")
            self.results.setdefault(job.name, []).append(None)
            return False
        if job.kind == "train" and self.free_gb() < MIN_FREE_GB:
            self.log(f"skip {job.name}: only {self.free_gb():.0f} GB free")
            self.results.setdefault(job.name, []).append(None)
            return False
        timeout = self.timeout(job)
        self.log(f"start {job.name} (est {job.est_s / 3600:.2f} h, timeout {timeout / 3600:.2f} h): {' '.join(job.argv)}")
        rc = self.runner(job, timeout)
        self.results.setdefault(job.name, []).append(rc)
        self.log(f"end {job.name} rc={rc}")
        return rc == 0

    def failed(self) -> list[str]:
        return [n for n, rcs in self.results.items() if rcs[-1] != 0]


def train_job(recipe: Recipe, s_per_step: dict, root: Path, task: str = HO_TASK, n_demos: int = HO_DEMOS,
              name: str | None = None, steps: int | None = None, flags: tuple[str, ...] | None = None,
              timing: str | None = None) -> Job:
    name = name or recipe.name
    steps = steps or recipe.steps
    flags = recipe.flags if flags is None else tuple(flags)
    argv = ["scripts/gate0.py", "--tasks", f"piper/{task}", "--embodiment", "agilex_piper_table2_336",
            "--policy", "flowpolicy_base_t1300", "--n-demos", str(n_demos), "--no-eval", "--train-steps", str(steps),
            "--amp", "--seed", str(recipe.seed), "--checkpoint-every", "15000", "--results-root", str(root / name),
            *B_FLAGS, *flags]
    est = steps * s_per_step[timing or recipe.timing] + 300
    run_dir = recipe.run_dir(root, task=task, name=name)
    return Job(f"train_{name}", argv, est, "train", name, done_file=run_dir / "checkpoints" / "final.pt",
               run_dir=run_dir)


def check_jobs(name: str, run_dir: Path, task: str = HO_TASK) -> list[Job]:
    """The three checks; each writes its JSON into the run directory (the scripts' default ``--out``)."""
    ckpt = str(run_dir / "checkpoints" / "final.pt")
    return [
        Job(f"offline_{name}", ["scripts/hw/piper_offline_check.py", "--task", task, "--checkpoint", ckpt],
            CHECK_EST_S["offline"], "check", name, done_file=run_dir / "offline_check.json"),
        Job(f"relight_{name}", ["scripts/hw/piper_relight_check.py", "--checkpoint", ckpt], CHECK_EST_S["relight"],
            "check", name, done_file=run_dir / "relight_check.json"),
        Job(f"start_{name}", ["scripts/hw/piper_start_check.py", "--checkpoint", ckpt], CHECK_EST_S["start"],
            "check", name, done_file=run_dir / "start_check.json"),
    ]


def relight_v2_job(name: str, run: Path) -> Job:
    """A filler: an earlier run's relight check rerun with the release measures (B's is the rule's baseline)."""
    return Job(f"relight_{name}", ["scripts/hw/piper_relight_check.py", "--checkpoint",
                                   str(run / "checkpoints" / "final.pt"), "--out", str(run / B_RELIGHT)],
               CHECK_EST_S["relight"], "check", name, done_file=run / B_RELIGHT)


SHORTLIST_JOB = Job("shortlist", ["scripts/hw/piper_shortlist.py"], 60, "misc")


def resume(q: Queue, train: Job | None, checks: list[Job]) -> None:
    """Count as passed what a previous launch of the queue left on disk: the training if its final.pt exists,
    then each check whose JSON exists (a check counts only once its training does)."""
    if train is not None:
        if not (train.done_file and train.done_file.is_file()):
            return
        if not q.ok(train.name):
            q.results.setdefault(train.name, []).append(0)
            q.log(f"done already {train.name}: {train.done_file}")
    for c in checks:
        if c.done_file and c.done_file.is_file() and not q.ok(c.name):
            q.results.setdefault(c.name, []).append(0)
            q.log(f"done already {c.name}: {c.done_file}")


def run_policy(q: Queue, train: Job, checks: list[Job]) -> None:
    """Train if not yet trained, then every check not yet passed (only those)."""
    if not q.ok(train.name) and not q.run(train):
        return
    for c in checks:
        if not q.ok(c.name):
            q.run(c)


def weekend(q: Queue, s_per_step: dict, root: Path = ROOT, choose: Callable[[], dict] | None = None,
            write_choice: Callable[[dict], None] | None = None,
            fillers: tuple[tuple[str, Path], ...] | None = FILLERS, shortlist_job: Job | None = SHORTLIST_JOB) -> dict:
    """The whole weekend: the fillers that are missing (B's relight first), runs 1-5, the retries the choice
    needs, the choice, the shortlist, the final fit, a last pass, the shortlist again. What an earlier launch
    finished (``resume``) is not run again."""
    for name, run in fillers or ():
        job = relight_v2_job(name, run)
        resume(q, None, [job])
        if not q.ok(job.name):
            q.run(job)
    jobs = {n: (train_job(RECIPES[n], s_per_step, root), check_jobs(n, RECIPES[n].run_dir(root)))
            for n in HELD_OUT_RUNS}
    for n in HELD_OUT_RUNS:
        resume(q, *jobs[n])
    for n in HELD_OUT_RUNS:
        run_policy(q, *jobs[n])

    final_reserve = final_steps(45_000) * max(s_per_step.values()) + 300 + sum(CHECK_EST_S.values())
    for n in CANDIDATES:  # what the choice needs, before it
        train, checks = jobs[n]
        if q.ok(train.name):
            run_policy(q, train, checks)
        elif q.fits(train.est_s + sum(c.est_s for c in checks) + final_reserve):
            q.log(f"retry {n} before the choice")
            run_policy(q, train, checks)

    report = choose() if choose else {"choice": "b_recipe", "steps": final_steps(30_000, B_SAMPLES), "flags": [],
                                      "timing": "base", "reason": "no chooser"}
    if write_choice:
        write_choice(report)
    q.log(f"final recipe: {report['choice']} at {report['steps']} steps ({report['reason']})")
    if shortlist_job is not None:
        q.run(shortlist_job)
    final_recipe = Recipe("plus_all", report["steps"], flags=tuple(report["flags"]), timing=report["timing"])
    final_train = train_job(final_recipe, s_per_step, root, task=ALL_TASK, n_demos=ALL_DEMOS)
    final_checks = check_jobs("plus_all", final_recipe.run_dir(root, task=ALL_TASK), task=ALL_TASK)
    resume(q, final_train, final_checks)
    run_policy(q, final_train, final_checks)

    for n in HELD_OUT_RUNS:  # last pass: whatever is left, in the same order
        if not all(q.ok(j.name) for j in (jobs[n][0], *jobs[n][1])):
            q.log(f"retry {n}")
            run_policy(q, *jobs[n])
    if not all(q.ok(j.name) for j in (final_train, *final_checks)):
        q.log("retry plus_all")
        run_policy(q, final_train, final_checks)
    if shortlist_job is not None:  # again, with whatever the last pass added
        q.run(dataclasses.replace(shortlist_job, name=shortlist_job.name + "_end"))
    return report


def move_aside(run_dir: Path) -> Path | None:
    """Rename an earlier attempt's run directory to ``<name>.failed<N>`` (kept, never deleted), since gate0
    refuses to write into an existing one; None if there is none."""
    if not run_dir.exists():
        return None
    n = 1
    while (dest := run_dir.with_name(f"{run_dir.name}.failed{n}")).exists():
        n += 1
    run_dir.rename(dest)
    return dest


def subprocess_runner(log_dir: Path, python: str = ".venv/bin/python",
                      log: Callable[[str], None] = print) -> Callable[[Job, float], int]:
    def run(job: Job, timeout_s: float) -> int:
        out = log_dir / f"{job.name}.log"
        attempt = 1
        while out.exists():
            attempt += 1
            out = log_dir / f"{job.name}.attempt{attempt}.log"
        if job.kind == "train" and job.run_dir is not None and (dest := move_aside(job.run_dir)):
            log(f"moved {job.run_dir} aside to {dest.name} (an earlier attempt)")
        with open(out, "w") as f:
            proc = subprocess.Popen([python, *job.argv], stdout=f, stderr=subprocess.STDOUT)
            try:
                return proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                proc.send_signal(2)  # SIGINT, as `timeout --signal=INT`
                try:
                    proc.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                return 124
    return run


def sim_runner(clock: SimClock, fail: dict[str, set[int]]) -> Callable[[Job, float], int]:
    """Advances the clock by each job's estimate (by its timeout if that is shorter); ``fail[name]`` lists
    the attempts (1-based) that fail."""
    attempts: dict[str, int] = {}

    def run(job: Job, timeout_s: float) -> int:
        attempts[job.name] = attempts.get(job.name, 0) + 1
        clock.advance(min(job.est_s, timeout_s))
        if job.est_s > timeout_s:
            return 124
        return 1 if attempts[job.name] in fail.get(job.name, set()) else 0
    return run


def free_gb(path: str = ".") -> float:
    return shutil.disk_usage(path).free / 1e9
