"""E3, the 8-task evaluation: the readings of configs/analysis/main_eval.yaml (17 Dec 2026).

Three entry points, kept apart on purpose:

* :func:`status` says which runs are finished and structurally valid, and why not. It returns and prints no success
  rate, so it may be used while the results are closed. It trusts the verdicts saved in the sequence reports.
* :func:`close_arm` closes an optional arm on the record (``e3/closed.json``), before opening. The queue then trains no
  more of it; the seeds it has stay in the results.
* :func:`evaluate` opens the results: it repeats the structural checks on the files as they are now, refuses
  (:class:`Sealed`) until every registered run is finished or the freeze date has come, and while a run is invalid unless
  that is accepted on the record, writes ``e3/opened.json`` (the queue trains nothing after it), and only then computes the
  metrics, the differences and their labels.

seq_ft is the reference of every arm's sequence reports and has none of its own; :func:`structural_checks` runs the same
checks on it directly. A run that cannot be read is invalid, with the kind of error and no content.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import yaml
from omegaconf import OmegaConf

from flowcl.analysis.metrics import Estimate
from flowcl.analysis.rollout_bootstrap import (RunRollouts, cells_bootstrap, paired_cells_bootstrap, rollout_bootstrap)
from flowcl.utils.libero_paths import repo_root
from flowcl.utils.run import file_sha256

N_TASKS, N_SOURCE = 8, 4
JOINT = "joint"
TOL = 1e-12          # k/50 means: a difference this small is a tie
REFERENCE_T1 = "seq_ft is the run every other arm's Task 1 is paired with"


class Sealed(RuntimeError):
    """The results are still closed (main_eval.yaml, OPENING)."""


def rule_path() -> Path:
    return repo_root() / "configs" / "analysis" / "main_eval.yaml"


def load_rule(path: str | Path | None = None) -> dict:
    return yaml.safe_load(Path(path or rule_path()).read_text())


def results_root(rule: dict, root: str | Path | None = None) -> Path:
    return Path(root) if root is not None else repo_root() / rule["results_root"]


def arm_label(rule: dict, role: str) -> str:
    from flowcl.data.config import load_method_config
    from flowcl.methods import build_method
    from flowcl.train.continual import method_label

    name, kwargs = load_method_config(rule["arms"][role])
    return method_label(build_method(name, **kwargs), name)


def namespace(rule: dict, seed: int) -> str:
    return f"{rule['source_curriculum']}__seq_ft__seed{seed}"


def run_dirs(rule: dict, root: Path, role: str, seed: int) -> dict[str, Path]:
    if role == JOINT:
        return {"eight": root / rule["joint_run"].format(seed=seed)}
    label = arm_label(rule, role)
    return {"four": root / f"{rule['source_curriculum']}__{label}__seed{seed}",
            "eight": root / f"{rule['curriculum']}__{label}__seed{seed}",
            "report4": root / "reports4" / f"{label}_seed{seed}.json",
            "report8": root / "e3" / f"{label}_seed{seed}" / "report.json"}


def needed_cells(rule: dict) -> set[tuple[int, int]]:
    """The seen cells (NBT, AUC and the per-task rows use them all; ACC and plasticity are inside)."""
    return {(i, j) for i in range(N_TASKS) for j in range(i + 1)}


# ---- structure: no success rate is read out of here --------------------------------------------------------------


def _recipe_problems(run: Path, expected: dict, what: str) -> list[str]:
    path = run / "config.yaml"
    if not path.is_file():
        return [f"{what}: no config.yaml"]
    train = OmegaConf.to_container(OmegaConf.load(path)).get("train") or {}
    return [f"{what}: {k} is {train.get(k)}, not {v}" for k, v in expected.items() if train.get(k) != v]


def _rollout_problems(run: RunRollouts, cells, n: int, ns: str, what: str) -> list[str]:
    out = []
    if run.namespace != ns:
        out.append(f"{what}: namespace {run.namespace}, not {ns}")
    if run.n_tasks != N_TASKS:
        return [*out, f"{what}: {run.n_tasks} tasks, not {N_TASKS}"]
    bad = sorted(c for c in cells if c not in run.cells or run.cells[c].size != n or len(set(run.seeds[c])) != n)
    if bad:
        out.append(f"{what}: {len(bad)} cells without {n} distinct rollouts, first {bad[0]}")
    try:
        run.check_alignment()
    except ValueError as err:
        out.append(f"{what}: {err}")
    return out


def _report_problems(path: Path, run: Path, reference: Path, what: str) -> list[str]:
    from flowcl.experiments.sequence_report import strict_failures

    report = json.loads(path.read_text())
    out = [f"{what}: {f}" for f in strict_failures(report)]
    if not report.get("provenance_required"):
        out.append(f"{what}: names no required checks")
    if report.get("method_run_id") != run.name:
        out.append(f"{what}: is about {report.get('method_run_id')}, not {run.name}")
    block = report.get("threshold_block") or {}
    if block.get("reference_run_id") != reference.name:
        out.append(f"{what}: its reference is {block.get('reference_run_id')}, not {reference.name}")
    elif block.get("reference_result_sha256") != file_sha256(reference / "result.json"):
        out.append(f"{what}: its reference run has changed since")
    return out


def structural_checks(run_dir: Path, reference: Path | None = None) -> list[str]:
    """A strict report's structural checks, on the files as they are now. ``reference=None``: the run is the reference
    (seq_ft) itself, and T1 pairing does not apply."""
    from flowcl.experiments import sequence_report as sr

    view = sr.load_run(run_dir)
    checks = sr.provenance_checks(view, view if reference is None else sr.load_run(reference))
    if reference is None:
        checks["t1_pairing"] = sr.not_applicable(REFERENCE_T1)
    return sr.strict_failures({"provenance_checks": checks, "provenance_required": sr.required_provenance(view)})


def _unreadable(err: Exception) -> str:
    """The kind of error and the file, never the message: a message may quote a result."""
    name = Path(err.filename).name if isinstance(err, OSError) and err.filename else None
    return f"cannot be read: {type(err).__name__}" + (f" ({name})" if name else "")


def structure(rule: dict, root: Path, role: str, seed: int, recheck: bool = False) -> dict:
    """``{"state": "missing" | "unfinished" | "invalid" | "valid", "problems": [...]}`` of one arm and seed.

    ``recheck`` repeats each report's structural checks on the current files instead of trusting its saved verdict
    alone. Anything that cannot be read makes this run invalid and leaves the others alone."""
    try:
        return _structure(rule, root, role, seed, recheck)
    except Exception as err:        # a damaged run must not stop the evaluation
        return {"state": "invalid", "problems": [_unreadable(err)]}


def _structure(rule: dict, root: Path, role: str, seed: int, recheck: bool) -> dict:
    d, ns, n = run_dirs(rule, root, role, seed), namespace(rule, seed), int(rule["metrics"]["n_episodes"])
    if role == JOINT:
        run = d["eight"]
        if not (run / "reference.json").is_file():
            return {"state": "unfinished" if run.exists() else "missing", "problems": []}
        recipe = {**rule["production"]["train"], "steps": rule["production"]["joint_steps"]}
        problems = _recipe_problems(run, recipe, "joint")
        if (run / "git_sha").read_text().strip().endswith("-dirty"):
            problems.append("joint: uncommitted code")
        problems += _rollout_problems(load_rollouts(rule, root, role, seed), [(N_TASKS - 1, j) for j in range(N_TASKS)], n,
                                      ns, "joint")
        return {"state": "invalid" if problems else "valid", "problems": problems}

    for key in ("four", "eight"):
        if not (d[key] / "result.json").is_file():
            started = d["four"].exists() or d["eight"].exists()
            return {"state": "unfinished" if started else "missing", "problems": [f"{key}-task run not finished"]}
    recipe = rule["production"]["train"]
    problems = _recipe_problems(d["four"], recipe, "four") + _recipe_problems(d["eight"], recipe, "eight")
    if role == "seq_ft":
        problems += [f"four: {p}" for p in structural_checks(d["four"])]
        problems += [f"eight: {p}" for p in structural_checks(d["eight"])]
    else:
        ref = run_dirs(rule, root, "seq_ft", seed)
        waiting = [k for k in ("report4", "report8") if not d[k].is_file()]
        if waiting:
            return {"state": "unfinished", "problems": [f"{k} not written" for k in waiting]}
        problems += _report_problems(d["report4"], d["four"], ref["four"], "report4")
        problems += _report_problems(d["report8"], d["eight"], ref["eight"], "report8")
        if recheck:
            problems += [f"{k} now: {p}" for k in ("four", "eight") for p in structural_checks(d[k], ref[k])]
    problems += _rollout_problems(load_rollouts(rule, root, role, seed), needed_cells(rule), n, ns, "eight")
    return {"state": "invalid" if problems else "valid", "problems": problems}


def status(rule: dict | None = None, root: str | Path | None = None, recheck: bool = False) -> dict[str, dict[int, dict]]:
    """:func:`structure` of every arm and seed, the joint reference included."""
    rule = rule or load_rule()
    root = results_root(rule, root)
    return {role: {s: structure(rule, root, role, s, recheck) for s in rule["seeds"]} for role in (*rule["arms"], JOINT)}


def format_status(table: dict) -> str:
    seeds = list(next(iter(table.values())))
    lines = [f"{'arm':14s}" + "".join(f"seed {s:<8d}" for s in seeds)]
    lines += [f"{role:14s}" + "".join(f"{row[s]['state']:13s}" for s in seeds) for role, row in table.items()]
    for role, row in table.items():
        lines += [f"  {role} seed {s}: {p}" for s in seeds for p in row[s]["problems"]]
    return "\n".join(lines)


# ---- closing an optional arm, and opening ------------------------------------------------------------------------


def closed_path(root: Path) -> Path:
    return root / "e3" / "closed.json"


def opened_path(root: Path) -> Path:
    return root / "e3" / "opened.json"


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def closed_arms(root: Path) -> dict:
    """``role -> record`` of the arms closed unfinished. scripts/queue_e3.sh reads the records' ``method``."""
    path = closed_path(root)
    return json.loads(path.read_text()) if path.is_file() else {}


def close_arm(rule: dict, root: str | Path | None, role: str, now: dt.datetime | None = None) -> dict:
    """Close ``role`` on the record: it is not trained any further, and the seeds it has stay in the results."""
    root = results_root(rule, root)
    if role not in rule["may_close"]:
        raise ValueError(f"{role} may not be closed early; the rule allows {rule['may_close']}")
    if opened_path(root).exists():
        raise ValueError("the results are already open; an arm is closed before opening")
    records = closed_arms(root)
    if role not in records:
        records[role] = {"method": rule["arms"][role],
                         "closed_at": (now or dt.datetime.now().astimezone()).isoformat(timespec="seconds"),
                         "states": {str(s): structure(rule, root, role, s)["state"] for s in rule["seeds"]}}
        _write_json(closed_path(root), records)
    return records[role]


def check_open(rule: dict, table: dict, today: dt.date, closed=(), accept_invalid: bool = False) -> None:
    """Raise :class:`Sealed` unless every registered run is finished or the freeze has come, and no run is invalid
    (``accept_invalid``: open all the same; nothing can be retrained afterwards)."""
    if today < rule["freeze"]:
        waiting = [f"{role} seed {s}" for role, row in table.items() if role not in closed
                   for s, r in row.items() if r["state"] in ("missing", "unfinished")]
        if waiting:
            raise Sealed(f"results stay closed until {rule['freeze']} or until these are finished: {', '.join(waiting)}")
    invalid = [f"{role} seed {s} ({'; '.join(r['problems'])})" for role, row in table.items()
               for s, r in row.items() if r["state"] == "invalid"]
    if invalid and not accept_invalid:
        raise Sealed("these runs are invalid and cannot be repaired once the results are open: " + ", ".join(invalid))


# ---- readings ----------------------------------------------------------------------------------------------------


def load_rollouts(rule: dict, root: Path, role: str, seed: int) -> RunRollouts:
    run = run_dirs(rule, root, role, seed)["eight"]
    if role != JOINT:
        return RunRollouts.from_payload(json.loads((run / "result.json").read_text()), label=run.name)
    payload = json.loads((run / "eval.json").read_text())       # one final row, at the last stage
    keys = [t["task_key"] for t in payload["tasks"]]
    return RunRollouts.from_payload({"task_keys": keys, "stages": [{"stage": N_TASKS - 1, "evaluation": payload}],
                                     "seed_namespace_run_id": payload.get("seed_namespace_run_id")}, label=run.name)


def metric_cells(rule: dict, metric: str) -> list[tuple[int, int]]:
    if metric == "ACC":
        return [(N_TASKS - 1, j) for j in range(N_TASKS)]
    if metric == "plasticity":
        return [(j, j) for j in rule["metrics"]["plasticity_tasks"]]
    raise ValueError(f"unknown metric {metric!r}")


def label_difference(rule: dict, estimates: dict[int, Estimate | None]) -> dict:
    """The rule's label and noninferiority flag of D = a - b from its per-seed estimates (``None``: no valid pair)."""
    seeds, rep = rule["seeds"], rule["replication_seeds"]
    est = {s: estimates.get(s) for s in seeds}
    margin = float(rule["metrics"]["noninferiority_margin"])
    flag = None if any(est[s] is None for s in rep) else all(est[s].low > -margin + TOL for s in rep)
    if any(e is None for e in est.values()):
        return {"label": "incomplete", "noninferior": flag}
    if all(e.value > TOL for e in est.values()):
        label = "higher_replicated" if all(est[s].low > TOL for s in rep) else "higher_direction"
    elif all(e.value < -TOL for e in est.values()):
        label = "lower_replicated" if all(est[s].high < -TOL for s in rep) else "lower_direction"
    else:
        label = "not_shown"
    return {"label": label, "noninferior": flag}


def _negate(e: Estimate | None) -> Estimate | None:
    return None if e is None else Estimate(-e.value, -e.high, -e.low, e.n, e.confidence)


def _as_dict(e: Estimate | None) -> dict | None:
    return None if e is None else {"value": e.value, "low": e.low, "high": e.high, "n": e.n}


def capacity(rule: dict, root: Path, role: str, seed: int) -> dict | None:
    """``stage -> {"all", "trunk", "decoder"}`` protected fraction of a GPM arm's final memory; ``None`` otherwise."""
    from flowcl.analysis.subspace import load_bases
    from flowcl.experiments.high_protection import layer_dims, protected_fractions

    run = run_dirs(rule, root, role, seed).get("eight")
    path = run / "method" / f"memory_task{N_TASKS - 1}.pt"
    if role == JOINT or not path.is_file():
        return None
    _, meta = load_bases(path)
    history = meta["memory_history"]
    layers = list(next(iter(history.values())))
    return protected_fractions(history, layer_dims(run / "checkpoints" / f"stage{N_TASKS - 1}.pt", layers))


def evaluate(rule: dict | None = None, root: str | Path | None = None, *, today: dt.date | None = None,
             accept_invalid: bool = False, bootstrap: dict | None = None, rule_file: str | Path | None = None) -> dict:
    """Open the results (on the record, before any of them is computed) and give every reading the rule names."""
    rule = rule or load_rule(rule_file)
    root = results_root(rule, root)
    closed = closed_arms(root)
    table = status(rule, root, recheck=True)
    check_open(rule, table, today or dt.date.today(), closed, accept_invalid)
    structure_record = {r: {str(s): v for s, v in row.items()} for r, row in table.items()}
    if not opened_path(root).exists():
        _write_json(opened_path(root), {"opened_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                                        "rule_sha256": file_sha256(Path(rule_file or rule_path())), "closed": closed,
                                        "accept_invalid": accept_invalid, "structure": structure_record})
    if bootstrap is None:
        bootstrap = yaml.safe_load((repo_root() / "configs" / "eval" / "libero_eval.yaml").read_text())["bootstrap"]
    boot = {"n_bootstrap": int(bootstrap["n_resamples"]), "confidence": float(rule["metrics"]["confidence"]),
            "seed": int(bootstrap["seed"])}
    roles = [*rule["arms"], JOINT]
    runs = {(r, s): load_rollouts(rule, root, r, s) for r in roles for s in rule["seeds"] if table[r][s]["state"] == "valid"}

    per_run = {}
    for (role, s), run in runs.items():
        row = {"ACC": _as_dict(cells_bootstrap(run, metric_cells(rule, "ACC"), **boot)),
               "final": {k: float(run.cells[(N_TASKS - 1, j)].mean()) for j, k in enumerate(run.task_keys)}}
        if role != JOINT:
            row["plasticity"] = _as_dict(cells_bootstrap(run, metric_cells(rule, "plasticity"), **boot))
            row.update({m: _as_dict(e) for m, e in rollout_bootstrap(run, ("NBT", "AUC"), **boot).items()})
            row["just_learned"] = {k: float(run.cells[(j, j)].mean()) for j, k in enumerate(run.task_keys)}
            row["forgetting"] = {k: row["just_learned"][k] - row["final"][k] for k in run.task_keys}
            try:
                row["capacity"] = capacity(rule, root, role, s)
            except Exception as err:
                row["capacity"], row["capacity_problem"] = None, _unreadable(err)
        per_run.setdefault(role, {})[str(s)] = row

    unpaired = []

    def differences(metric: str, a: str, b: str) -> dict[int, Estimate | None]:
        out = {}
        for s in rule["seeds"]:
            out[s] = None
            if (a, s) in runs and (b, s) in runs:
                try:
                    out[s] = paired_cells_bootstrap(runs[(a, s)], runs[(b, s)], metric_cells(rule, metric), **boot)
                except ValueError:
                    unpaired.append(f"{metric} {a} - {b}, seed {s}: the rollouts do not pair")
        return out

    comparisons = {}
    for name, c in rule["comparisons"].items():
        est = differences(c["metric"], c["a"], c["b"])
        out = {**c, "per_seed": {str(s): _as_dict(e) for s, e in est.items()}, **label_difference(rule, est)}
        if c.get("reverse_noninferiority"):
            out["reverse_noninferior"] = label_difference(rule, {s: _negate(e) for s, e in est.items()})["noninferior"]
        comparisons[name] = out
    pairs = [*rule["descriptive_pairs"], *({"metric": "ACC", "a": JOINT, "b": r} for r in roles if r != JOINT)]
    descriptive = [{**c, "per_seed": {str(s): _as_dict(e) for s, e in differences(c["metric"], c["a"], c["b"]).items()}}
                   for c in pairs]
    return {"rule_sha256": file_sha256(Path(rule_file or rule_path())), "closed_early": closed, "bootstrap": boot,
            "structure": structure_record, "unpaired": unpaired, "per_run": per_run, "comparisons": comparisons,
            "descriptive": descriptive}
