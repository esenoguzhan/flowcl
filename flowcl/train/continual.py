"""The sequential continual-learning runner (§6, §8.1, §8.2).

One policy is carried across the curriculum's stages. After *every* stage the policy is
evaluated on *every* task — not only the ones seen so far — because §8.2's FWT needs the
above-diagonal entries ``R[j-1][j]``, performance on a task before it was ever trained.
Evaluating only the seen tasks is the cheaper thing to do and it silently makes FWT
uncomputable, which is why :meth:`RetentionMatrix.assert_complete_through` exists.

The runner is method-agnostic: it never branches on which method is active. It calls
the five §6 hooks in a fixed order via :func:`flowcl.train.trainer.train_one_task`, so
two methods' results differ only by their mechanism.

The §3.3 invariant is enforced at every stage boundary, as the spec demands: statistics
come from task 1 only and :func:`flowcl.data.stats.assert_frozen` is called before each
stage against the fingerprint recorded at stage 1. "Recomputing stats per task silently
changes the target distribution and corrupts forgetting measurements" — so the check is
a call site, not a comment.
"""

from __future__ import annotations

import dataclasses
import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from flowcl.analysis.metrics import CLSummary, Estimate, RetentionMatrix, summarize
from flowcl.data.curriculum import Curriculum
from flowcl.data.spec import EmbodimentSpec
from flowcl.data.stats import NormalizationStats, assert_frozen
from flowcl.envs.evaluation import EvaluationReport, evaluate_tasks
from flowcl.envs.libero_env import EvalConfig
from flowcl.models.build import build_policy, load_policy_config
from flowcl.train.checkpoint import save_checkpoint
from flowcl.train.pipeline import build_dataset, fit_stats
from flowcl.train.trainer import TrainConfig, TrainLog, train_one_task
from flowcl.utils.gpu_memory import PeakWindow
from flowcl.utils.run import RunHandle, atomic_write_text, create_run, file_sha256, git_sha
from flowcl.utils.seeding import derive_seed

# Default fail-fast bound for the T1 pairing check (see :func:`t1_pairing_check`).
T1_PAIRING_MAX_REL_DIFF = 0.05


@dataclass
class StageRecord:
    """What one curriculum stage produced."""

    stage: int
    task_key: str
    n_demos: int
    dataset_size: int
    train_log: TrainLog
    checkpoint: Path
    evaluation: EvaluationReport
    method_artifacts: list[dict] = field(default_factory=list)
    # A joint stage (co-trained tasks): its train tasks, per-task samples and text-cache warm-up.
    joint: dict | None = None
    # train/stage{K}_losses.json, {path, sha256} (status.md §5 item 1).
    loss_file: dict | None = None
    # Peak GPU memory of the evaluation window (the training window is in train_log).
    eval_peak_gpu: tuple[int | None, int | None] = (None, None)
    # train/stage{K}_probes.json when probe_every is set (status.md §5 item 5).
    probe_file: dict | None = None

    def as_dict(self) -> dict:
        out = {
            "stage": self.stage,
            "task_key": self.task_key,
            "n_demos": self.n_demos,
            "dataset_size": self.dataset_size,
            "final_loss": self.train_log.final_loss,
            "mean_last_50_loss": self.train_log.mean_last(50),
            "steps": self.train_log.steps,
            "train_wall_clock_s": self.train_log.wall_clock_s,
            "trainable_params": self.train_log.trainable_params,
            "train_config": self.train_log.config,
            "checkpoint": str(self.checkpoint),
            "method_artifacts": self.method_artifacts,
            "evaluation": self.evaluation.as_dict(),
        }
        if self.joint is not None:
            out["joint"] = self.joint
        if self.loss_file is not None:
            out["loss_file"] = self.loss_file
        if self.probe_file is not None:
            out["probe_file"] = self.probe_file
        out["peak_gpu"] = {
            "train_allocated_bytes": self.train_log.peak_gpu_allocated_bytes,
            "train_reserved_bytes": self.train_log.peak_gpu_reserved_bytes,
            "eval_allocated_bytes": self.eval_peak_gpu[0],
            "eval_reserved_bytes": self.eval_peak_gpu[1],
        }
        return out


def write_loss_file(run: RunHandle, stage: int, task_key: str, train_log: TrainLog) -> dict:
    """``train/stage{K}_losses.json``: the stage's per-step loss series (status.md §5 item 1).

    Kept out of ``eval/`` (Track 2 reads every ``eval/stage*.json``), ``method/`` and
    ``method_artifacts`` (a method's resume restores those), so no existing reader changes.
    """
    path = run.subdir("train") / f"stage{stage}_losses.json"
    atomic_write_text(path, json.dumps({
        "stage": stage,
        "task_key": task_key,
        "steps": train_log.steps,
        "loss": train_log.losses,
        "batch_loss": train_log.batch_losses,
        "task_loss": train_log.task_losses,
    }) + "\n")
    return {"path": str(path.relative_to(run.path)), "sha256": file_sha256(path)}


def peak_gpu_systems(imported: list[dict], stages: list["StageRecord"]) -> dict:
    """The systems block's peak GPU memory: per stage (training and evaluation windows) and the
    maximum over stages. Stages that were not measured (imported from an older run, or CPU) are
    None, never 0, and the maxima are None unless every stage was measured."""
    by_stage: dict[str, dict] = {}
    for record in imported:
        by_stage[str(record["stage"])] = record.get("peak_gpu") or {
            "train_allocated_bytes": None, "train_reserved_bytes": None,
            "eval_allocated_bytes": None, "eval_reserved_bytes": None}
    for record in stages:
        by_stage[str(record.stage)] = record.as_dict()["peak_gpu"]
    out: dict = {"by_stage": by_stage,
                 "measured": "PyTorch CUDA allocator only (not EGL rendering or the CUDA context)"}
    for key in ("train_allocated_bytes", "train_reserved_bytes", "eval_allocated_bytes", "eval_reserved_bytes"):
        values = [v[key] for v in by_stage.values()]
        out[key] = max(values) if values and all(v is not None for v in values) else None
    return out


@dataclass
class ContinualResult:
    """A complete sequential run: the retention matrix plus the §8.2 systems numbers."""

    run_id: str
    method: str
    curriculum: str
    seed: int
    task_keys: tuple[str, ...]
    matrix: RetentionMatrix
    stages: list[StageRecord] = field(default_factory=list)
    systems: dict = field(default_factory=dict)
    run: RunHandle | None = None
    seed_namespace_run_id: str | None = None
    method_registry_name: str | None = None
    t1_pairing: dict | None = None
    identity_checks: dict[str, dict] = field(default_factory=dict)
    # A resumed run: the stages before ``resume["start_stage"]`` come from the source run.
    resume: dict | None = None
    imported_stages: list[dict] = field(default_factory=list)
    # A3: False = only the tasks trained so far are evaluated; recorded only then.
    eval_unseen: bool = True
    seen_only_text_cache: dict | None = None
    probe_every: int | None = None

    def estimates(self) -> dict[tuple[int, str], Estimate]:
        """``(stage, task_key) -> Estimate``, so no rate travels without its CI."""
        out = {}
        for record in self.stages:
            for evaluation in record.evaluation.tasks:
                out[(record.stage, evaluation.task_key)] = evaluation.estimate
        return out

    def summary(self, baseline: dict[str, float] | None = None) -> CLSummary:
        return summarize(self.matrix, baseline=baseline)

    def as_dict(self, baseline: dict[str, float] | None = None) -> dict:
        return {
            "run_id": self.run_id,
            "method_run_id": self.run_id,
            "seed_namespace_run_id": self.seed_namespace_run_id,
            "method": self.method,
            "method_registry_name": self.method_registry_name,
            "curriculum": self.curriculum,
            "seed": self.seed,
            "task_keys": list(self.task_keys),
            "retention_matrix": {
                "task_keys": list(self.matrix.task_keys),
                # NaN is not valid JSON, so unevaluated cells are explicit nulls.
                "values": [
                    [None if np.isnan(v) else float(v) for v in row]
                    for row in self.matrix.values
                ],
                "n_rollouts": self.matrix.n_rollouts.tolist(),
            },
            "metrics": self.summary(baseline).as_dict(),
            "stages": self.imported_stages + [record.as_dict() for record in self.stages],
            "systems": self.systems,
            "t1_pairing": self.t1_pairing,
            "identity_checks": self.identity_checks,
            "resume": self.resume,
        } | ({} if self.eval_unseen else {"eval_unseen": False,
                                          "seen_only_text_cache": self.seen_only_text_cache}) \
          | ({"probe_every": int(self.probe_every)} if self.probe_every else {})

    def save(self, path: str | Path, baseline: dict[str, float] | None = None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.as_dict(baseline), indent=2) + "\n")
        return path


def continual_run_id(method: str, curriculum: str, seed: int) -> str:
    """Stable run id. Every field that changes the result is in the name."""
    return f"{curriculum}__{method}__seed{seed}"


def seed_namespace_run_id(curriculum: str, seed: int) -> str:
    """The run id every method's seeded streams derive from (§8.3).

    Training data order, flow times and noise, rollout seeds, and GPM's memory capture
    all derive from this id, never from a method's own run id, so every method in a
    comparison is paired with every other. It is the B1 baseline's id: for ``seq_ft``
    nothing changes, so the Gate 1 run stays reproducible and every later method is
    paired with it.
    """
    return continual_run_id("seq_ft", curriculum, seed)


# Train-config fields that may differ between a source run and its resumption (where and how
# fast it runs, not what it computes).
RESUME_TRAIN_EXEMPT = ("device", "num_workers", "log_every")
# The one boundary where a GPM memory can be rebuilt at another eps_later (load_resume_source).
REBUILD_START_STAGE = 2


@dataclass
class ResumeSource:
    """A verified stage boundary of an earlier run (see :func:`load_resume_source`)."""

    run: Path
    start_stage: int
    checkpoint: Path
    sha256: str
    loaded: object        # LoadedCheckpoint of stage{start_stage - 1}.pt
    namespace: str
    evaluations: dict     # stage -> EvaluationReport, for stages < start_stage
    stage_dicts: list     # result.json-style records for stages < start_stage
    # Where the namespace came from: the source's config.yaml, or (a source written before the
    # field existed) the runner's rule, cross-checked against the source's run ids.
    namespace_from: str = "config.yaml"
    # Where the imported stage records came from: result.json, the per-stage record files
    # (an interrupted run), or the minimal entries of an interrupted run that predates them.
    stage_records_from: str = "result.json"
    # With rebuild_memory: the method fields that differ from the source's ({key: [source, this]}).
    method_difference: dict | None = None

    def record(self) -> dict:
        out = {"run": str(self.run), "start_stage": self.start_stage,
               "checkpoint": str(self.checkpoint), "sha256": self.sha256,
               "imported_stages": list(range(self.start_stage)),
               "namespace": self.namespace, "namespace_from": self.namespace_from,
               "stage_records_from": self.stage_records_from}
        if self.method_difference is not None:
            out["method_difference"] = self.method_difference
        return out


LEGACY_NAMESPACE = "runner rule (legacy source)"


def stage_record_path(run_dir: Path, stage: int) -> Path:
    """``train/stage{K}_record.json``: stage K's result.json record, written when the stage is
    complete (after its checkpoint and evaluation), so an interrupted run keeps it."""
    return Path(run_dir) / "train" / f"stage{stage}_record.json"


def write_stage_record(run: RunHandle, record: dict) -> Path:
    path = stage_record_path(run.path, int(record["stage"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps(record, indent=2) + "\n")
    return path


def resolve_source_namespace(conf: dict, payload: dict, extra: dict, result: dict | None) -> tuple[str | None, str, list]:
    """The seed namespace a resumed run inherits from its source: ``(namespace, origin, problems)``.

    A source records it as ``seed_namespace_run_id`` in config.yaml and kept. A source written
    before that field existed (Gate 1's seq_ft seed 0, at 8132abc) seeded every stream from its own
    run id, which for seq_ft is exactly the runner's rule; the rule is accepted only when the
    source's config, checkpoint payload and (if present) result.json all carry that run id, no
    other record names a different namespace, and the source was not itself resumed (a resumed
    run's namespace is inherited and need not equal the rule). Anything else is refused.
    """
    namespace = conf.get("seed_namespace_run_id")
    if namespace is not None:
        problems = []
        if extra.get("seed_namespace_run_id") != namespace:
            problems.append({"checkpoint_extra": extra.get("seed_namespace_run_id"), "config": namespace})
        return namespace, "config.yaml", problems
    rule = seed_namespace_run_id(conf["curriculum"]["name"], int(conf["seed"]))
    problems = []
    if conf.get("run_id") != rule:
        problems.append({"config_run_id": conf.get("run_id"), "rule": rule})
    if payload.get("run_id") != rule:
        problems.append({"checkpoint_run_id": payload.get("run_id"), "rule": rule})
    if extra.get("seed_namespace_run_id") not in (None, rule):
        problems.append({"checkpoint_extra": extra.get("seed_namespace_run_id"), "rule": rule})
    if result is not None and result.get("seed_namespace_run_id") not in (None, rule):
        problems.append({"result": result.get("seed_namespace_run_id"), "rule": rule})
    if (conf.get("provenance") or {}).get("resume"):
        problems.append("the source is itself a resumed run but records no namespace")
    return (None if problems else rule), LEGACY_NAMESPACE, problems


def load_resume_source(
    resume_run: Path,
    start_stage: int,
    curriculum: Curriculum,
    method_name: str,
    method_kwargs: dict | None,
    raw_policy_cfg: dict,
    train_cfg: TrainConfig,
    seed: int,
    expected_sha256: str | None = None,
    device: str = "cpu",
    rebuild_memory: bool = False,
) -> ResumeSource:
    """Load and verify ``checkpoints/stage{K-1}.pt`` of ``resume_run`` (``K = start_stage``).

    ``rebuild_memory`` (GPM, :data:`REBUILD_START_STAGE` only): the method may differ from the
    source's in ``eps_later`` alone, which no trained stage before ``K`` depended on; the memory
    after task ``K-1`` is then rebuilt at this run's threshold (:func:`restore_for_rebuild`,
    :func:`capture_for_rebuild`).

    Refuses (``ValueError``, every problem listed) unless the source's first ``K`` curriculum
    stages equal this curriculum's, its method and kwargs, recipe (except
    :data:`RESUME_TRAIN_EXEMPT`), policy config and seed equal this run's, the checkpoint is the
    end of stage ``K-1`` of that task (and has ``expected_sha256`` if given), its stats match the
    source's ``stats.json``, every method artifact it names is on disk with its recorded
    SHA-256, and every stage before ``K`` has its evaluation file. The seed namespace is the
    source's, so a resumed run keeps the source's pairing even under an extended curriculum.
    """
    from omegaconf import OmegaConf

    from flowcl.train.checkpoint import load_checkpoint

    resume_run = Path(resume_run)
    K = int(start_stage)
    if not 1 <= K < len(curriculum.stages):
        raise ValueError(f"start_stage must lie in 1..{len(curriculum.stages) - 1}, got {K}")
    conf = OmegaConf.to_container(OmegaConf.load(resume_run / "config.yaml"), resolve=True)
    checkpoint = resume_run / "checkpoints" / f"stage{K - 1}.pt"
    sha = file_sha256(checkpoint)
    problems: dict = {}
    if expected_sha256 is not None and sha != expected_sha256:
        problems["checkpoint_sha256"] = (sha, expected_sha256)

    src_tasks = [_stage_identity(t) for t in conf["curriculum"]["tasks"]]
    own_tasks = [_stage_identity(st.record()) for st in curriculum.stages]
    if len(src_tasks) < K or src_tasks[:K] != own_tasks[:K]:
        problems["curriculum"] = {"source": src_tasks[:K], "this": own_tasks[:K]}
    src_method = {k: v for k, v in conf["method"].items() if k != "display_name"}
    own_method = {"name": method_name, **(method_kwargs or {})}
    method_difference = None
    if rebuild_memory:
        differing = sorted(k for k in set(src_method) | set(own_method) if src_method.get(k) != own_method.get(k))
        method_difference = {k: [src_method.get(k), own_method.get(k)] for k in differing}
        if K != REBUILD_START_STAGE:
            problems["rebuild_memory"] = (f"only at start stage {REBUILD_START_STAGE}: stage 1 trained under task 0's "
                                          f"memory alone, which eps_later never changes (got {K})")
        if method_name != "gpm" or any(src_method.get(k) is not None or own_method.get(k) is not None
                                       for k in ("new_energy_fraction", "allocation_rule", "capacity_schedule")):
            problems["rebuild_memory_method"] = "plain GPM (eps, eps_later) only"
        if set(differing) - {"eps_later"}:
            problems["method"] = {"source": src_method, "this": own_method,
                                  "differing": differing, "allowed": ["eps_later"]}
    elif src_method != own_method:
        problems["method"] = {"source": src_method, "this": own_method}
    if conf.get("seed") != seed:
        problems["seed"] = (conf.get("seed"), seed)
    defaults = {f.name: f.default for f in dataclasses.fields(TrainConfig)}
    own_train = vars(train_cfg)
    train_diff = {
        k: (conf["train"].get(k, defaults.get(k)), own_train.get(k))
        for k in set(conf["train"]) | set(own_train)
        if k not in RESUME_TRAIN_EXEMPT and conf["train"].get(k, defaults.get(k)) != own_train.get(k)
    }
    if train_diff:
        problems["train"] = train_diff

    loaded = load_checkpoint(checkpoint, device=device)
    payload, extra = loaded.payload, loaded.payload.get("extra", {})
    if payload.get("stage") != K - 1 or payload.get("task_key") != curriculum.stages[K - 1].task_key:
        problems["checkpoint_stage"] = (payload.get("stage"), payload.get("task_key"))
    if dict(payload["policy_config"]) != dict(raw_policy_cfg):
        problems["policy_config"] = "the checkpoint's policy config differs from this run's"
    result_path = resume_run / "result.json"
    result_payload = json.loads(result_path.read_text()) if result_path.is_file() else None
    namespace, namespace_from, namespace_problems = resolve_source_namespace(conf, payload, extra, result_payload)
    if namespace_problems:
        problems["namespace"] = namespace_problems
    src_stats = NormalizationStats.load(resume_run / "stats.json")
    if src_stats.fingerprint() != loaded.stats.fingerprint():
        problems["stats"] = (src_stats.fingerprint(), loaded.stats.fingerprint())
    for art in extra.get("method_artifacts", []):
        path = resume_run / art["path"]
        if not path.is_file() or file_sha256(path) != art["sha256"]:
            problems.setdefault("method_artifacts", []).append(art["path"])

    recorded = result_payload["stages"] if result_payload is not None else None
    # A run that stopped before writing result.json: its per-stage record files, if it writes
    # them (then every completed stage must have one); else, an older run, minimal entries.
    record_files = sorted((resume_run / "train").glob("stage*_record.json"))
    if recorded is not None:
        stage_records_from = "result.json"
    elif record_files:
        stage_records_from = "stage record files"
    else:
        stage_records_from = "minimal entries (interrupted run without stage records)"
    evaluations, stage_dicts = {}, []
    for k in range(K):
        path = resume_run / "eval" / f"stage{k}.json"
        if not path.is_file():
            problems.setdefault("evaluations", []).append(str(path))
            continue
        report = EvaluationReport.load(path)
        if (report.stage != k or report.seed_namespace_run_id not in (None, namespace)
                or report.run_id != namespace):
            problems.setdefault("evaluations", []).append(
                f"{path}: stage {report.stage}, run_id {report.run_id}, namespace {report.seed_namespace_run_id}")
        evaluations[k] = report
        record_path = stage_record_path(resume_run, k)
        if recorded is not None and k < len(recorded):
            entry = dict(recorded[k])
            if entry.get("task_key") != curriculum.stages[k].task_key:
                problems.setdefault("result_stages", []).append(k)
            if record_path.is_file():  # both written from the same record: they must agree
                on_disk = dict(json.loads(record_path.read_text()))
                if {k_: v for k_, v in on_disk.items() if k_ != "imported_from"} != \
                        {k_: v for k_, v in entry.items() if k_ != "imported_from"}:
                    problems.setdefault("stage_records", []).append(f"{record_path} differs from result.json")
        elif record_files:
            if not record_path.is_file():
                problems.setdefault("stage_records", []).append(f"{record_path} missing")
                continue
            entry = dict(json.loads(record_path.read_text()))
            if entry.get("stage") != k or entry.get("task_key") != curriculum.stages[k].task_key:
                problems.setdefault("stage_records", []).append(f"{record_path}: stage {entry.get('stage')}, "
                                                                f"task {entry.get('task_key')}")
        else:  # an interrupted run from before the record files existed
            entry = {"stage": k, "task_key": curriculum.stages[k].task_key,
                     "n_demos": curriculum.stages[k].n_demos,
                     "checkpoint": str(resume_run / "checkpoints" / f"stage{k}.pt"),
                     "evaluation": report.as_dict()}
        entry["imported_from"] = str(resume_run)  # always the immediate source
        stage_dicts.append(entry)
    if problems:
        raise ValueError(f"cannot resume {resume_run} at stage {K}: {problems}")
    return ResumeSource(run=resume_run, start_stage=K, checkpoint=checkpoint, sha256=sha,
                        loaded=loaded, namespace=namespace, evaluations=evaluations,
                        stage_dicts=stage_dicts, namespace_from=namespace_from,
                        stage_records_from=stage_records_from, method_difference=method_difference)


def _stage_identity(record: dict) -> tuple:
    """A recorded stage as resume compares it; configs written before co-training default."""
    return (record["task_key"], record["n_demos"], tuple(record.get("co_train") or ()),
            int(record.get("steps_factor", 1)))


def restore_for_rebuild(method, source: ResumeSource) -> dict:
    """GPM's state before the memory rebuild of a ``rebuild_memory`` resume at stage ``K``: the
    memory after task ``K-2`` from the source (its stage record's SHA-256; built at ``eps`` alone,
    so ``eps_later`` is not compared) and the ``memory_extended`` flags before task ``K-1``.
    Returns what the rebuild needs: the source's memory after task ``K-1`` with its SHA-256 (from
    the resumed checkpoint), its ``eps_later`` and run id. CPU only."""
    K = source.start_stage
    prev, last = K - 2, K - 1
    extra = source.loaded.payload.get("extra", {})
    prev_arts = {a["path"]: a["sha256"] for a in source.stage_dicts[prev].get("method_artifacts") or []}
    last_arts = {a["path"]: a["sha256"] for a in extra.get("method_artifacts") or []}
    prev_key, last_key = f"method/memory_task{prev}.pt", f"method/memory_task{last}.pt"
    if prev_key not in prev_arts or last_key not in last_arts:
        raise ValueError(f"cannot rebuild: the source names no {prev_key} (stage {prev} record) or no {last_key} "
                         f"(stage {last} checkpoint)")
    method.restore_memory(source.run / prev_key, prev_arts[prev_key], method_run_id=extra.get("method_run_id"),
                          task_idx=prev, eps_later_unused=True)
    state = extra.get("method_state") or {}
    method.memory_extended = {int(k): bool(v) for k, v in (state.get("memory_extended") or {}).items()
                              if int(k) < last}
    difference = source.method_difference or {}
    source_eps_later = (difference["eps_later"][0] if "eps_later" in difference
                        else getattr(method, "eps_later", None))
    return {"restored_memory": prev_key, "restored_sha256": prev_arts[prev_key],
            "source_memory": str(source.run / last_key), "source_memory_sha256": last_arts[last_key],
            "source_method_run_id": extra.get("method_run_id"), "source_eps_later": source_eps_later,
            "eps_later": getattr(method, "eps_later", None)}


def rebuild_capture_precision(source: ResumeSource, task_idx: int, task_key: str, amp: bool, device) -> tuple:
    """The precision in which the source first encoded task ``task_idx``'s instruction, which its
    end-of-task memory capture then used (the frozen text encoder caches the first encoding):
    a resumed source's warm-up record if it was resumed at or before ``task_idx``; fp32 if any
    earlier evaluation ran (it, or the seen-only warm-up after it, encodes every task in fp32);
    else the task's own first training step, AMP when ``amp`` on CUDA. Returns ``(precision, why)``."""
    resume_path = Path(source.run) / "resume.json"
    if resume_path.is_file():
        record = json.loads(resume_path.read_text())
        if int(record.get("start_stage", 10**9)) <= task_idx:
            entry = (record.get("text_cache") or {}).get(task_key)
            if entry is None:
                raise ValueError(f"{resume_path} records no text-cache precision for {task_key}")
            return entry["precision"], f"warmed by the source's own resume ({resume_path})"
    for k in range(task_idx):
        if source.evaluations[k].tasks:
            return "fp32", f"the source evaluated after stage {k}, which encodes every task in fp32"
    if amp and torch.device(device).type == "cuda":
        return "amp", "no earlier evaluation: first encoded inside its own AMP training step"
    return "fp32", "no earlier evaluation: first encoded inside its own fp32 training step"


def capture_for_rebuild(policy, method, source: ResumeSource, plan: dict, curriculum: Curriculum,
                        spec: EmbodimentSpec, stats, dataset_dir, train_cfg: TrainConfig, seed_ns: str,
                        run_id: str, install: bool) -> tuple[dict, object]:
    """The rebuild of the memory after task ``K-1`` (:meth:`GPM.rebuild_last_memory`) on the
    source's end-of-task weights, with the instruction cached as the source first encoded it
    (:func:`rebuild_capture_precision`) and stage ``K-1``'s training dataset; the text cache is
    cleared afterwards, so the caller warms it exactly as a plain resume does. Returns
    ``(report, context)``; installs the new memory only if ``install`` and the check passes."""
    from flowcl.methods.base import TaskContext

    last = source.start_stage - 1
    stage = curriculum.stages[last]
    if stage.is_joint or len(stage.train_refs) != 1:
        raise ValueError("the memory rebuild needs a single-task stage")
    ref = stage.train_refs[0]
    precision, why = rebuild_capture_precision(source, last, stage.task_key, train_cfg.amp, train_cfg.device)
    policy.text_encoder.clear_cache()
    text = ref.language if ref.suite == "piper" else _read_language(ref, dataset_dir)
    device_type = torch.device(train_cfg.device).type
    with torch.no_grad(), torch.autocast(device_type=device_type, enabled=precision == "amp"):
        policy.text_encoder([text])
    dataset = build_dataset(list(stage.train_refs), spec, stats, n_demos=stage.n_demos, dataset_dir=dataset_dir)
    context = TaskContext(task_key=stage.task_key, dataset=dataset, device=train_cfg.device,
                          seed_namespace_run_id=seed_ns, method_run_id=run_id, batch_size=int(train_cfg.batch_size))
    report = method.rebuild_last_memory(
        policy, last, context, source_memory=plan["source_memory"], source_sha256=plan["source_memory_sha256"],
        source_eps_later=plan["source_eps_later"], source_method_run_id=plan["source_method_run_id"], install=install)
    report["capture_text_cache"] = {stage.task_key: {"text": text, "precision": precision, "why": why}}
    report["dataset_windows"] = len(dataset)
    policy.text_encoder.clear_cache()
    del dataset
    # save_artifacts needs the ids only: drop the dataset with the frozen context's other fields kept.
    return report, dataclasses.replace(context, dataset=None)


def _read_language(ref, dataset_dir) -> str:
    from flowcl.data.libero_adapter import read_task_metadata

    return read_task_metadata(ref.demo_path(dataset_dir)).language


def warm_runner_text_cache(policy, curriculum: Curriculum, dataset_dir, device, amp: bool) -> dict:
    """Recreate the runner's text-encoder cache at a stage boundary (for a resumed run).

    The frozen text encoder caches each instruction in the precision active when it is first
    encoded (:class:`flowcl.models.encoders.CachedTextEncoder`). In the runner, T1's instruction
    is first encoded inside T1's (AMP, if ``amp``) training step, and a joint stage 0's every
    train instruction by :func:`warm_joint_stage_cache` before it trains (AMP too); every other
    task's is first encoded in fp32 by the evaluation after stage 0, which covers every task. The
    instructions are the demo files' own (:func:`flowcl.data.libero_adapter.read_task_metadata`),
    one string per call, as :func:`flowcl.experiments.low_update.warm_runner_cache` does.
    """
    from flowcl.data.libero_adapter import read_task_metadata

    device_type = torch.device(device).type
    first = set(r.task_key for r in curriculum.stages[0].train_refs)
    order = [*curriculum.stages[0].train_refs,
             *(r for r in curriculum.eval_refs if r.task_key not in first)]
    state = {}
    for ref in order:
        # A Piper cache is not a LIBERO demo file: its instruction is the registry task's (verified with the cache).
        text = ref.language if ref.suite == "piper" else read_task_metadata(ref.demo_path(dataset_dir)).language
        task_amp = bool(amp and ref.task_key in first and device_type == "cuda")
        with torch.no_grad(), torch.autocast(device_type=device_type, enabled=task_amp):
            policy.text_encoder([text])
        state[ref.task_key] = {"text": text, "precision": "amp" if task_amp else "fp32"}
    return state


def rebuild_runner_text_cache(policy, curriculum_name: str, device, amp: bool, dataset_dir=None) -> dict:
    """The runner's text cache on a freshly loaded policy, for evaluating a checkpoint as the run did.

    A loaded checkpoint starts with an empty cache, so a standalone evaluation encodes every
    instruction in fp32, while the run's own evaluations used T1's instruction as first encoded
    inside T1's AMP training step. :func:`warm_runner_text_cache` recreates the run's cache (the
    stage-0 train instructions under AMP when ``amp`` on CUDA, every other evaluated task in
    fp32); returns ``{task_key: {"text", "precision"}}``. Refuses a cache that is not fresh.
    """
    from flowcl.data.curriculum import load_curriculum

    if policy.text_encoder._cache:
        raise RuntimeError("the text cache is not fresh; rebuild it before any instruction is encoded")
    return warm_runner_text_cache(policy, load_curriculum(curriculum_name), dataset_dir, device, amp=amp)


def seen_eval_refs(curriculum: Curriculum, stage: int) -> tuple:
    """A3: the tasks trained through ``stage`` (every completed stage's own and co-trained tasks),
    in ``eval_refs`` order."""
    seen = {r.task_key for s in curriculum.stages[: stage + 1] for r in s.train_refs}
    return tuple(r for r in curriculum.eval_refs if r.task_key in seen)


def warm_unseen_text_cache(policy, curriculum: Curriculum, dataset_dir) -> dict:
    """Encode every evaluation task's instruction in fp32, one string per call, as the default
    stage-0 evaluation does; instructions already cached (stage 0's own) are left as they are.

    Used after a seen-only (A3) stage-0 evaluation, so the cache, and with it training, matches a
    run that evaluated every task. The instructions are the demo files' own, as in
    :func:`warm_runner_text_cache`.
    """
    from flowcl.data.libero_adapter import read_task_metadata

    device_type = next(policy.parameters()).device.type
    state = {}
    for ref in curriculum.eval_refs:
        text = read_task_metadata(ref.demo_path(dataset_dir)).language
        before = policy.text_encoder.cache_stats["misses"]
        with torch.no_grad(), torch.autocast(device_type=device_type, enabled=False):
            policy.text_encoder([text])
        state[ref.task_key] = {"text": text,
                               "encoded": "fp32" if policy.text_encoder.cache_stats["misses"] > before
                               else "already cached"}
    return state


def warm_joint_stage_cache(policy, stage, dataset_dir, device, amp: bool) -> dict:
    """Encode a joint stage's train instructions before it trains, one string per call.

    Without this the first training step would encode the not-yet-cached instructions of a
    joint stage in one batched call, in the order the first batch happens to hold them, under
    AMP: a cache state no later process could rebuild exactly. Instructions already cached
    (encoded by an earlier evaluation) are left as they are. Returns ``{task_key: {"text",
    "precision"}}`` for the instructions this call encoded.
    """
    from flowcl.data.libero_adapter import read_task_metadata

    device_type = torch.device(device).type
    task_amp = bool(amp and device_type == "cuda")
    encoded = {}
    for ref in stage.train_refs:
        text = read_task_metadata(ref.demo_path(dataset_dir)).language
        if text in policy.text_encoder._cache:
            continue
        with torch.no_grad(), torch.autocast(device_type=device_type, enabled=task_amp):
            policy.text_encoder([text])
        encoded[ref.task_key] = {"text": text, "precision": "amp" if task_amp else "fp32"}
    return encoded


def stage_train_config(train_cfg: TrainConfig, stage) -> TrainConfig:
    """The stage's recipe: the run's, with ``steps`` multiplied by the stage's ``steps_factor``."""
    if stage.steps_factor == 1:
        return train_cfg
    return dataclasses.replace(train_cfg, steps=int(train_cfg.steps) * int(stage.steps_factor))


def method_stage_config(train_cfg: TrainConfig, method, stage_idx: int) -> TrainConfig:
    """The stage's recipe with the method's own learning rate for it, if it sets one (``stage_lr``;
    LoRA's adapters from Task 2 on). A method without the hook, or returning ``None``, keeps the recipe's."""
    hook = getattr(method, "stage_lr", None)
    lr = hook(stage_idx) if hook is not None else None
    return train_cfg if lr is None else dataclasses.replace(train_cfg, lr=float(lr))


def task_samples(dataset) -> dict[str, int]:
    """Training samples (timesteps) per task in a dataset: its exposure under uniform sampling."""
    out: dict[str, int] = {}
    for episode in dataset.episodes:
        out[episode.task_id] = out.get(episode.task_id, 0) + int(episode.length)
    return out


def method_label(method, method_name: str) -> str:
    """The variant-specific name used in run ids and reports (e.g. ``gpm_projected_adam``)."""
    return getattr(method, "display_name", None) or method_name


def stage_identity_check(checkpoint: Path, reference_run: Path | None, stage: int,
                         reference_checkpoint: Path | None = None) -> dict:
    """Every state-dict tensor of this stage must equal the reference run's, bit for bit.

    For a variant that is identical to a reference run up to some stage by construction
    (e.g. the adaptive GPM target equals eps at T1, so stages 0-1 match the plain GPM
    run). Unlike :func:`t1_pairing_check` this is exact: training here is deterministic
    (a crashed and rerun GPM run reproduced its checkpoints bitwise). Method-agnostic.

    ``reference_checkpoint`` names the reference file explicitly (e.g. a bracket arm's
    ``checkpoints/final.pt``); otherwise it is ``reference_run/checkpoints/stage{stage}.pt``.
    """
    if reference_checkpoint is not None:
        ref_path = Path(reference_checkpoint)
    elif reference_run is not None:
        ref_path = Path(reference_run) / "checkpoints" / f"stage{stage}.pt"
    else:
        raise ValueError("stage_identity_check needs a reference run or a reference checkpoint")
    if not ref_path.is_file():
        raise FileNotFoundError(f"identity reference checkpoint missing: {ref_path}")
    mine = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
    ref = torch.load(ref_path, map_location="cpu", weights_only=False)["state_dict"]
    shared = sorted(set(mine) & set(ref))
    different = [n for n in shared if not torch.equal(mine[n], ref[n])]
    missing, extra = sorted(set(ref) - set(mine)), sorted(set(mine) - set(ref))
    return {
        "stage": stage,
        "reference_run": str(reference_run) if reference_run is not None else None,
        "reference_checkpoint": str(ref_path),
        "reference_sha256": file_sha256(ref_path),
        "n_tensors": len(shared),
        "n_different": len(different),
        "different": different,
        "missing": missing,
        "extra": extra,
        "passed": not (different or missing or extra),
    }


def t1_pairing_check(
    checkpoint: Path,
    reference_run: Path,
    train_log: TrainLog,
    policy,
    max_rel_diff: float = T1_PAIRING_MAX_REL_DIFF,
) -> dict:
    """Compare this run's stage-0 model with the reference run's (fail-fast pairing guard).

    Methods whose Task 1 is unconstrained train it on the reference's exact stream from
    the same initialisation, so the two stage-0 models should nearly coincide. Bitwise
    equality is not expected (GPU nondeterminism over 30 000 steps), and the reference's
    per-step losses were never stored, so this compares final trainable weights and the
    final / last-50 losses. ``max_rel_diff`` is a judgement that catches a broken pairing
    (wrong stream or init diverges by O(0.1-1)), not a calibrated bound; the measured
    numbers are recorded whatever they are.
    """
    reference_run = Path(reference_run)
    ref_payload = torch.load(
        reference_run / "checkpoints" / "stage0.pt", map_location="cpu", weights_only=False
    )
    mine = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
    ref = ref_payload["state_dict"]
    groups = {f"{e.name}.weight": e.group for e in policy.projectable_layers()}
    trainable = [n for n, p in policy.named_parameters() if p.requires_grad]
    num: dict[str, float] = {}
    den: dict[str, float] = {}
    for name in trainable:
        if name not in ref:
            raise KeyError(f"reference stage-0 checkpoint lacks {name}")
        a, b = mine[name].to(torch.float64), ref[name].to(torch.float64)
        group = groups.get(name, "other")
        num[group] = num.get(group, 0.0) + float(((a - b) ** 2).sum())
        den[group] = den.get(group, 0.0) + float((b**2).sum())
    if sum(den.values()) == 0.0:
        raise ValueError("reference stage-0 trainable weights are all zero; nothing to compare")
    overall = (sum(num.values()) / sum(den.values())) ** 0.5
    ref_stage = json.loads((reference_run / "result.json").read_text())["stages"][0]
    return {
        "reference_run": str(reference_run),
        "rel_weight_diff": overall,
        # A group whose reference norm is zero has no relative difference; its absolute
        # difference is reported instead of a made-up ratio.
        "rel_weight_diff_by_group": {
            g: ((num[g] / den[g]) ** 0.5 if den[g] > 0 else None) for g in num
        },
        "abs_weight_diff_by_group": {g: num[g] ** 0.5 for g in num},
        "final_loss": {"this": train_log.final_loss, "reference": ref_stage["final_loss"]},
        "mean_last_50_loss": {
            "this": train_log.mean_last(50),
            "reference": ref_stage["mean_last_50_loss"],
        },
        "max_rel_diff": max_rel_diff,
        "passed": overall <= max_rel_diff,
    }


@dataclass
class InitCheckpoint:
    """A single-task checkpoint adopted as stage 0 (see :func:`load_init_checkpoint`)."""

    path: Path
    sha256: str
    loaded: object  # flowcl.train.checkpoint.LoadedCheckpoint

    def record(self) -> dict:
        payload = self.loaded.payload
        return {"path": str(self.path), "sha256": self.sha256, "run_id": payload.get("run_id"),
                "task_key": payload.get("task_key"), "stats_fingerprint": self.loaded.stats.fingerprint()}


def load_init_checkpoint(path: Path, curriculum: Curriculum, spec: EmbodimentSpec, raw_policy_cfg: dict,
                         device: str = "cpu") -> InitCheckpoint:
    """Load a trained single-task checkpoint (e.g. a gate0 ``final.pt``) to stand in for stage 0.

    Refuses (``ValueError``, every problem listed) unless its task is the curriculum's first, stage 0
    trains one task, its policy config equals this run's and its embodiment equals ``spec``. Its stats
    are checked against :func:`fit_stats` on stage 0 by the runner, before any run directory exists.
    """
    from flowcl.train.checkpoint import load_checkpoint

    path = Path(path)
    loaded = load_checkpoint(path, device=device)
    payload = loaded.payload
    first = curriculum.stages[0]
    problems: dict = {}
    if len(curriculum.stages) < 2:
        problems["curriculum"] = "an adopted stage 0 needs at least one stage to train after it"
    if first.is_joint:
        problems["stage0"] = "stage 0 is a joint stage; only a single-task stage can be adopted"
    if payload.get("task_key") != first.task_key:
        problems["task_key"] = (payload.get("task_key"), first.task_key)
    if dict(payload["policy_config"]) != dict(raw_policy_cfg):
        problems["policy_config"] = "the checkpoint's policy config differs from this run's"
    if loaded.spec.to_dict() != spec.to_dict():
        problems["embodiment"] = (loaded.spec.name, spec.name)
    if problems:
        raise ValueError(f"cannot adopt {path} as stage 0: {problems}")
    return InitCheckpoint(path=path, sha256=file_sha256(path), loaded=loaded)


def adopt_stage0(run: RunHandle, init: InitCheckpoint, curriculum: Curriculum, spec: EmbodimentSpec,
                 stats: NormalizationStats, policy, method, method_name: str, label: str, run_id: str,
                 seed_ns: str, raw_policy_cfg: dict, train_cfg: TrainConfig, dataset_dir: Path | None,
                 probe_every: int | None, probes: list) -> tuple[dict, dict]:
    """Stage 0 without an optimiser step: the adopted checkpoint's weights, then the method's task-0
    hooks on stage 0's training demos (GPM: the memory capture; seq_ft: nothing), its artifacts,
    ``checkpoints/stage0.pt`` (bitwise the adopted weights, checked), an empty ``eval/stage0.json``
    and the stage record, so the run is resumable at stage 1 like any other.

    Returns ``(stage record, identity check)``; extends ``probes`` with stage 0's probe batches.
    """
    from flowcl.methods.base import TaskContext

    stage = curriculum.stages[0]
    assert_frozen(stats, embodiment=spec.name, first_task_id=curriculum.first_task_key,
                  expected_fingerprint=stats.fingerprint())
    print(f"\n[flowcl] === {run_id} stage 0 (adopted, not trained): {stage.task_key} from {init.path} ===",
          flush=True)
    dataset = build_dataset(list(stage.train_refs), spec, stats, n_demos=stage.n_demos, dataset_dir=dataset_dir)
    context = TaskContext(task_key=stage.task_key, dataset=dataset, device=train_cfg.device,
                          seed_namespace_run_id=seed_ns, method_run_id=run_id, batch_size=int(train_cfg.batch_size))
    window = PeakWindow(train_cfg.device).start()
    started = time.perf_counter()
    method.on_task_start(policy, 0, context=context)
    method.on_task_end(policy, 0, context=context)
    hooks_s = time.perf_counter() - started
    peak = window.stop()
    windows = getattr(method, "capture_windows", {}).get(0)
    print(f"[flowcl] stage 0 hooks {hooks_s:.1f} s over {len(dataset)} windows"
          + (f" (memory capture visited {windows})" if windows is not None else ""), flush=True)

    artifact_paths = method.save_artifacts(run.subdir("method"), 0, context=context)
    method_artifacts = [{"path": str(Path(p).relative_to(run.path)), "sha256": file_sha256(p)}
                        for p in artifact_paths]
    checkpoint = save_checkpoint(
        run.subdir("checkpoints") / "stage0.pt", policy=policy, policy_config=raw_policy_cfg, spec=spec,
        stats=stats, run_id=run_id, stage=0, task_key=stage.task_key,
        extra={"method": label, "method_registry_name": method_name, "method_run_id": run_id,
               "seed_namespace_run_id": seed_ns, "curriculum": curriculum.name,
               "method_state": method.state_dict(), "method_artifacts": method_artifacts,
               "final_loss": None, "init_checkpoint": init.record()},
    )
    identity = stage_identity_check(checkpoint, None, 0, reference_checkpoint=init.path)
    atomic_write_text(run.artifact("identity_stage0.json"), json.dumps(identity, indent=2) + "\n")
    print(f"[flowcl] identity vs {init.path}: {identity['n_different']} of {identity['n_tensors']} tensors differ",
          flush=True)
    if not identity["passed"]:
        raise RuntimeError(f"the adopted stage 0 is not the init checkpoint's weights: {identity['n_different']} "
                           f"tensors differ (missing {len(identity['missing'])}, extra {len(identity['extra'])})")

    probe_repeat = None
    if probe_every:
        from flowcl.train.probe_loss import make_probe_batch, probe_losses

        new = [make_probe_batch(dataset, ref.task_key, seed_ns, policy, int(train_cfg.batch_size))
               for ref in stage.train_refs]
        probes.extend(new)
        # The same fixed batch on the same weights twice: the probe's baseline must reproduce.
        probe_repeat = [probe_losses(policy, new, train_cfg.device, train_cfg.amp) for _ in range(2)]
        print(f"[flowcl] stage 0 probe loss (twice, unchanged weights): {probe_repeat}", flush=True)

    evaluation = EvaluationReport(run_id=seed_ns, stage=0)
    evaluation.method_run_id = run_id
    evaluation.seed_namespace_run_id = seed_ns
    evaluation.save(run.subdir("eval") / "stage0.json")
    record = {
        "stage": 0,
        "task_key": stage.task_key,
        "n_demos": stage.n_demos,
        "dataset_size": len(dataset),
        "final_loss": None,
        "mean_last_50_loss": None,
        "steps": 0,
        "train_wall_clock_s": 0.0,
        "trainable_params": None,
        "train_config": None,
        "checkpoint": str(checkpoint),
        "method_artifacts": method_artifacts,
        "evaluation": evaluation.as_dict(),
        "init_checkpoint": init.record(),
        "adoption": {"hooks_wall_clock_s": hooks_s, "capture_windows": windows,
                     "probe_repeat": probe_repeat},
        "peak_gpu": {"train_allocated_bytes": peak[0], "train_reserved_bytes": peak[1],
                     "eval_allocated_bytes": None, "eval_reserved_bytes": None},
        "imported_from": str(init.path),
    }
    write_stage_record(run, record)
    del dataset
    return record, identity


def run_continual(
    curriculum: Curriculum,
    method_name: str,
    spec: EmbodimentSpec,
    policy_config: str | Path | dict,
    train_cfg: TrainConfig,
    eval_cfg: EvalConfig,
    method_kwargs: dict | None = None,
    seed: int = 0,
    bootstrap: dict | None = None,
    dataset_dir: Path | None = None,
    results_root: Path | None = None,
    pretrained: bool = True,
    exist_ok: bool = True,
    evaluate: bool = True,
    single_task_baseline: bool = False,
    require_clean_tree: bool = False,
    t1_reference_run: Path | None = None,
    t1_pairing_max_rel_diff: float = T1_PAIRING_MAX_REL_DIFF,
    identity_reference_run: Path | None = None,
    identity_stages: tuple[int, ...] = (),
    identity_reference_checkpoints: dict[int, Path] | None = None,
    resume_run: Path | None = None,
    start_stage: int = 0,
    resume_sha256: str | None = None,
    eval_unseen: bool = True,
    probe_every: int | None = None,
    check_resume_only: bool = False,
    init_checkpoint: Path | None = None,
    rebuild_memory: bool = False,
    rebuild_check_out: Path | None = None,
) -> ContinualResult | dict:
    """Train one policy through ``curriculum`` under ``method_name``.

    Args:
        curriculum: Ordered task sequence (§5).
        method_name: Key into :data:`flowcl.methods.base.METHOD_REGISTRY`.
        method_kwargs: Method hyperparameters, from ``configs/method/<name>.yaml``.
        seed: Resolved seed. Note it does **not** feed the evaluation initial states,
            which derive from ``(run_id, task_key, episode_idx)`` (§8.3).
        evaluate: Set False to exercise the training path without a GL context. The
            retention matrix is then empty and no metric can be computed, which is
            correct: there is no such thing as a rollout-free success rate.
        single_task_baseline: Load the Gate 0 single-task references and write FWT
            (raises if they are missing).
        require_clean_tree: Refuse to start on a ``-dirty`` git tree (final Stage A
            runs need clean, committed provenance).
        t1_reference_run: Run directory to compare the stage-0 model against
            (:func:`t1_pairing_check`); the run stops there if the check fails.
        identity_reference_run: Run directory whose checkpoints this run must equal
            exactly at ``identity_stages`` (:func:`stage_identity_check`); checked right
            after each listed stage's checkpoint, before evaluation, and the run stops
            on a mismatch.
        identity_reference_checkpoints: ``stage -> checkpoint file`` this run must equal
            exactly at that stage (e.g. a bracket arm's ``final.pt``); checked like
            ``identity_reference_run``, and takes precedence for a stage listed in both.
        resume_run, start_stage: Resume at a stage boundary: start from
            ``resume_run/checkpoints/stage{start_stage-1}.pt`` (verified by
            :func:`load_resume_source`, against ``resume_sha256`` if given), restore the
            method's state from that checkpoint's artifacts
            (``method.restore_state``), recreate the runner's text cache
            (:func:`warm_runner_text_cache`), import the earlier stages' evaluations, and
            train stages ``start_stage..``. The run keeps the source's seed namespace and
            frozen stats. It recovers stage boundaries only: a stage that crashed is rerun.
        check_resume_only: With ``resume_run``: run every resume check under this exact
            recipe (the source loaded on CPU), create nothing, and return the resume record
            (namespace and its origin included) as a dict.
        init_checkpoint: A trained single-task checkpoint of stage 0's task (e.g. a gate0
            ``final.pt``) that stands in for stage 0 instead of training it
            (:func:`load_init_checkpoint`, :func:`adopt_stage0`): its weights and its stats,
            which must equal :func:`fit_stats` on stage 0, then the method's task-0 hooks
            (GPM's memory). Training starts at stage 1. Without evaluation only, and not with
            ``resume_run`` or ``t1_reference_run``.
        rebuild_memory: With ``resume_run`` at stage :data:`REBUILD_START_STAGE`, a GPM source that
            differs only in ``eps_later``: restore the source's task-0 memory, rebuild the memory
            after task 1 at this run's threshold on the source's weights (refused unless the
            rebuild at the source's own threshold reproduces its stored memory), save it, and
            record the check in ``memory_rebuild.json`` and ``resume.json``.
        rebuild_check_out: With ``rebuild_memory``: do that capture and check on the GPU, write the
            validation report (git commit, source SHAs, thresholds) to this path, create no run.

    Every completed stage also writes ``train/stage{K}_record.json`` (its result.json record,
    after its checkpoint and evaluation), and a resumed run writes one for each imported stage,
    so an interrupted run can be resumed with its full stage metadata.

    Seeding: every stream derives from :func:`seed_namespace_run_id`, not from this
    run's id; both ids are recorded in the config, checkpoints, eval files and result.

    Per-stage order (a checkpoint never references an artifact that does not exist)::

        train (ends with on_task_end) -> save_artifacts -> sha256 -> save_checkpoint
        -> [stage 0: T1 pairing check] -> [identity check] -> evaluate

    Returns:
        A :class:`ContinualResult` whose artifacts are already on disk.
    """
    from flowcl.methods.base import build_method

    from flowcl.methods.base import TaskContext

    if probe_every is not None and int(probe_every) < 1:
        raise ValueError(f"probe_every must be a positive step count, got {probe_every}")
    if not eval_unseen and single_task_baseline:
        raise ValueError("FWT needs every task evaluated before it is trained (R[j-1][j]); seen-only "
                         "evaluation (eval_unseen=False) cannot compute it, so --single-task-baseline is refused")

    if init_checkpoint is not None:
        clash = [name for name, given in (("resume_run", resume_run is not None),
                                          ("t1_reference_run", t1_reference_run is not None),
                                          ("evaluate", evaluate), ("check_resume_only", check_resume_only)) if given]
        if clash:
            raise ValueError(f"init_checkpoint adopts stage 0 untrained; it cannot go with {clash}")

    if rebuild_memory and resume_run is None:
        raise ValueError("rebuild_memory needs resume_run")
    if rebuild_check_out is not None and (not rebuild_memory or check_resume_only):
        raise ValueError("rebuild_check_out needs rebuild_memory and not check_resume_only")

    if require_clean_tree and not check_resume_only and rebuild_check_out is None:  # a check creates nothing
        sha = git_sha()
        if sha.endswith("-dirty"):
            raise RuntimeError(
                f"working tree is dirty ({sha}); final runs need clean, committed "
                "provenance. Commit first, or pass --allow-dirty (recorded)."
            )

    method = build_method(method_name, **(method_kwargs or {}))
    label = method_label(method, method_name)
    run_id = continual_run_id(label, curriculum.name, seed)
    seed_ns = seed_namespace_run_id(curriculum.name, seed)
    raw_policy_cfg = load_policy_config(policy_config)

    source = None
    if resume_run is not None:
        from flowcl.utils.libero_paths import repo_root

        target = (Path(results_root) if results_root else repo_root() / "results") / run_id
        if target.resolve() == Path(resume_run).resolve():
            raise ValueError(f"a resumed run must not write into its source ({resume_run})")
        source = load_resume_source(resume_run, start_stage, curriculum, method_name, method_kwargs,
                                    raw_policy_cfg, train_cfg, seed, expected_sha256=resume_sha256,
                                    device="cpu" if check_resume_only else train_cfg.device,
                                    rebuild_memory=rebuild_memory)
        seed_ns = source.namespace  # the source's pairing, also under an extended curriculum
        if not isinstance(seed_ns, str) or not seed_ns:  # before any directory exists
            raise ValueError(f"cannot resume {resume_run}: no seed namespace ({seed_ns!r})")
        if check_resume_only:
            extra_record = {"memory_rebuild_plan": restore_for_rebuild(method, source)} if rebuild_memory else {}
            return {"run_id": run_id, "target": str(target), "would_create": not target.exists(),
                    **source.record(), **extra_record}
        if rebuild_check_out is not None:
            curriculum.assert_consistent(dataset_dir)
            plan = restore_for_rebuild(method, source)
            policy = source.loaded.policy.to(torch.device(train_cfg.device))
            report, _ = capture_for_rebuild(policy, method, source, plan, curriculum, spec, source.loaded.stats,
                                            dataset_dir, train_cfg, seed_ns, run_id, install=False)
            report = {"run_id": run_id, "git_sha": git_sha(), "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                      "source_run": str(source.run), "source_checkpoint": str(source.checkpoint),
                      "source_checkpoint_sha256": source.sha256, "namespace": seed_ns,
                      "method": {"name": method_name, **(method_kwargs or {})}, "plan": plan, **report}
            out = Path(rebuild_check_out)
            out.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_text(out, json.dumps(report, indent=2) + "\n")
            return report
    elif start_stage:
        raise ValueError("start_stage needs resume_run")
    elif check_resume_only:
        raise ValueError("check_resume_only needs resume_run")

    init = None
    init_stats = None
    if init_checkpoint is not None:  # verified before any run directory exists
        init = load_init_checkpoint(init_checkpoint, curriculum, spec, raw_policy_cfg, device=train_cfg.device)
        curriculum.assert_consistent(dataset_dir)
        first = curriculum.stages[0]
        init_stats = fit_stats(first.ref, spec, n_demos=first.n_demos, dataset_dir=dataset_dir)
        if init_stats.fingerprint() != init.loaded.stats.fingerprint():
            raise ValueError(
                f"cannot adopt {init_checkpoint} as stage 0: its stats ({init.loaded.stats.fingerprint()}) are not "
                f"fit_stats on {first.task_key} with {first.n_demos} demos ({init_stats.fingerprint()})")

    run = create_run(
        run_id=run_id,
        cfg={
            "run_id": run_id,
            "method_run_id": run_id,
            "seed_namespace_run_id": seed_ns,
            "seed": seed,
            "method": {"name": method_name, "display_name": label, **(method_kwargs or {})},
            "provenance": {
                "require_clean_tree": require_clean_tree,
                "t1_reference_run": str(t1_reference_run) if t1_reference_run else None,
                "t1_pairing_max_rel_diff": t1_pairing_max_rel_diff,
                "single_task_baseline": single_task_baseline,
                "identity_reference_run": (
                    str(identity_reference_run) if identity_reference_run else None
                ),
                "identity_stages": list(identity_stages),
                "identity_reference_checkpoints": {
                    str(k): str(v) for k, v in (identity_reference_checkpoints or {}).items()
                },
                "resume": source.record() if source else None,
            } | ({"init_checkpoint": init.record()} if init else {}),
            "curriculum": {
                "name": curriculum.name,
                "tasks": [s.record() for s in curriculum.stages],
                "description": curriculum.description,
                "expectation": curriculum.expectation,
            },
            "embodiment": spec.to_dict(),
            "policy": raw_policy_cfg,
            "train": {k: v for k, v in vars(train_cfg).items()},
            "eval": {k: v for k, v in vars(eval_cfg).items()}
            | ({} if eval_unseen else {"eval_unseen": False}),
            **({"probe": {"probe_every": int(probe_every), "batch_size": int(train_cfg.batch_size)}}
               if probe_every else {}),
        },
        seed=seed,
        results_root=results_root,
        exist_ok=exist_ok,
    )

    curriculum.assert_consistent(dataset_dir)
    torch.manual_seed(seed)

    if init_stats is not None:
        stats = init_stats  # equal to the adopted checkpoint's, checked above
    elif source is None:
        # §3.3: fit once on task 1, then freeze for the whole curriculum.
        first = curriculum.stages[0]
        stats = fit_stats(
            first.ref, spec, n_demos=first.n_demos, dataset_dir=dataset_dir
        )
    else:
        stats = source.loaded.stats  # the source's frozen task-1 stats, verified above
    stats.save(run.artifact("stats.json"))
    stats_fingerprint = stats.fingerprint()
    print(
        f"[flowcl] {run_id}: stats fitted on {stats.fitted_on_task_id} "
        f"(fingerprint {stats_fingerprint})",
        flush=True,
    )

    resume_record = None
    if init is not None:
        policy = init.loaded.policy
    elif source is None:
        policy = build_policy(raw_policy_cfg, spec, pretrained=pretrained)
    else:
        policy = source.loaded.policy
        if rebuild_memory:
            plan = restore_for_rebuild(method, source)
            report, rebuild_context = capture_for_rebuild(policy, method, source, plan, curriculum, spec, stats,
                                                          dataset_dir, train_cfg, seed_ns, run_id, install=True)
            atomic_write_text(run.artifact("memory_rebuild.json"),
                              json.dumps({"plan": plan, **report}, indent=2) + "\n")
            if not report["passed"]:
                raise RuntimeError(f"the memory rebuild does not reproduce the source's memory at its own threshold: "
                                   f"{report['failures'][:5]} (see {run.artifact('memory_rebuild.json')})")
            paths = method.save_artifacts(run.subdir("method"), source.start_stage - 1, context=rebuild_context)
            restored = {
                **plan,
                "rebuilt_artifacts": [{"path": str(Path(q).relative_to(run.path)), "sha256": file_sha256(q)}
                                      for q in paths],
                "memory_extended": {str(k): v for k, v in method.memory_extended.items()},
                "rebuild": {k: report[k] for k in ("passed", "n_layers", "n_bitwise", "max_projector_rel_diff",
                                                   "source_eps", "eps", "fill_source", "fill_rebuilt", "fill_new",
                                                   "capture_windows", "capture_s", "capture_text_cache")},
            }
        else:
            restored = method.restore_state(source.loaded.payload.get("extra", {}), source.run,
                                            source.start_stage - 1)
        cache = warm_runner_text_cache(policy, curriculum, dataset_dir, train_cfg.device,
                                       amp=train_cfg.amp)
        resume_record = {**source.record(), "method_state": restored, "text_cache": cache}
        atomic_write_text(run.artifact("resume.json"), json.dumps(resume_record, indent=2) + "\n")
        print(f"[flowcl] {run_id}: resumed from {source.checkpoint} (sha256 {source.sha256[:12]}), "
              f"training stages {source.start_stage}..{len(curriculum.stages) - 1}", flush=True)
    policy.to(torch.device(train_cfg.device))
    parameter_report = policy.parameter_report()

    matrix = RetentionMatrix.empty(curriculum.task_keys)
    result = ContinualResult(
        run_id=run_id,
        method=label,
        method_registry_name=method_name,
        seed_namespace_run_id=seed_ns,
        curriculum=curriculum.name,
        seed=seed,
        task_keys=curriculum.task_keys,
        matrix=matrix,
        run=run,
        resume=resume_record,
        eval_unseen=eval_unseen,
        probe_every=probe_every,
    )
    # §5 item 5: fixed probe batches of every task trained so far (built when its stage ends).
    probes: list = []
    if probe_every and source is not None:
        # A resumed run rebuilds the earlier tasks' probe batches from their demos, once: the same
        # demos, stats and probe generator give the batches a full run builds.
        from flowcl.train.probe_loss import make_probe_batch

        for done in curriculum.stages[: source.start_stage]:
            done_dataset = build_dataset(list(done.train_refs), spec, stats, n_demos=done.n_demos,
                                         dataset_dir=dataset_dir)
            probes.extend(make_probe_batch(done_dataset, ref.task_key, seed_ns, policy, int(train_cfg.batch_size))
                          for ref in done.train_refs)
            del done_dataset

    if source is not None:
        for record in source.stage_dicts:  # loss files of imported stages, when the source has them
            entry = record.get("loss_file")
            if entry:
                src = source.run / entry["path"]
                if file_sha256(src) != entry["sha256"]:
                    raise ValueError(f"{src}: sha256 differs from the source's record")
                dst = run.path / entry["path"]
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        for k, report in sorted(source.evaluations.items()):
            shutil.copy2(source.run / "eval" / f"stage{k}.json", run.subdir("eval") / f"stage{k}.json")
            for task_position, task_key in enumerate(curriculum.task_keys):
                entry = report.by_task().get(task_key)
                if entry is not None:
                    matrix.set(k, task_position, entry.estimate.value, entry.n_rollouts)
        for record in source.stage_dicts:
            write_stage_record(run, record)
        result.imported_stages = source.stage_dicts

    if init is not None:
        adopted, identity = adopt_stage0(run, init, curriculum, spec, stats, policy, method, method_name, label,
                                         run_id, seed_ns, raw_policy_cfg, train_cfg, dataset_dir, probe_every, probes)
        result.imported_stages = [adopted]
        result.identity_checks["0"] = identity

    first_stage = source.start_stage if source is not None else (1 if init is not None else 0)
    total_started = time.perf_counter()
    for stage_idx, stage in enumerate(curriculum.stages):
        if stage_idx < first_stage:
            continue
        # The §3.3 stage-boundary assertion. Deliberately before the dataset is built,
        # so a method that refitted stats cannot get as far as training on them.
        assert_frozen(
            stats,
            embodiment=spec.name,
            first_task_id=curriculum.first_task_key,
            expected_fingerprint=stats_fingerprint,
        )

        print(
            f"\n[flowcl] === {run_id} stage {stage_idx}: {stage.task_key} ===",
            flush=True,
        )
        dataset = build_dataset(
            list(stage.train_refs),
            spec,
            stats,
            n_demos=stage.n_demos,
            dataset_dir=dataset_dir,
        )
        joint = None
        if stage.is_joint:
            joint = {
                "train_task_keys": [r.task_key for r in stage.train_refs],
                "steps_factor": stage.steps_factor,
                "task_samples": task_samples(dataset),
                "text_cache": warm_joint_stage_cache(
                    policy, stage, dataset_dir, train_cfg.device, amp=train_cfg.amp
                ),
            }
            print(f"[flowcl] joint stage {stage_idx}: {joint}", flush=True)

        context = TaskContext(
            task_key=stage.task_key,
            dataset=dataset,
            device=train_cfg.device,
            seed_namespace_run_id=seed_ns,
            method_run_id=run_id,
            batch_size=int(train_cfg.batch_size),
        )
        generator = torch.Generator(device="cpu").manual_seed(
            derive_seed(seed_ns, stage.task_key, stage_idx)
        )
        probe_records, probe_hook = [], None
        if probe_every and probes:
            from flowcl.train.probe_loss import probe_losses

            probe_records.append({"step": 0, "losses": probe_losses(policy, probes, train_cfg.device,
                                                                     train_cfg.amp)})

            def probe_hook(step, outputs, _records=probe_records):
                if (step + 1) % int(probe_every) == 0:
                    _records.append({"step": step + 1, "losses": probe_losses(policy, probes, train_cfg.device,
                                                                               train_cfg.amp)})
        train_log = train_one_task(
            policy,
            dataset,
            method_stage_config(stage_train_config(train_cfg, stage), method, stage_idx),
            method=method,
            task_idx=stage_idx,
            generator=generator,
            context=context,
            on_step=probe_hook,
        )

        loss_file = write_loss_file(run, stage_idx, stage.task_key, train_log)
        probe_file = None
        if probe_every:
            from flowcl.train.probe_loss import make_probe_batch

            if probe_records:
                path = run.subdir("train") / f"stage{stage_idx}_probes.json"
                atomic_write_text(path, json.dumps({
                    "stage": stage_idx, "task_key": stage.task_key, "probe_every": int(probe_every),
                    "batch_size": int(train_cfg.batch_size), "tasks": [p.task_key for p in probes],
                    "records": probe_records}) + "\n")
                probe_file = {"path": str(path.relative_to(run.path)), "sha256": file_sha256(path)}
            probes.extend(make_probe_batch(dataset, ref.task_key, seed_ns, policy, int(train_cfg.batch_size))
                          for ref in stage.train_refs)

        # Artifacts first (written atomically), hashed from disk, then referenced by the
        # checkpoint: a checkpoint never names an artifact that does not yet exist.
        artifact_paths = method.save_artifacts(
            run.subdir("method"), stage_idx, context=context
        )
        method_artifacts = [
            {"path": str(Path(p).relative_to(run.path)), "sha256": file_sha256(p)}
            for p in artifact_paths
        ]

        checkpoint = save_checkpoint(
            run.subdir("checkpoints") / f"stage{stage_idx}.pt",
            policy=policy,
            policy_config=raw_policy_cfg,
            spec=spec,
            stats=stats,
            run_id=run_id,
            stage=stage_idx,
            task_key=stage.task_key,
            extra={
                "method": label,
                "method_registry_name": method_name,
                "method_run_id": run_id,
                "seed_namespace_run_id": seed_ns,
                "curriculum": curriculum.name,
                "method_state": method.state_dict(),
                "method_artifacts": method_artifacts,
                "final_loss": train_log.final_loss,
                **({"joint": joint} if joint is not None else {}),
            },
        )

        if stage_idx == 0 and t1_reference_run is not None:
            check = t1_pairing_check(
                checkpoint, t1_reference_run, train_log, policy, t1_pairing_max_rel_diff
            )
            result.t1_pairing = check
            run.artifact("t1_pairing.json").write_text(json.dumps(check, indent=2) + "\n")
            print(
                f"[flowcl] T1 pairing vs {t1_reference_run}: relative weight difference "
                f"{check['rel_weight_diff']:.4f} (max {t1_pairing_max_rel_diff})",
                flush=True,
            )
            if not check["passed"]:
                raise RuntimeError(
                    f"T1 pairing check failed: relative weight difference "
                    f"{check['rel_weight_diff']:.4f} > {t1_pairing_max_rel_diff}. The run's "
                    "Task-1 stream or initialisation does not match the reference; stopping "
                    "before 5 h of dependent work (details in t1_pairing.json)."
                )

        explicit_reference = (identity_reference_checkpoints or {}).get(stage_idx)
        if explicit_reference is not None or (
            identity_reference_run is not None and stage_idx in identity_stages
        ):
            check = stage_identity_check(checkpoint, identity_reference_run, stage_idx,
                                         reference_checkpoint=explicit_reference)
            reference_label = explicit_reference or identity_reference_run
            result.identity_checks[str(stage_idx)] = check
            atomic_write_text(
                run.artifact(f"identity_stage{stage_idx}.json"), json.dumps(check, indent=2) + "\n"
            )
            print(
                f"[flowcl] identity vs {reference_label} stage {stage_idx}: "
                f"{check['n_different']} of {check['n_tensors']} tensors differ",
                flush=True,
            )
            if not check["passed"]:
                raise RuntimeError(
                    f"identity check failed at stage {stage_idx}: {check['n_different']} "
                    f"tensors differ (missing {len(check['missing'])}, extra "
                    f"{len(check['extra'])}) from {reference_label}. The run is not "
                    "the paired variant it claims to be; stopping before evaluation "
                    f"(details in identity_stage{stage_idx}.json)."
                )

        # §8.2: evaluate on every task, including the unseen ones, or FWT is lost. A3: with
        # eval_unseen=False, only the tasks trained so far (8-task and hardware runs).
        eval_refs = curriculum.eval_refs if eval_unseen else seen_eval_refs(curriculum, stage_idx)
        eval_window = PeakWindow(train_cfg.device).start()
        evaluation = (
            evaluate_tasks(
                policy,
                eval_refs,
                spec,
                stats,
                run_id=seed_ns,  # the rollout seed namespace, shared by every method
                cfg=eval_cfg,
                bootstrap=bootstrap,
                stage=stage_idx,
            )
            if evaluate
            else EvaluationReport(run_id=seed_ns, stage=stage_idx)
        )
        eval_peak = eval_window.stop()
        if not eval_unseen and evaluate and stage_idx == 0:
            # The default stage-0 evaluation is where every later task's instruction is first
            # encoded, in fp32. Reproduce that cache state, or T2+ would first be encoded inside an
            # AMP training step and training would drift (low_update.py; methods_notes.md).
            result.seen_only_text_cache = warm_unseen_text_cache(policy, curriculum, dataset_dir)
        evaluation.method_run_id = run_id
        evaluation.seed_namespace_run_id = seed_ns
        evaluation.save(run.subdir("eval") / f"stage{stage_idx}.json")

        for task_position, task_key in enumerate(curriculum.task_keys):
            entry = evaluation.by_task().get(task_key)
            if entry is not None:
                matrix.set(
                    stage_idx, task_position, entry.estimate.value, entry.n_rollouts
                )

        result.stages.append(
            StageRecord(
                stage=stage_idx,
                task_key=stage.task_key,
                n_demos=stage.n_demos,
                dataset_size=len(dataset),
                train_log=train_log,
                checkpoint=checkpoint,
                evaluation=evaluation,
                method_artifacts=method_artifacts,
                joint=joint,
                loss_file=loss_file,
                eval_peak_gpu=eval_peak,
                probe_file=probe_file,
            )
        )
        write_stage_record(run, result.stages[-1].as_dict())  # last: the stage is complete
        # Episodes hold every demo's pixels; releasing the stage's dataset keeps peak
        # host memory proportional to one task rather than the whole curriculum.
        del dataset

    by_stage = {str(d["stage"]): d.get("trainable_params") for d in result.imported_stages}
    by_stage.update({str(r.stage): r.train_log.trainable_params for r in result.stages})
    result.systems = {
        # The policy's count before training (Task 1's); later stages may train fewer (GPM's
        # allowlist, LoRA's adapters): see trainable_params_by_stage.
        "trainable_params": parameter_report["trainable"],
        "trainable_params_by_stage": by_stage,
        "frozen_params": parameter_report["frozen"],
        "registry_layers": parameter_report["registry_layers"],
        "method_stored_mb": getattr(method, "stored_bytes", lambda: 0)() / 1e6,
        "is_exemplar_free": getattr(method, "is_exemplar_free", True),
        "total_wall_clock_s": time.perf_counter() - total_started,
        "train_wall_clock_s": sum(r.train_log.wall_clock_s for r in result.stages),
        "resumed_at_stage": first_stage if source is not None else None,
        "peak_gpu": peak_gpu_systems(result.imported_stages, result.stages),
    }

    if evaluate:
        baseline = (
            baseline_from_single_task_runs(curriculum.task_keys, seed, results_root)
            if single_task_baseline
            else None
        )
        result.save(run.artifact("result.json"), baseline=baseline)
        print(
            f"\n[flowcl] {run_id} F_1 = "
            f"{result.summary().final_average_success:.3f}",
            flush=True,
        )
    return result


def baseline_from_single_task_runs(
    task_keys: tuple[str, ...],
    seed: int = 0,
    results_root: Path | None = None,
) -> dict[str, float]:
    """Collect the §10.4 independent single-task success rates, for FWT.

    Reads the ``eval.json`` that :func:`flowcl.experiments.gate0.run_gate0` wrote, so
    FWT reuses Gate 0's runs instead of retraining them.
    """
    from flowcl.experiments.gate0 import single_task_run_id
    from flowcl.utils.libero_paths import repo_root

    root = Path(results_root) if results_root else (repo_root() / "results")
    baseline = {}
    for task_key in task_keys:
        path = root / single_task_run_id(task_key, seed) / "eval.json"
        if not path.is_file():
            raise FileNotFoundError(
                f"No single-task reference for {task_key} at {path}. FWT needs the "
                "§10.4 independent references; run scripts/gate0.py first."
            )
        report = EvaluationReport.load(path)
        baseline[task_key] = report.by_task()[task_key].estimate.value
    return baseline
