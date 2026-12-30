"""Compare finished runs and decide whether a candidate became slower.

This module compares speed and memory only. It says nothing about prediction quality.
"""

from __future__ import annotations

from typing import Any

from edgegauge.errors import EdgeGaugeError
from edgegauge.schemas import ModelRecord, RunRecord, RunStatus, Thresholds

REGRESSION = "regression"
IMPROVEMENT = "improvement"
NO_CHANGE = "no_change"
INCONCLUSIVE = "inconclusive"
NOT_COMPARABLE = "not_comparable"

SEPARATE_RUNS_MARGIN = 2

# (key, label, unit, lower is better, path in the summary, key in each round, threshold field)
_METRICS: tuple[tuple[str, str, str, bool, tuple[str, ...], tuple[str, ...], str | None], ...] = (
    (
        "p50",
        "Inference p50",
        "ms",
        True,
        ("latency_ms", "inference", "p50"),
        ("p50_ms",),
        "p50_pct",
    ),
    (
        "p95",
        "Inference p95",
        "ms",
        True,
        ("latency_ms", "inference", "p95"),
        ("p95_ms",),
        "p95_pct",
    ),
    ("p99", "Inference p99", "ms", True, ("latency_ms", "inference", "p99"), ("p99_ms",), None),
    (
        "e2e_p50",
        "End-to-end p50",
        "ms",
        True,
        ("latency_ms", "end_to_end", "p50"),
        ("e2e_p50_ms",),
        None,
    ),
    (
        "throughput",
        "Throughput",
        "items/s",
        False,
        ("throughput", "items_per_second"),
        ("items_per_second",),
        "throughput_pct",
    ),
    ("build", "Engine build", "ms", True, ("build", "ms"), ("build_ms",), None),
    ("load", "Model load", "ms", True, ("load_ms", "median"), ("load_ms",), None),
    (
        "memory",
        "Peak memory",
        "MB",
        True,
        ("resources", "memory", "peak_mb"),
        ("resources", "memory", "peak_mb"),
        "memory_pct",
    ),
)

# Settings that define the work being measured. If they differ, a change in the numbers says
# nothing about a regression.
_WORKLOAD = (("batch_size", "batch size"), ("concurrency", "concurrency"))
_FACTORS = (
    ("backend", "backend"),
    ("intra_op_threads", "threads"),
    ("graph_optimization", "graph optimization"),
)
_PROTOCOL = (("warmup", "warm-up"), ("iterations", "iterations"), ("rounds", "rounds"))


def compare_runs(
    baseline: RunRecord,
    candidates: list[RunRecord],
    thresholds: Thresholds,
    models: dict[str, ModelRecord],
) -> dict[str, Any]:
    if not candidates:
        raise EdgeGaugeError("nothing_to_compare", "Choose at least two runs.", status=422)
    for run in (baseline, *candidates):
        if run.status is not RunStatus.COMPLETED:
            raise EdgeGaugeError(
                "run_not_completed",
                f"Run {run.id} is {run.status}. Only completed runs can be compared.",
                status=409,
            )
    return {
        "baseline": baseline.model_dump(mode="json"),
        "thresholds": thresholds.model_dump(),
        "candidates": [_compare(baseline, c, thresholds, models) for c in candidates],
    }


def _compare(
    base: RunRecord, cand: RunRecord, thresholds: Thresholds, models: dict[str, ModelRecord]
) -> dict[str, Any]:
    changed, blockers, notes = _differences(base, cand, models)
    alternated = _alternated(base, cand)
    for run in (base, cand):
        for warning in (run.summary or {}).get("warnings", []):
            if warning["code"] == "wrong_result":
                notes.append(f"{run.label}: {warning['message']}")
    metrics = [
        _metric(
            base.summary or {},
            cand.summary or {},
            thresholds,
            spec,
            judge=not blockers,
            margin=1 if alternated else SEPARATE_RUNS_MARGIN,
        )
        for spec in _METRICS
    ]
    # Only some backends have an engine to build.
    metrics = [m for m in metrics if m["key"] != "build" or m["baseline"] or m["candidate"]]
    if blockers:
        verdict = NOT_COMPARABLE
    else:
        verdict = _overall(metrics)
        base_errors = _dig(base.summary or {}, ("errors", "rate")) or 0
        cand_errors = _dig(cand.summary or {}, ("errors", "rate")) or 0
        if cand_errors > base_errors:
            verdict = REGRESSION
            notes.append(f"The error rate rose from {base_errors:.2%} to {cand_errors:.2%}.")
        if verdict == INCONCLUSIVE:
            notes.append(
                "A limit was passed, but the rounds overlap. Measure again with more rounds."
                if alternated
                else "A limit was passed, but the rounds overlap or the change is less than "
                f"{SEPARATE_RUNS_MARGIN} times the limit. These runs were measured one after the "
                "other, and conditions can change in between. 'edgegauge gate' measures two "
                "models alternately and can decide sooner."
            )
    return {
        "run": cand.model_dump(mode="json"),
        "verdict": verdict,
        "may_be_slower": verdict == REGRESSION or any(_leans_worse(m) for m in metrics),
        "changed": changed,
        "blockers": blockers,
        "notes": notes,
        "metrics": metrics,
    }


def _differences(
    base: RunRecord, cand: RunRecord, models: dict[str, ModelRecord]
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """What differs (changed), what rules out a verdict (blockers), and what to keep in mind."""
    changed: list[dict[str, Any]] = []
    blockers: list[str] = []
    notes: list[str] = []

    def differs(factor: str, before: Any, after: Any) -> bool:
        if before == after:
            return False
        changed.append({"factor": factor, "baseline": before, "candidate": after})
        return True

    factors = 0
    if base.model_sha256 != cand.model_sha256:
        factors += differs("model", base.label, cand.label)
    for key, label in _FACTORS:
        factors += differs(label, getattr(base.config, key), getattr(cand.config, key))

    base_env, cand_env = base.environment or {}, cand.environment or {}
    base_runtime, cand_runtime = runtime_of(base), runtime_of(cand)
    # ONNX Runtime against TensorRT is already covered by the backend.
    if base_runtime.rpartition(" ")[0] == cand_runtime.rpartition(" ")[0]:
        factors += differs("runtime version", base_runtime, cand_runtime)
    if factors > 1:
        notes.append(
            "More than one thing changed, so the difference cannot be traced to one of them."
        )

    for key, label in _WORKLOAD:
        if differs(label, getattr(base.config, key), getattr(cand.config, key)):
            blockers.append(f"The {label} is different.")
    # The same input data means the same shapes, even if a dimension got another name.
    same_input = base.input_digest == cand.input_digest
    if not same_input and differs("dimensions", base.config.dims, cand.config.dims):
        blockers.append("The input dimensions are different.")
    if base_env.get("fingerprint") != cand_env.get("fingerprint"):
        # The id tells people little, but the name does not always differ.
        shown = "cpu" if base_env.get("cpu") != cand_env.get("cpu") else "fingerprint"
        differs("machine", base_env.get(shown), cand_env.get(shown))
        blockers.append("The runs were made on different machines or with different limits.")

    if not same_input and not blockers:
        if _signature(models[base.model_id]) == _signature(models[cand.model_id]):
            differs("input data", (base.input_digest or "")[:12], (cand.input_digest or "")[:12])
            blockers.append("The input data is different. Use the same seed and input ranges.")
        else:
            notes.append(
                "The models take different input types or shapes, so the input data differs too."
            )
    for key, label in _PROTOCOL:
        if differs(label, getattr(base.config, key), getattr(cand.config, key)):
            notes.append(f"The number of {label} differs.")
    return changed, blockers, notes


def runtime_of(run: RunRecord) -> str:
    """Name and version of the runtime that a run used."""
    environment = run.environment or {}
    for backend in environment.get("backends", []):
        if backend["id"] == run.config.backend and "version" in backend:
            return str(backend["version"])
    # Runs from before there was more than one runtime
    return f"ONNX Runtime {environment.get('runtime', {}).get('onnxruntime')}"


def _alternated(base: RunRecord, cand: RunRecord) -> bool:
    """Whether the rounds of both runs took turns, so that both saw the same conditions."""
    if not (base.started_at and base.finished_at and cand.started_at and cand.finished_at):
        return False
    return base.started_at < cand.finished_at and cand.started_at < base.finished_at


def _signature(model: ModelRecord) -> list[tuple[str, str]]:
    # Dynamic dimensions can be renamed between exports, so only their position counts.
    return [
        (s.dtype, ",".join(str(d) if isinstance(d, int) else "?" for d in s.shape or []))
        for s in model.inputs
    ]


def _metric(
    base: dict[str, Any],
    cand: dict[str, Any],
    thresholds: Thresholds,
    spec: tuple[str, str, str, bool, tuple[str, ...], tuple[str, ...], str | None],
    *,
    judge: bool,
    margin: int,
) -> dict[str, Any]:
    key, label, unit, lower_is_better, path, round_path, field = spec
    before, after = _dig(base, path), _dig(cand, path)
    base_rounds = _per_round(base, round_path)
    cand_rounds = _per_round(cand, round_path)
    change = (after - before) / before * 100 if before and after is not None else None
    limit = getattr(thresholds, field) if field else None
    verdict = None
    if judge and limit is not None and change is not None:
        worse = change if lower_is_better else -change
        verdict = _judge(worse, limit, base_rounds, cand_rounds, margin)
    return {
        "key": key,
        "label": label,
        "unit": unit,
        "lower_is_better": lower_is_better,
        "baseline": before,
        "candidate": after,
        "baseline_rounds": base_rounds,
        "candidate_rounds": cand_rounds,
        "change_pct": change,
        "threshold_pct": limit,
        "verdict": verdict,
    }


def _judge(
    worse_pct: float, limit: float, base: list[float], cand: list[float], margin: int
) -> str:
    """A change counts when it passes the limit and every round agrees with it.

    "Every round agrees" means the two ranges do not overlap. With three rounds each, random
    order gives that result in one direction 1 time in 20 per metric; with five, 1 in 252.
    """
    if abs(worse_pct) <= limit:
        return NO_CHANGE
    if len(base) > 1 and len(cand) > 1:
        overlap = max(min(base), min(cand)) <= min(max(base), max(cand))
        if overlap:
            return INCONCLUSIVE
    # The rounds of one run resemble each other more than two runs do, so agreement alone does
    # not prove much when the runs were made at different times.
    if abs(worse_pct) <= limit * margin:
        return INCONCLUSIVE
    return REGRESSION if worse_pct > 0 else IMPROVEMENT


def _leans_worse(metric: dict[str, Any]) -> bool:
    """An unclear result that points towards a regression, not towards an improvement."""
    worse = (metric["change_pct"] or 0) > 0
    return metric["verdict"] == INCONCLUSIVE and worse is metric["lower_is_better"]


def _overall(metrics: list[dict[str, Any]]) -> str:
    """Bad news first. An unclear metric outweighs a clear improvement only if it leans worse."""
    verdicts = [m["verdict"] for m in metrics]
    if REGRESSION in verdicts:
        return REGRESSION
    if any(_leans_worse(m) for m in metrics):
        return INCONCLUSIVE
    for verdict in (IMPROVEMENT, INCONCLUSIVE):
        if verdict in verdicts:
            return verdict
    return NO_CHANGE


def _per_round(summary: dict[str, Any], path: tuple[str, ...]) -> list[float]:
    found = [_dig(r, path) for r in summary.get("rounds", [])]
    return [f for f in found if f is not None]


def _dig(node: Any, path: tuple[str, ...]) -> float | None:
    for key in path:
        node = node.get(key) if isinstance(node, dict) else None
    return None if node is None else float(node)
