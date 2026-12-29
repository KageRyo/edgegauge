"""Latency statistics. Everything here is pure and works on plain arrays."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

PERCENTILES = (50, 95, 99)
# Below these counts a percentile is decided by one or two samples.
MIN_SAMPLES = {95: 20, 99: 100}
DRIFT_LIMIT_PCT = 10.0

FloatArray = npt.NDArray[np.float64]


def latency_summary(values_ms: npt.ArrayLike) -> dict[str, float] | None:
    """Percentiles use linear interpolation between the closest ranks (NumPy's default)."""
    values: FloatArray = np.asarray(values_ms, dtype=np.float64)
    if values.size == 0:
        return None
    p50, p95, p99 = np.percentile(values, PERCENTILES)
    return {
        "p50": float(p50),
        "p95": float(p95),
        "p99": float(p99),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def drift_pct(values_ms: npt.ArrayLike) -> float | None:
    """Change of the median from the first to the last third, in percent.

    A large value means the system was still warming up, or slowed down while measuring
    (thermal throttling is the usual cause on small devices).
    """
    values: FloatArray = np.asarray(values_ms, dtype=np.float64)
    third = values.size // 3
    if third < 10:
        return None
    first = float(np.median(values[:third]))
    last = float(np.median(values[-third:]))
    return (last - first) / first * 100 if first > 0 else None


def spread(values: list[float]) -> dict[str, Any]:
    return {
        "median": float(np.median(values)),
        "min": float(min(values)),
        "max": float(max(values)),
        "values": values,
    }


def summarize(rounds: list[dict[str, Any]], *, items_per_inference: int) -> dict[str, Any]:
    """Combine the raw output of every round into the stored result of a run.

    Each round is the dictionary produced by the worker, extended by the supervisor
    with a "resources" entry.
    """
    inference: list[FloatArray] = []
    end_to_end: list[FloatArray] = []
    per_round: list[dict[str, Any]] = []
    failed = total = 0
    wall_seconds = 0.0
    messages: list[str] = []

    for index, item in enumerate(rounds):
        ok = np.asarray(item["ok"], dtype=bool)
        infer_ms = np.asarray(item["infer_ns"], dtype=np.float64)[ok] / 1e6
        total_ms = np.asarray(item["e2e_ns"], dtype=np.float64)[ok] / 1e6
        inference.append(infer_ms)
        end_to_end.append(total_ms)
        failed += int((~ok).sum())
        total += int(ok.size)
        wall = item["wall_ns"] / 1e9
        wall_seconds += wall
        messages.extend(m for m in item["errors"] if m not in messages)
        latency = latency_summary(infer_ms)
        e2e = latency_summary(total_ms)
        per_round.append(
            {
                "round": index + 1,
                "p50_ms": latency["p50"] if latency else None,
                "p95_ms": latency["p95"] if latency else None,
                "p99_ms": latency["p99"] if latency else None,
                "e2e_p50_ms": e2e["p50"] if e2e else None,
                "items_per_second": float(ok.sum()) * items_per_inference / wall,
                "load_ms": item["load_ns"] / 1e6,
                "first_inference_ms": item["first_ns"] / 1e6,
                "wall_seconds": wall,
                "drift_pct": drift_pct(infer_ms),
                "resources": item["resources"],
            }
        )

    succeeded = total - failed
    return {
        "samples": total,
        "items_per_inference": items_per_inference,
        "latency_ms": {
            "inference": latency_summary(np.concatenate(inference)),
            "end_to_end": latency_summary(np.concatenate(end_to_end)),
        },
        "load_ms": spread([r["load_ms"] for r in per_round]),
        "first_inference_ms": spread([r["first_inference_ms"] for r in per_round]),
        "throughput": {
            "items_per_second": succeeded * items_per_inference / wall_seconds,
            "inferences_per_second": succeeded / wall_seconds,
        },
        "errors": {"count": failed, "rate": failed / total, "messages": messages[:5]},
        "resources": _combine_resources([r["resources"] for r in per_round]),
        "rounds": per_round,
        "warnings": _warnings(per_round, succeeded),
    }


def _combine_resources(items: list[dict[str, Any]]) -> dict[str, Any]:
    def values(*path: str) -> list[float]:
        found = []
        for item in items:
            node: Any = item
            for key in path:
                node = node.get(key) if isinstance(node, dict) else None
            if node is not None:
                found.append(float(node))
        return found

    def mean(*path: str) -> float | None:
        found = values(*path)
        return sum(found) / len(found) if found else None

    def peak(*path: str) -> float | None:
        found = values(*path)
        return max(found) if found else None

    has_gpu = any(item.get("gpu") for item in items)
    return {
        "cpu": {
            "cores_used": mean("cpu", "cores_used"),
            "utilization_pct": mean("cpu", "utilization_pct"),
        },
        "memory": {
            "before_load_mb": mean("memory", "before_load_mb"),
            "after_load_mb": mean("memory", "after_load_mb"),
            "peak_mb": peak("memory", "peak_mb"),
        },
        "gpu": {
            "utilization_mean_pct": mean("gpu", "utilization_mean_pct"),
            "utilization_max_pct": peak("gpu", "utilization_max_pct"),
            "memory_before_mb": mean("gpu", "memory_before_mb"),
            "memory_peak_mb": peak("gpu", "memory_peak_mb"),
        }
        if has_gpu
        else None,
    }


def _warnings(per_round: list[dict[str, Any]], succeeded: int) -> list[dict[str, str]]:
    found = []
    for percentile, needed in MIN_SAMPLES.items():
        if succeeded < needed:
            found.append(
                {
                    "code": f"few_samples_p{percentile}",
                    "message": f"p{percentile} rests on {succeeded} samples; "
                    f"use at least {needed} for a usable value.",
                }
            )
    drifts = [r["drift_pct"] for r in per_round if r["drift_pct"] is not None]
    worst = max(drifts, key=abs, default=0.0)
    if abs(worst) > DRIFT_LIMIT_PCT:
        direction = "slower" if worst > 0 else "faster"
        found.append(
            {
                "code": "drift",
                "message": f"Latency got {abs(worst):.0f}% {direction} within one round. "
                "Add warm-up iterations, or check for thermal throttling and other load.",
            }
        )
    if len(per_round) == 1:
        found.append(
            {
                "code": "single_round",
                "message": "Only one round was measured, so the variation between process "
                "launches is unknown.",
            }
        )
    return found
