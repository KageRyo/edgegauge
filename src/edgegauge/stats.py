"""Latency statistics. Everything here is pure and works on plain arrays."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

PERCENTILES = (50, 95, 99)
# Below these counts a percentile is decided by one or two samples.
MIN_SAMPLES = {95: 20, 99: 100}
DRIFT_LIMIT_PCT = 10.0
STAGES = ("inference", "end_to_end")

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


def spread(values: list[float | None]) -> dict[str, float] | None:
    known = [v for v in values if v is not None]
    if not known:
        return None
    return {"median": float(np.median(known)), "min": min(known), "max": max(known)}


def summarize(rounds: list[dict[str, Any]], *, items_per_inference: int) -> dict[str, Any]:
    """Combine the raw output of every round into the stored result of a run.

    Each round is the dictionary produced by the worker, extended by the supervisor
    with a "resources" entry.
    """
    stages = {name: _stage(rounds, name, items_per_inference) for name in STAGES}
    per_round = [
        {
            "round": index + 1,
            **stages["inference"]["rounds"][index],
            "e2e_p50_ms": stages["end_to_end"]["rounds"][index]["p50_ms"],
            "load_ms": item["load_ns"] / 1e6,
            "first_inference_ms": item["first_ns"] / 1e6 if item["first_ns"] is not None else None,
            "resources": item["resources"],
        }
        for index, item in enumerate(rounds)
    ]
    failed = sum(s["failed"] for s in stages.values())
    total = sum(s["total"] for s in stages.values())
    messages = list(dict.fromkeys(m for r in rounds for name in STAGES for m in r[name]["errors"]))
    inference = stages["inference"]
    return {
        "samples": inference["total"],
        "items_per_inference": items_per_inference,
        "latency_ms": {name: s["latency"] for name, s in stages.items()},
        "load_ms": spread([r["load_ms"] for r in per_round]),
        "first_inference_ms": spread([r["first_inference_ms"] for r in per_round]),
        "throughput": {
            "items_per_second": inference["items_per_second"],
            "end_to_end_items_per_second": stages["end_to_end"]["items_per_second"],
        },
        "errors": {
            "count": failed,
            "total": total,
            "rate": failed / total,
            "messages": messages[:5],
        },
        "resources": _combine_resources([r["resources"] for r in per_round]),
        "rounds": per_round,
        "warnings": _warnings(per_round, inference["total"] - inference["failed"]),
    }


def _stage(rounds: list[dict[str, Any]], name: str, items: int) -> dict[str, Any]:
    pooled: list[FloatArray] = []
    per_round = []
    failed = total = 0
    seconds = 0.0
    for item in rounds:
        stage = item[name]
        ok = np.asarray(stage["ok"], dtype=bool)
        values = np.asarray(stage["duration_ns"], dtype=np.float64)[ok] / 1e6
        wall = stage["wall_ns"] / 1e9
        latency = latency_summary(values) or {}
        per_round.append(
            {
                "p50_ms": latency.get("p50"),
                "p95_ms": latency.get("p95"),
                "p99_ms": latency.get("p99"),
                "items_per_second": values.size * items / wall,
                "wall_seconds": wall,
                "drift_pct": drift_pct(values),
            }
        )
        pooled.append(values)
        failed += int((~ok).sum())
        total += int(ok.size)
        seconds += wall
    return {
        "latency": latency_summary(np.concatenate(pooled)),
        "items_per_second": (total - failed) * items / seconds,
        "failed": failed,
        "total": total,
        "rounds": per_round,
    }


def histogram(values_ms: npt.ArrayLike, bins: int = 80) -> dict[str, Any] | None:
    """Counts up to a little beyond p99. The rest is counted, so that a chart can say so."""
    values: FloatArray = np.asarray(values_ms, dtype=np.float64)
    if values.size == 0:
        return None
    p50, p99 = np.percentile(values, (50, 99))
    upper = float(max(p99 * 1.15, p50 * 1.5))
    counts, _ = np.histogram(values, bins=bins, range=(0, upper))
    return {"upper_ms": upper, "counts": counts.tolist(), "beyond": int((values > upper).sum())}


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
            "temperature_max_c": peak("cpu", "temperature_max_c"),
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
            "clock_mean_mhz": mean("gpu", "clock_mean_mhz"),
            "temperature_max_c": peak("gpu", "temperature_max_c"),
            "power_mean_w": mean("gpu", "power_mean_w"),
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
