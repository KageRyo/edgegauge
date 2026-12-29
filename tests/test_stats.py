import numpy as np
import pytest

from edgegauge import stats


def round_result(latencies_ms, *, ok=None, wall_ms=None, errors=()):
    infer = [int(v * 1e6) for v in latencies_ms]
    return {
        "ok": ok or [True] * len(infer),
        "infer_ns": infer,
        "e2e_ns": [v + 100_000 for v in infer],
        "wall_ns": int((wall_ms or sum(latencies_ms)) * 1e6),
        "load_ns": 5_000_000,
        "first_ns": 9_000_000,
        "errors": list(errors),
        "resources": {
            "cpu": {"cores_used": 2.0, "utilization_pct": 25.0},
            "memory": {"before_load_mb": 50.0, "after_load_mb": 60.0, "peak_mb": 70.0},
            "gpu": None,
        },
    }


def test_percentiles_interpolate_between_ranks():
    result = stats.latency_summary(range(1, 101))
    assert result["p50"] == pytest.approx(50.5)
    assert result["p95"] == pytest.approx(95.05)
    assert result["p99"] == pytest.approx(99.01)
    assert (result["min"], result["max"]) == (1, 100)


def test_summary_pools_samples_instead_of_averaging_percentiles():
    fast, slow = [1.0] * 90, [10.0] * 10
    summary = stats.summarize([round_result(fast), round_result(slow)], items_per_inference=1)
    # The mean of both medians would be 5.5, although 90% of all inferences took 1 ms.
    assert summary["latency_ms"]["inference"]["p50"] == pytest.approx(1.0)


def test_throughput_counts_items_and_ignores_failures():
    result = round_result([10.0] * 10, ok=[True] * 8 + [False] * 2, wall_ms=100, errors=["bad id"])
    summary = stats.summarize([result], items_per_inference=4)
    assert summary["throughput"]["inferences_per_second"] == pytest.approx(80)
    assert summary["throughput"]["items_per_second"] == pytest.approx(320)
    assert summary["errors"] == {"count": 2, "rate": 0.2, "messages": ["bad id"]}


def test_failed_inferences_do_not_enter_latency():
    result = round_result([1.0, 1.0, 500.0], ok=[True, True, False])
    summary = stats.summarize([result], items_per_inference=1)
    assert summary["latency_ms"]["inference"]["max"] == pytest.approx(1.0)


def test_drift_is_relative_to_the_first_third():
    assert stats.drift_pct([1.0] * 30 + [1.2] * 30 + [1.5] * 30) == pytest.approx(50)
    assert stats.drift_pct([2.0] * 30 + [1.5] * 30 + [1.0] * 30) == pytest.approx(-50)
    assert stats.drift_pct([1.0] * 12) is None


@pytest.mark.parametrize(
    ("rounds", "expected"),
    [
        ([[1.0] * 10], {"few_samples_p95", "few_samples_p99", "single_round"}),
        ([[1.0] * 60, [1.0] * 60], set()),
        ([list(np.linspace(1, 2, 90)), [1.0] * 90], {"drift"}),
    ],
)
def test_warnings_name_weak_results(rounds, expected):
    summary = stats.summarize([round_result(r) for r in rounds], items_per_inference=1)
    assert {w["code"] for w in summary["warnings"]} == expected
