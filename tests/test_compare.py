import pytest

from edgegauge.compare import compare_runs
from edgegauge.errors import EdgeGaugeError
from edgegauge.schemas import ModelRecord, RunConfig, RunRecord, RunStatus, TensorSpec, Thresholds


def run(
    p50, *, spread=0.01, errors=0.0, memory=100.0, model="a", machine="pc", digest="d",
    hours=(1, 2), **config
):  # fmt: skip
    """A finished run whose three rounds vary by `spread` around p50."""
    rounds = [p50 * (1 - spread), p50, p50 * (1 + spread)]
    return RunRecord(
        id=f"run-{model}-{p50}", model_id=model, model_name="net", model_version=model,
        model_sha256=model * 64, status="completed", created_at="", input_digest=digest,
        config=RunConfig(**config), started_at=f"T{hours[0]:02}", finished_at=f"T{hours[1]:02}",
        environment={"fingerprint": machine, "runtime": {"onnxruntime": "1.0"}},
        summary={
            "latency_ms": {
                "inference": {"p50": p50, "p95": p50 * 1.1, "p99": p50 * 1.2},
                "end_to_end": {"p50": p50},
            },
            "throughput": {"items_per_second": 1000 / p50},
            "load_ms": {"median": 1.0},
            "errors": {"rate": errors},
            "resources": {"memory": {"peak_mb": memory}},
            "rounds": [
                {"p50_ms": r, "p95_ms": r * 1.1, "p99_ms": r * 1.2, "e2e_p50_ms": r, "load_ms": 1.0,
                 "items_per_second": 1000 / r, "resources": {"memory": {"peak_mb": memory}}}
                for r in rounds
            ],
        },
    )  # fmt: skip


def model(ident, dtype="float32"):
    return ModelRecord(
        id=ident, name="net", version=ident, sha256=ident * 64, size_bytes=1, ir_version=8,
        opsets={}, producer="", node_count=1, operators={}, outputs=[], dims={}, input_ranges={},
        inputs=[TensorSpec(name="x", dtype=dtype, shape=["n", 4])], checks=[], created_at="",
    )  # fmt: skip


def compare(base, cand, *, dtype="float32", **limits):
    models = {base.model_id: model(base.model_id), cand.model_id: model(cand.model_id, dtype)}
    if base.model_id == cand.model_id:
        models = {base.model_id: model(base.model_id)}
    return compare_runs(base, [cand], Thresholds(**limits), models)["candidates"][0]


@pytest.mark.parametrize(
    ("candidate", "expected"),
    [(10.5, "no_change"), (13.0, "regression"), (7.0, "improvement")],
)
def test_verdict_follows_the_limits(candidate, expected):
    assert compare(run(10), run(candidate, model="b"))["verdict"] == expected


def test_runs_at_different_times_need_a_larger_change():
    """The same model measured twice differed by up to 15% on a real PC, with rounds that agreed."""
    for p50, expected in ((11.5, "inconclusive"), (8.5, "inconclusive"), (14.5, "regression")):
        result = compare(run(10), run(p50, model="b", hours=(3, 4)))
        assert result["verdict"] == expected
        assert any("one after the other" in n for n in result["notes"]) is (p50 != 14.5)
    # Alternating rounds see the same conditions, so the plain limit is enough.
    assert compare(run(10), run(11.5, model="b", hours=(1, 2)))["verdict"] == "regression"


def test_an_unclear_metric_only_hides_an_improvement_if_it_leans_worse():
    faster = run(7, model="b", hours=(3, 4))  # 30% is clear for p50, but not for p95.
    result = compare(run(10), faster)
    assert [m["verdict"] for m in result["metrics"][:2]] == ["improvement", "inconclusive"]
    assert result["verdict"] == "improvement"
    faster.summary["latency_ms"]["inference"]["p95"] = 15
    for r in faster.summary["rounds"]:
        r["p95_ms"] = 15
    assert compare(run(10), faster)["verdict"] == "inconclusive"


def test_limits_can_be_changed():
    pair = run(10), run(13, model="b")
    assert compare(*pair, p50_pct=50, p95_pct=50, throughput_pct=50)["verdict"] == "no_change"


def test_a_noisy_slowdown_is_not_called_a_regression():
    result = compare(run(10, spread=0.3), run(13, spread=0.3, model="b"))
    assert result["verdict"] == "inconclusive"
    assert result["may_be_slower"]


def test_a_noisy_speedup_does_not_count_as_possibly_slower():
    result = compare(run(13, spread=0.3), run(10, spread=0.3, model="b"))
    assert result["verdict"] == "inconclusive"
    assert not result["may_be_slower"]


def test_memory_only_counts_when_a_limit_is_set():
    pair = run(10), run(10, memory=200, model="b")
    assert compare(*pair)["verdict"] == "no_change"
    assert compare(*pair, memory_pct=20)["verdict"] == "regression"


def test_new_errors_are_a_regression_even_when_faster():
    result = compare(run(10), run(5, errors=0.1, model="b"))
    assert result["verdict"] == "regression"


@pytest.mark.parametrize(
    "change",
    [{"batch_size": 8}, {"concurrency": 4}, {"machine": "board"}, {"digest": "other"}],
)
def test_different_work_gets_no_verdict(change):
    result = compare(run(10), run(20, **change))
    assert result["verdict"] == "not_comparable"
    assert result["blockers"]
    assert all(m["verdict"] is None for m in result["metrics"])


def test_the_reader_learns_which_machines_and_which_results_are_meant():
    pc, board = run(10), run(20, machine="board")
    pc.environment["cpu"], board.environment["cpu"] = "Core i7", "Jetson Nano"
    changed = {"factor": "machine", "baseline": "Core i7", "candidate": "Jetson Nano"}
    assert changed in compare(pc, board)["changed"]
    wrong = run(5, model="b")
    wrong.summary["warnings"] = [{"code": "wrong_result", "message": "Far from the CPU."}]
    assert "net:b: Far from the CPU." in compare(run(10), wrong)["notes"]


def test_a_version_with_another_input_type_can_still_be_judged():
    result = compare(run(10), run(20, model="b", digest="other"), dtype="uint8")
    assert result["verdict"] == "regression"
    assert any("different input types" in note for note in result["notes"])


def test_a_renamed_dimension_does_not_matter_when_the_data_is_the_same():
    result = compare(run(10, dims={"sequence": 8}), run(20, model="b", dims={"seq": 8}))
    assert result["verdict"] == "regression"
    other = run(20, model="b", dims={"sequence": 16}, digest="other")
    assert compare(run(10, dims={"sequence": 8}), other)["verdict"] == "not_comparable"


def test_two_changes_at_once_are_pointed_out():
    result = compare(run(10), run(5, model="b", backend="cuda"))
    assert [c["factor"] for c in result["changed"]] == ["model", "backend"]
    assert any("More than one thing" in note for note in result["notes"])


def with_runtime(record, backend, version, *, build_ms=None):
    record.environment["backends"] = [{"id": backend, "version": version}]
    record.config.backend = backend
    record.summary["build"] = build_ms and {"ms": build_ms}
    return record


def test_only_the_runtime_that_was_used_counts_as_a_change():
    old = with_runtime(run(10), "tensorrt", "TensorRT 8.2.1", build_ms=900)
    new = with_runtime(run(20), "tensorrt", "TensorRT 10.16", build_ms=500)
    result = compare(old, new)
    assert [c["factor"] for c in result["changed"]] == ["runtime version"]
    build = next(m for m in result["metrics"] if m["key"] == "build")
    assert (build["baseline"], build["candidate"], build["verdict"]) == (900, 500, None)

    other = with_runtime(run(20), "cuda", "ONNX Runtime 1.32.0")
    assert [c["factor"] for c in compare(new, other)["changed"]] == ["backend"]
    # Neither of these has an engine to build, and a run from an older EdgeGauge says less.
    result = compare(run(20), with_runtime(run(20), "cpu", "ONNX Runtime 1.0"))
    assert result["changed"] == []
    assert "build" not in [m["key"] for m in result["metrics"]]


def test_unfinished_runs_cannot_be_compared():
    waiting = run(10, model="b").model_copy(update={"status": RunStatus.QUEUED})
    with pytest.raises(EdgeGaugeError) as caught:
        compare(run(10), waiting)
    assert caught.value.code == "run_not_completed"
