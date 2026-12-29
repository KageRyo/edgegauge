"""Real worker processes: what they measure, and what happens when they misbehave."""

import sys
import threading
import time

import builders as b
import psutil
import pytest

from edgegauge.errors import EdgeGaugeError
from edgegauge.inspect_model import inspect_model
from edgegauge.schemas import RunConfig
from edgegauge.supervisor import Cancelled, run_worker


@pytest.fixture
def start(tmp_path):
    def run(
        model,
        *,
        timeout=60,
        memory_mb=4096,
        task="round",
        on_event=None,
        should_stop=None,
        **config,
    ):
        path = tmp_path / "model.onnx"
        path.write_bytes(model.SerializeToString())
        settings = {"warmup": 1, "iterations": 10, "rounds": 1, **config}
        return run_worker(
            {
                "task": task,
                "path": str(path),
                "inputs": inspect_model(path)["inputs"],
                "config": RunConfig(**settings).model_dump(mode="json"),
            },
            timeout=timeout,
            memory_mb=memory_mb,
            on_event=on_event,
            should_stop=should_stop,
        )

    return run


def children():
    return [p for p in psutil.Process().children() if p.status() != psutil.STATUS_ZOMBIE]


def test_timings_are_consistent(start):
    result, resources = start(b.linear(("batch", 64, 64)), iterations=200, concurrency=4)
    assert len(result["infer_ns"]) == 200
    assert all(result["ok"])
    assert all(0 < i < e for i, e in zip(result["infer_ns"], result["e2e_ns"], strict=True))
    ends = [s + e for s, e in zip(result["start_ns"], result["e2e_ns"], strict=True)]
    assert min(result["start_ns"]) == 0
    assert result["wall_ns"] == max(ends)
    assert 0 < len(set(result["client"])) <= 4
    # Four clients can overlap at most four times.
    assert sum(result["e2e_ns"]) <= 4 * result["wall_ns"]
    assert resources["memory"]["peak_mb"] >= resources["memory"]["before_load_mb"] > 0
    assert resources["cpu"]["cores_used"] > 0


def test_same_settings_measure_the_same_input(start):
    first, _ = start(b.linear(), seed=5)
    again, _ = start(b.linear(), seed=5)
    other, _ = start(b.linear(), seed=6)
    assert first["input_digest"] == again["input_digest"] != other["input_digest"]


def test_failing_inferences_are_counted_and_do_not_stop_the_run(start):
    # Only ids below 100 exist, so about half of these single-token requests fail.
    result, _ = start(
        b.tokens(), iterations=80, dims={"sequence": 1}, input_ranges={"ids": (0, 200)}
    )
    assert 0 < result["ok"].count(False) < 80
    assert "out of data bounds" in result["errors"][0]


def test_phases_arrive_in_order(start):
    phases = []
    start(b.linear(), on_event=lambda e: phases.append(e.get("phase")))
    assert [p for p in phases if p] == ["preparing", "loading", "warmup", "measuring", "finishing"]


def test_memory_use_is_watched(start):
    with pytest.raises(EdgeGaugeError) as caught:
        start(b.hungry(1), memory_mb=512, task="check")
    assert caught.value.code == "memory_limit"
    assert "was stopped" in caught.value.message
    assert not children()


@pytest.mark.skipif(sys.platform != "linux", reason="only Linux has this second barrier")
def test_the_kernel_refuses_memory_that_grows_faster_than_it_is_watched(start):
    with pytest.raises(EdgeGaugeError) as caught:
        start(b.hungry(16), memory_mb=512, task="check")
    assert caught.value.code == "memory_limit"
    assert "smaller batch size" in caught.value.message


def test_a_run_that_takes_too_long_is_stopped(start):
    began = time.monotonic()
    with pytest.raises(EdgeGaugeError) as caught:
        start(b.slow(), iterations=100_000, timeout=2)
    assert caught.value.code == "timeout"
    assert time.monotonic() - began < 6
    assert not children()


def test_cancel_ends_the_process(start):
    cancel = threading.Event()

    def on_event(event):
        if event.get("phase") == "measuring":
            cancel.set()

    with pytest.raises(Cancelled):
        start(b.slow(), iterations=100_000, on_event=on_event, should_stop=cancel.is_set)
    assert not children()


def test_a_crash_is_reported_not_raised_as_success(start):
    def crash(event):
        if event.get("phase") == "measuring":
            children()[0].kill()

    with pytest.raises(EdgeGaugeError) as caught:
        start(b.slow(), iterations=100_000, on_event=crash)
    assert caught.value.code == "worker_crashed"


def test_secrets_in_the_environment_do_not_reach_the_worker(start, monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "secret")
    seen = {}

    def look(event):
        if event.get("phase") == "preparing":
            seen.update(children()[0].environ())

    start(b.slow(repeats=5), on_event=look)
    assert "PATH" in seen
    assert "GITHUB_TOKEN" not in seen
