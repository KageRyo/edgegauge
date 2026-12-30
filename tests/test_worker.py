"""Real worker processes: what they measure, and what happens when they misbehave."""

import sys
import threading
import time

import builders as b
import numpy as np
import psutil
import pytest

from edgegauge import worker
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


class FakeBackend:
    """Stands in for a runtime whose behaviour is known exactly."""

    def __init__(self, seconds):
        self.seconds = seconds
        self.options = None
        self.calls = 0
        self.active = 0
        self.most_active = 0
        self.lock = threading.Lock()

    def prepare(self):
        pass

    def load(self, model, *, threads, optimization, clients):
        self.options = (threads, optimization, clients)
        return self

    def placement(self):
        return {}

    def run(self, feeds):
        with self.lock:
            self.calls += 1
            self.active += 1
            self.most_active = max(self.most_active, self.active)
        time.sleep(self.seconds)
        with self.lock:
            self.active -= 1
        return [np.zeros(1, dtype=np.float32)]


@pytest.fixture
def fake_round(monkeypatch):
    def run(seconds, **config):
        backend = FakeBackend(seconds)
        monkeypatch.setattr(worker, "get_backend", lambda _: backend)
        spec = {"name": "x", "dtype": "float32", "shape": ["batch", 4]}
        settings = RunConfig(rounds=1, **config).model_dump(mode="json")
        task = {"path": "unused", "inputs": [spec], "config": settings}
        return backend, worker.run_round(task, lambda event: None)

    return run


def test_warm_up_threads_and_optimization_are_applied(fake_round):
    backend, _ = fake_round(
        0, warmup=7, iterations=20, intra_op_threads=3, graph_optimization="basic"
    )
    assert backend.options == (3, "basic", 1)
    assert backend.calls == 7 + 20 + 20  # Warm-up, inference stage, end-to-end stage


def test_clients_really_run_at_the_same_time(fake_round):
    backend, result = fake_round(0.02, warmup=0, iterations=40, concurrency=4)
    assert backend.most_active == 4
    stage = result["inference"]
    assert len(set(stage["client"])) == 4
    assert min(stage["duration_ns"]) >= 19e6
    # 40 requests of 20 ms by 4 clients take 200 ms, not 800.
    assert 190e6 <= stage["wall_ns"] < 500e6
    ends = [s + d for s, d in zip(stage["start_ns"], stage["duration_ns"], strict=True)]
    assert (min(stage["start_ns"]), stage["wall_ns"]) == (0, max(ends))


def test_decoding_and_encoding_only_count_end_to_end(fake_round, monkeypatch):
    decode = worker._decode
    monkeypatch.setattr(worker, "_decode", lambda p: time.sleep(0.02) or decode(p))
    _, result = fake_round(0.002, warmup=1, iterations=10)
    assert np.median(result["inference"]["duration_ns"]) < 10e6
    assert min(result["end_to_end"]["duration_ns"]) >= 21e6


def test_difference_between_two_backends():
    a = np.array([[3.0, 4.0]], dtype=np.float32)
    count = np.array([7])
    assert worker._difference(None, [a]) is None
    assert worker._difference([a, count], [a.astype(np.float16), count.astype(np.int32)]) == 0
    assert worker._difference([a], [a * 1.1]) == pytest.approx(0.1 / 1.1)
    assert worker._difference([a, a], [a, a[:, ::-1]]) > 0.2  # The worst output counts.
    assert worker._difference([a], [a * np.nan]) == 1
    assert worker._difference([a * 0], [a * 0]) == 0


def test_resources_of_a_real_round(start):
    result, resources = start(b.slow(repeats=20), iterations=50, intra_op_threads=1)
    assert resources["memory"]["peak_mb"] >= resources["memory"]["before_load_mb"] > 0
    # One client with one thread cannot keep more than one core busy, and on a busy machine less.
    assert 0.1 < resources["cpu"]["cores_used"] < 1.3
    assert all(result["inference"]["ok"])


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
    stage = result["inference"]
    assert 0 < stage["ok"].count(False) < 80
    assert "out of data bounds" in stage["errors"][0]
    assert min(stage["duration_ns"]) > 0


def test_phases_arrive_in_order(start):
    phases = []
    start(b.linear(), on_event=lambda e: phases.append(e.get("phase")))
    assert [p for p in phases if p] == [
        *("preparing", "loading", "warmup"),
        *("measuring", "end_to_end", "finishing"),
    ]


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
