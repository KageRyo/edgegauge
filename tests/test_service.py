"""Registration and execution with real worker processes."""

import copy
import io
import os
import threading
import time
from pathlib import Path

import builders as b
import pytest

from edgegauge import service as module
from edgegauge.errors import EdgeGaugeError
from edgegauge.schemas import RunStatus, Thresholds
from edgegauge.service import Executor, Service
from edgegauge.supervisor import Cancelled, run_worker


def register_quietly(service, register):
    """Register without the backends that a test has switched on."""
    environment = service._environment
    only_cpu = [b for b in environment["backends"] if b["id"] == "cpu"]
    service._environment = {**environment, "backends": only_cpu}
    original, module.run_worker = module.run_worker, run_worker
    try:
        return register(b.linear()).id
    finally:
        service._environment, module.run_worker = environment, original


def code(call, *args, **kwargs):
    with pytest.raises(EdgeGaugeError) as caught:
        call(*args, **kwargs)
    return caught.value.code


def test_registering_twice_is_safe_but_versions_are_fixed(service, register, settings):
    first = register(b.linear(scale=2.0))
    assert register(b.linear(scale=2.0)).id == first.id
    assert code(register, b.linear(scale=3.0)) == "version_exists"
    assert [p.name for p in settings.models_dir.iterdir()] == [f"{first.sha256}.onnx"]


def test_other_dimensions_are_not_ignored_silently(register):
    register(b.tokens(), dims={"sequence": 8})
    assert code(register, b.tokens(), dims={"sequence": 256}) == "version_exists"
    assert register(b.tokens()).dims == {"sequence": 8}


def test_a_long_fixed_axis_is_not_a_batch(service, register, fast_config):
    register(b.linear((16_000,)))
    run = service.submit("model", fast_config())
    service.execute()
    assert service.store.get_run(run.id).summary["items_per_inference"] == 1


@pytest.mark.parametrize("name", ["", "../up", "a b", "=1+1", "x" * 65])
def test_names_that_could_cause_trouble_are_refused(register, name):
    assert code(register, b.linear(), name=name) == "invalid_label"


def test_refused_files_leave_nothing_behind(service, register, settings):
    settings.max_model_mb = 1
    assert code(register, b"broken") == "not_onnx"
    assert code(register, b"x" * (2 * 1024 * 1024)) == "model_too_large"
    # Valid ONNX, but the operator does not accept these shapes at run time.
    broken = b.linear((1, 4))
    broken.graph.initializer[0].CopyFrom(b.numpy_helper.from_array(b.np.ones(3, "f4"), "factor"))
    assert code(register, broken) == "incompatible_model"
    assert list(settings.models_dir.iterdir()) == []
    assert service.store.list_models() == []


def test_full_run(service, register, fast_config):
    model = register(b.linear())
    run = service.submit("model:1", fast_config(batch_size=4, concurrency=2))
    assert service.execute()
    done = service.store.get_run(run.id)
    assert done.status is RunStatus.COMPLETED
    assert done.model_sha256 == model.sha256
    summary = done.summary
    assert summary["samples"] == 40
    assert len(summary["rounds"]) == 2
    samples = service.store.samples(run.id)
    expected = [(s, r, i) for s in ("inference", "end_to_end") for r in (1, 2) for i in range(20)]
    assert [s[:3] for s in samples] == expected
    assert done.environment["runtime"]["onnxruntime"]


def test_rerun_measures_the_same_input(service, register, fast_config):
    register(b.tokens(), dims={"sequence": 16})
    first = service.submit("model", fast_config(input_ranges={"ids": (0, 100)}))
    service.execute()
    second = service.rerun(first.id)
    service.execute()
    first, second = service.store.get_run(first.id), service.store.get_run(second.id)
    assert first.config == second.config
    assert first.config.dims == {"sequence": 16}
    assert first.input_digest == second.input_digest
    assert second.rerun_of == first.id


def test_partly_failing_run_completes_with_an_error_rate(service, register, fast_config):
    register(b.tokens(), dims={"sequence": 1})
    config = fast_config(input_ranges={"ids": (0, 200)}, iterations=80)
    run = service.submit("model", config)
    service.execute()
    done = service.store.get_run(run.id)
    assert done.status is RunStatus.COMPLETED
    assert 0 < done.summary["errors"]["rate"] < 1
    assert done.summary["errors"]["messages"]


def test_run_fails_when_no_inference_works(service, register, fast_config):
    register(b.tokens(), dims={"sequence": 1})
    run = service.submit("model", fast_config(input_ranges={"ids": (500, 600)}))
    service.execute()
    done = service.store.get_run(run.id)
    assert (done.status, done.error_code) == (RunStatus.FAILED, "inference_failed")


def test_bad_requests_never_enter_the_queue(service, register, fast_config, settings):
    register(b.linear((2, 4)), name="fixed")
    register(b.linear(("n", 1024)), name="wide")
    settings.max_input_mb = 1
    assert code(service.submit, "fixed", fast_config(batch_size=3)) == "fixed_batch"
    assert code(service.submit, "wide", fast_config(batch_size=1024)) == "input_too_large"
    assert code(service.submit, "wide", fast_config(backend="cuda")) == "backend_unavailable"
    assert code(service.submit, "wide", fast_config(backend="npu")) == "unknown_backend"
    assert not service.store.has_queued()


def test_interleaved_runs_can_be_compared(service, register, fast_config):
    register(b.linear(scale=2.0), version="1")
    register(b.linear(scale=3.0), version="2")
    runs = [service.submit(f"model:{v}", fast_config(iterations=100)) for v in "12"]
    order = []
    service.execute([r.id for r in runs], on_progress=lambda r, p: order.append((p["round"], r.id)))
    first, second = (r.id for r in runs)
    # A B, then B A
    assert list(dict.fromkeys(order)) == [(1, first), (1, second), (2, second), (2, first)]
    result = service.compare(first, [second], Thresholds())["candidates"][0]
    assert result["blockers"] == []


def test_one_benchmark_at_a_time(service, register, settings, cpu_environment, fast_config):
    register(b.linear())
    other = Service(settings)
    other._environment = cpu_environment
    run = service.submit("model", fast_config())
    with service.exclusive():
        assert code(other.execute, lock_timeout=0.1) == "benchmark_running"
        assert code(other.exclusive(timeout=0.1).__enter__) == "benchmark_running"
    assert other.execute()
    assert service.store.get_run(run.id).status is RunStatus.COMPLETED


def test_a_run_of_a_dead_process_does_not_block_new_ones(service, register, fast_config):
    register(b.linear())
    dead = service.submit("model", fast_config())
    service.store.claim()  # Claimed, and then the process was killed.
    again = service.submit("model", fast_config())
    assert service.store.get_run(dead.id).error_code == "interrupted"
    assert again.id != dead.id


def test_the_server_closes_dead_runs_and_survives_a_broken_turn(
    service, register, fast_config, monkeypatch
):
    register(b.linear())
    dead = service.submit("model", fast_config())
    service.store.claim()
    recover, failures = service.recover, iter([OSError("disk is full")])

    def recover_after_a_failure():
        for failure in failures:
            raise failure
        recover()

    monkeypatch.setattr(service, "recover", recover_after_a_failure)
    executor = Executor(service)
    executor.start()
    for _ in range(100):
        executor.wake()
        if service.store.get_run(dead.id).status is RunStatus.FAILED:
            break
        time.sleep(0.05)
    assert executor.alive
    executor.close()
    assert service.store.get_run(dead.id).error_code == "interrupted"


def test_runs_can_be_queued_while_another_process_measures(
    service, register, settings, fast_config, cpu_environment, monkeypatch
):
    register(b.linear())
    late = Service(settings)  # Started during the benchmark, so it knows no backends yet.
    wait = late.environment
    monkeypatch.setattr(late, "environment", lambda timeout=0.1: wait(timeout=0.1))
    with service.exclusive():
        assert register(b.linear()).label == "model:1"
        good = late.submit("model", fast_config())
        bad = late.submit("model", fast_config(backend="cuda"))
    late._environment = cpu_environment
    assert late.execute()
    assert late.execute()
    assert late.store.get_run(good.id).status is RunStatus.COMPLETED
    assert late.store.get_run(bad.id).error_code == "backend_unavailable"


def test_registering_a_known_file_does_not_wait(service, settings, register):
    register(b.linear())
    other = Service(settings)
    content = io.BytesIO(b.linear().SerializeToString())
    with service.exclusive():
        began = time.monotonic()
        _, created = other.register_model(content, name="model", version="1")
    assert not created
    assert time.monotonic() - began < 2


def test_progress_never_goes_back(service, register, fast_config, monkeypatch):
    register(b.linear())
    run = service.submit("model", fast_config(rounds=2))
    halves = [{"phase": "measuring"}, {"done": 10, "total": 40}, {"phase": "end_to_end"}]

    def work(task, on_event, **options):
        for event in (*halves, {"done": 30, "total": 40}, {"phase": "finishing"}):
            on_event(event)
        return run_worker(task, **options)

    monkeypatch.setattr(module, "run_worker", work)
    seen = []
    service.execute([run.id], on_progress=lambda _, state: seen.append(state["percent"]))
    assert seen == [0, 12.5, 12.5, 37.5, 37.5, 50, 62.5, 62.5, 87.5, 87.5]


def test_failing_detection_is_not_repeated_at_once(service, monkeypatch):
    calls = []

    def fail(**_):
        calls.append(1)
        raise EdgeGaugeError("worker_crashed", "simulated")

    monkeypatch.setattr("edgegauge.environment.capture", fail)
    service._environment = None
    executor = Executor(service)
    for _ in range(3):
        executor._turn()
    assert len(calls) == 1


def test_looking_for_backends_waits_for_a_running_benchmark(settings, service, monkeypatch):
    monkeypatch.setattr("edgegauge.environment.capture", lambda **_: {"backends": []})
    other = Service(settings)
    with service.exclusive():
        assert code(lambda: other.environment(timeout=0.1)) == "benchmark_running"
    assert other.environment(timeout=0.1) == {"backends": []}


@pytest.fixture
def compiler(service, cpu_environment, monkeypatch):
    """Lets the CPU play TensorRT: a build step that writes a file, and rounds that need it."""
    environment = copy.deepcopy(cpu_environment)
    next(b for b in environment["backends"] if b["id"] == "tensorrt")["available"] = True
    service._environment = environment
    seen = []

    def work(task, **options):
        seen.append(task["task"])
        engine = Path(task.get("output", task["path"]))
        assert (engine.parent == service.settings.engines_dir) == (task["task"] != "answer")
        if task["task"] == "build":
            engine.write_bytes(Path(task["path"]).read_bytes())
            if options["should_stop"]():
                raise Cancelled
            return {"build_ns": 5_000_000, "engine_mb": 1.5}, {"memory": {"peak_mb": 10.0}}
        config = {**task["config"], "backend": "cpu"}
        return run_worker({**task, "config": config}, **{**options, "gpu": False})

    monkeypatch.setattr("edgegauge.service.run_worker", work)
    return seen


def test_an_engine_is_built_once_and_removed(service, register, fast_config, settings, compiler):
    model = service.store.get_model(register_quietly(service, register))
    run = service.submit(model.id, fast_config(backend="tensorrt", rounds=3))
    service.execute()
    done = service.store.get_run(run.id)
    assert done.status is RunStatus.COMPLETED
    assert compiler == ["build", "answer", "check", "round", "round", "round"]
    assert done.summary["cpu_difference"] == 0
    assert done.summary["build"] == {"ms": 5.0, "engine_mb": 1.5, "peak_memory_mb": 10.0}
    assert done.environment["effective_threads"] is None
    assert list(settings.engines_dir.iterdir()) == []


def test_cancelling_a_build_stops_the_run(service, register, fast_config, settings, compiler):
    model = service.store.get_model(register_quietly(service, register))
    run = service.submit(model.id, fast_config(backend="tensorrt"))
    cancel = service.store.cancel_requested
    service.store.cancel_requested = lambda _: True
    service.execute()
    service.store.cancel_requested = cancel
    assert service.store.get_run(run.id).status is RunStatus.CANCELLED
    assert compiler == ["build"]
    assert list(settings.engines_dir.iterdir()) == []


@pytest.fixture
def with_cuda(service, cpu_environment, monkeypatch):
    """Lets the CPU play CUDA. Tasks named in `broken` fail, as they do for a model too large."""
    environment = copy.deepcopy(cpu_environment)
    next(b for b in environment["backends"] if b["id"] == "cuda")["available"] = True
    service._environment = environment
    broken = set()

    def on_the_cpu(task, **options):
        if task["task"] in broken:
            raise EdgeGaugeError("memory_limit", "The worker used too much.")
        config = {**task.get("config", {}), "backend": "cpu"}
        return run_worker({**task, "config": config}, **{**options, "gpu": False})

    monkeypatch.setattr(module, "run_worker", on_the_cpu)
    return broken


def test_results_are_compared_with_the_cpu(service, register, fast_config, settings, with_cuda):
    model = register(b.linear())
    assert [c.cpu_difference for c in model.checks] == [None, 0]
    run = service.submit(model.id, fast_config(backend="cuda"))
    service.execute()
    assert service.store.get_run(run.id).summary["cpu_difference"] == 0
    assert list(settings.engines_dir.iterdir()) == []


def test_a_gpu_works_for_a_model_that_the_cpu_cannot_run(
    service, register, fast_config, settings, with_cuda
):
    with_cuda.add("answer")
    model = register(b.linear())
    check = model.check_for("cuda")
    assert (check.ok, check.cpu_difference) == (True, None)
    run = service.submit(model.id, fast_config(backend="cuda"))
    service.execute()
    done = service.store.get_run(run.id)
    assert (done.status, done.summary["cpu_difference"]) == (RunStatus.COMPLETED, None)
    assert list(settings.engines_dir.iterdir()) == []


def test_a_gpu_run_says_when_it_means_little(
    service, register, fast_config, with_cuda, monkeypatch
):
    model = register(b.linear())
    on_the_cpu = module.run_worker
    placed = [
        {"CUDA": {"Reshape": 1}, "CPU": {"QLinearConv": 3}},
        {"CUDA": {"Conv": 3}, "CPU": {"Shape": 2}},
    ]

    differences = [0.98, 0.18]  # A wrong result, and an 8-bit model that rounds differently

    def pretend(task, **options):
        result, resources = on_the_cpu(task, **options)
        if task["task"] == "check":
            result["cpu_difference"] = differences.pop(0)
        return {**result, "operators": placed[0]}, resources

    monkeypatch.setattr(module, "run_worker", pretend)
    codes = []
    for _ in range(2):
        run = service.submit(model.id, fast_config(backend="cuda", iterations=100))
        service.execute()
        summary = service.store.get_run(run.id).summary
        assert summary["operators"] == placed.pop(0)
        codes.append({w["code"] for w in summary["warnings"]} & {"mostly_cpu", "wrong_result"})
    assert codes == [{"mostly_cpu", "wrong_result"}, set()]


def test_a_new_power_mode_is_noticed_while_the_server_runs(
    service, register, fast_config, monkeypatch
):
    register(b.linear())
    runs = []
    for mode in ("MAXN", "5W"):
        monkeypatch.setattr("edgegauge.environment._power_mode", lambda mode=mode: mode)
        runs.append(service.submit("model", fast_config()).id)
        service.execute()
    modes = [service.store.get_run(i).environment["power_mode"] for i in runs]
    assert modes == ["MAXN", "5W"]
    result = service.compare(runs[0], runs[1:], Thresholds())["candidates"][0]
    assert result["verdict"] == "not_comparable"


def test_settings_of_another_runtime_are_refused(service, register, fast_config, compiler):
    model = register_quietly(service, register)
    for setting in ({"intra_op_threads": 2}, {"graph_optimization": "basic"}):
        config = fast_config(backend="tensorrt", **setting)
        assert code(service.submit, model, config) == "unused_setting"


def test_interrupting_leaves_no_running_run(service, register, fast_config):
    register(b.linear())
    run = service.submit("model", fast_config())

    def interrupt(*_):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        service.execute(on_progress=interrupt)
    assert service.store.get_run(run.id).error_code == "interrupted"


def test_errors_do_not_reveal_where_files_are(service, register, fast_config, settings):
    model = register(b.linear())
    service.model_path(model.sha256).write_bytes(b"damaged")
    run = service.submit("model", fast_config())
    service.execute()
    message = service.store.get_run(run.id).error_message
    assert "the model file" in message
    assert str(settings.data_dir) not in message


def test_a_new_start_removes_leftovers_of_a_killed_process(service, settings, monkeypatch):
    engine = settings.engines_dir / "dead.engine"
    old, new = (settings.models_dir / f"{name}.upload" for name in ("old", "new"))
    for path in (engine, old, new):
        path.write_bytes(b"x")
    os.utime(old, (0, 0))
    monkeypatch.setattr("edgegauge.environment.capture", lambda **_: {"backends": []})
    service.refresh_environment()
    assert [p.exists() for p in (engine, old, new)] == [False, False, True]


def test_deleting_and_registering_the_same_file_at_once(service, register, monkeypatch):
    model = register(b.linear())
    again = model.model_copy(update={"id": "again", "version": "2"})
    monkeypatch.setattr(service, "_check_upload", lambda *_: again)
    delete, threads = service.store.delete_model, []

    def delete_while_someone_registers(ident):
        unused = delete(ident)
        threads.append(
            threading.Thread(target=register, args=(b.linear(),), kwargs={"version": "2"})
        )
        threads[0].start()
        threads[0].join(timeout=0.5)
        return unused

    monkeypatch.setattr(service.store, "delete_model", delete_while_someone_registers)
    service.delete_model(model.id)
    threads[0].join()
    assert service.store.get_model("model:2")
    assert service.model_path(model.sha256).exists()


@pytest.mark.skipif(os.name != "posix", reason="Windows has no such permission bits")
def test_other_accounts_cannot_read_the_data(service, settings):
    assert settings.data_dir.stat().st_mode & 0o077 == 0


def test_deleting_a_model_removes_its_file_and_runs(service, register, fast_config, settings):
    register(b.linear())
    run = service.submit("model", fast_config())
    service.execute()
    service.delete_model("model:1")
    assert list(settings.models_dir.iterdir()) == []
    assert code(service.store.get_run, run.id) == "not_found"
