"""Registration and execution with real worker processes."""

import builders as b
import pytest

from edgegauge.errors import EdgeGaugeError
from edgegauge.schemas import RunStatus, Thresholds
from edgegauge.service import Service


def code(call, *args, **kwargs):
    with pytest.raises(EdgeGaugeError) as caught:
        call(*args, **kwargs)
    return caught.value.code


def test_registering_twice_is_safe_but_versions_are_fixed(service, register, settings):
    first = register(b.linear(scale=2.0))
    assert register(b.linear(scale=2.0)).id == first.id
    assert code(register, b.linear(scale=3.0)) == "version_exists"
    assert [p.name for p in settings.models_dir.iterdir()] == [f"{first.sha256}.onnx"]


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
    speed = summary["throughput"]
    assert speed["items_per_second"] == pytest.approx(4 * speed["inferences_per_second"])
    samples = service.store.samples(run.id)
    assert [(s[0], s[1]) for s in samples] == [(r, i) for r in (1, 2) for i in range(20)]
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


def test_interrupting_leaves_no_running_run(service, register, fast_config):
    register(b.linear())
    run = service.submit("model", fast_config())

    def interrupt(*_):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        service.execute(on_progress=interrupt)
    assert service.store.get_run(run.id).error_code == "interrupted"


def test_deleting_a_model_removes_its_file_and_runs(service, register, fast_config, settings):
    register(b.linear())
    run = service.submit("model", fast_config())
    service.execute()
    service.delete_model("model:1")
    assert list(settings.models_dir.iterdir()) == []
    assert code(service.store.get_run, run.id) == "not_found"
