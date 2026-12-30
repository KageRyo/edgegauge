"""TensorRT on a real GPU. Skipped where TensorRT or a device is missing."""

from concurrent.futures import ThreadPoolExecutor

import builders as b
import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from edgegauge.backends import BackendUnavailable
from edgegauge.backends.ort import OrtBackend
from edgegauge.backends.trt import TensorRtBackend
from edgegauge.errors import EdgeGaugeError
from edgegauge.schemas import RunStatus, Thresholds
from edgegauge.supervisor import run_worker

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def tensorrt():
    backend = TensorRtBackend()
    try:
        backend.probe()
    except BackendUnavailable as error:
        pytest.skip(str(error))
    return backend


@pytest.fixture
def on_gpu(service, tensorrt):
    """The service with TensorRT switched on."""
    status, _ = run_worker(
        {"task": "probe", "backend": "tensorrt"}, timeout=120, memory_mb=4096, gpu=True
    )
    keep = [x for x in service._environment["backends"] if x["id"] != "tensorrt"]
    entry = {"id": "tensorrt", "label": "TensorRT", "device": "gpu", **status}
    service._environment = {**service._environment, "backends": [*keep, entry]}
    return service


def convolution(kind=TensorProto.FLOAT, *, quantized=False):
    """x -> Conv -> y, optionally with 16-bit weights or 8-bit steps around the convolution."""
    dtype = helper.tensor_dtype_to_np_dtype(kind)
    weights = np.random.default_rng(1).normal(size=(4, 3, 3, 3)).astype(dtype)
    constants = [numpy_helper.from_array(weights, "w")]
    source, weight, nodes = "x", "w", []
    if quantized:
        for name, values in (("x", 1 / 127), ("w", float(np.abs(weights).max()) / 127)):
            constants.append(numpy_helper.from_array(np.float32(values), f"{name}_s"))
            constants.append(numpy_helper.from_array(np.int8(0), f"{name}_z"))
            scale = [f"{name}_s", f"{name}_z"]
            nodes.append(helper.make_node("QuantizeLinear", [name, *scale], [f"{name}_q"]))
            nodes.append(helper.make_node("DequantizeLinear", [f"{name}_q", *scale], [f"{name}_d"]))
        source, weight = "x_d", "w_d"
    nodes.append(helper.make_node("Conv", [source, weight], ["y"], kernel_shape=[3, 3]))
    x, y = b.value("x", kind, ["n", 3, 16, 16]), b.value("y", kind, ["n", 4, 14, 14])
    made = b.model(nodes, [x], [y], constants)
    made.opset_import[0].version = 13
    return made.SerializeToString()


@pytest.mark.parametrize(
    ("options", "precision", "tolerance"),
    [
        ({}, "FP32", 1e-4),
        ({"kind": TensorProto.FLOAT16}, "FP16", 2e-2),
        ({"quantized": True}, "INT8", 0.1),
    ],
)
def test_results_match_the_cpu_in_every_precision(tensorrt, options, precision, tolerance):
    model = convolution(**options)
    dtype = np.float16 if "kind" in options else np.float32
    x = np.random.default_rng(2).random((2, 3, 16, 16)).astype(dtype)
    expected = OrtBackend("cpu", "", "cpu", "CPUExecutionProvider").load(model).run({"x": x})[0]
    try:
        engine = tensorrt.build(model, {"x": x.shape})
    except ValueError as error:
        if "hardware with Int8 support" in str(error):
            pytest.skip("this GPU cannot run INT8, for example the one of a Jetson Nano")
        raise
    session = tensorrt.load(engine)
    found = session.run({"x": x})[0]
    assert found.shape == expected.shape
    assert np.abs(found.astype("f4") - expected.astype("f4")).max() < tolerance
    assert any(precision in kind for kind in session.placement()["TensorRT"])


def test_clients_do_not_mix_up_their_data(tensorrt):
    session = tensorrt.load(
        tensorrt.build(b.linear().SerializeToString(), {"x": (1, 4)}), clients=4
    )

    def ask(i):
        x = np.full((1, 4), i, dtype=np.float32)
        return np.array_equal(session.run({"x": x})[0], 2 * x)

    with ThreadPoolExecutor(8) as pool:
        assert all(pool.map(ask, range(400)))


def test_a_model_without_a_gpu_version_fails_openly(on_gpu, register, fast_config):
    node = helper.make_node("Det", ["x"], ["y"])  # TensorRT has no such operator.
    x, y = b.value("x", b.FLOAT, [2, 2]), b.value("y", b.FLOAT, [])
    model = register(b.model([node], [x], [y]))
    assert model.check_for("cpu").ok
    check = model.check_for("tensorrt")
    assert not check.ok
    assert "TensorRT cannot" in check.message
    with pytest.raises(EdgeGaugeError, match="failed its test on tensorrt"):
        on_gpu.submit(model.id, fast_config(backend="tensorrt"))


def test_a_run_keeps_build_load_and_inference_apart(on_gpu, register, fast_config, settings):
    model = register(convolution())
    run = on_gpu.submit(model.id, fast_config(backend="tensorrt", concurrency=2))
    base = on_gpu.submit(model.id, fast_config(concurrency=2))
    on_gpu.execute([run.id, base.id])
    done = on_gpu.store.get_run(run.id)
    assert done.status is RunStatus.COMPLETED, done.error_message
    assert done.summary["errors"]["count"] == 0
    # Building takes far longer than anything after it, and is not part of any other figure.
    assert done.summary["build"]["ms"] > 10 * done.summary["load_ms"]["max"]
    assert done.summary["build"]["engine_mb"] > 0
    assert list(settings.engines_dir.iterdir()) == []
    result = on_gpu.compare(base.id, [run.id], Thresholds())["candidates"][0]
    assert result["blockers"] == []
    assert [c["factor"] for c in result["changed"]] == ["backend"]
