"""TensorRT on a real GPU. Skipped where TensorRT or a device is missing."""

import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import builders as b
import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from edgegauge.backends import BackendUnavailable
from edgegauge.backends.ort import OrtBackend
from edgegauge.backends.trt import TensorRtBackend, _widen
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
def on_gpu(service):
    """The service with TensorRT switched on."""
    status, _ = run_worker(
        {"task": "probe", "backend": "tensorrt"}, timeout=120, memory_mb=4096, gpu=True
    )
    if not status["available"]:
        pytest.skip(status["reason"])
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


# The tests with worker processes come first. The others start CUDA in this process, and a board
# with 2 GB has no room for both.


def test_a_model_without_a_gpu_version_fails_openly(on_gpu, register, fast_config):
    node = helper.make_node("Det", ["x"], ["y"])  # TensorRT has no such operator.
    x, y = b.value("x", b.FLOAT, [2, 2]), b.value("y", b.FLOAT, [])
    model = register(b.model([node], [x], [y]))
    assert model.check_for("cpu").ok
    check = model.check_for("tensorrt")
    assert not check.ok
    assert "Operator Det" in check.message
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
    assert done.summary["build"]["ms"] > 0
    assert done.summary["build"]["engine_mb"] > 0
    assert done.summary["cpu_difference"] < 0.001
    assert list(settings.engines_dir.iterdir()) == []
    result = on_gpu.compare(base.id, [run.id], Thresholds())["candidates"][0]
    assert result["blockers"] == []
    assert [c["factor"] for c in result["changed"]] == ["backend"]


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
    # Version 8 picks the faster precision itself, and for so small a model that may be 32 bits.
    allowed = [precision, "FP32"] if "TensorRT 8." in tensorrt.version() else [precision]
    assert any(p in kind for kind in session.placement()["TensorRT"] for p in allowed)


def test_old_versions_get_weights_in_32_bits():
    """Needs no TensorRT. Version 8 calculates wrong results with 16-bit weights."""
    half = numpy_helper.from_array(np.array([1.5], dtype=np.float16), "w")

    def branch(name):
        constant = helper.make_node("Constant", [], [name], value=half)
        return helper.make_graph([constant], name, [], [b.value(name, TensorProto.FLOAT16, [1])])

    yes = helper.make_tensor("yes", TensorProto.BOOL, [], [True])
    nodes = [
        helper.make_node("Constant", [], ["yes"], value=yes),
        helper.make_node("If", ["yes"], ["c"], then_branch=branch("a"), else_branch=branch("b")),
        helper.make_node("Cast", ["x"], ["h"], to=TensorProto.FLOAT16),
        helper.make_node("Mul", ["h", "w"], ["m"]),
        helper.make_node("Add", ["m", "c"], ["y"]),
    ]
    x, y = b.value("x", b.FLOAT, [1]), b.value("y", TensorProto.FLOAT16, [1])
    model = b.model(nodes, [x], [y], [half])
    assert _widen(model)
    onnx.checker.check_model(model, full_check=True)
    found = OrtBackend("cpu", "", "cpu", "CPUExecutionProvider").load(model.SerializeToString())
    result = found.run({"x": np.array([2.0], dtype=np.float32)})[0]
    assert (result.dtype, result.tolist()) == (np.float32, [4.5])
    assert not _widen(model)


def test_old_versions_calculate_16_bit_models_correctly(tensorrt, monkeypatch):
    """Version 10 still knows the old way, so this can be tested without a Jetson."""
    trt = pytest.importorskip("tensorrt")
    flags = trt.NetworkDefinitionCreationFlag
    if not hasattr(flags, "EXPLICIT_BATCH"):
        pytest.skip("this version has only the new way")

    class Old:
        NetworkDefinitionCreationFlag = SimpleNamespace(EXPLICIT_BATCH=flags.EXPLICIT_BATCH)

        def __getattr__(self, name):
            return getattr(trt, name)

    monkeypatch.setattr("edgegauge.backends.trt._import", Old)
    model = convolution(TensorProto.FLOAT16)
    x = np.random.default_rng(2).random((1, 3, 16, 16)).astype(np.float16)
    expected = OrtBackend("cpu", "", "cpu", "CPUExecutionProvider").load(model).run({"x": x})[0]
    found = tensorrt.load(tensorrt.build(model, {"x": x.shape})).run({"x": x})[0]
    assert found.dtype == np.float32
    assert np.abs(found - expected.astype(np.float32)).max() < 2e-2


def two_in_two_out():
    """sum = a + s and scaled = a * s, for a matrix a and a single number s"""
    nodes = [
        helper.make_node("Mul", ["a", "s"], ["scaled"]),
        helper.make_node("Add", ["a", "s"], ["sum"]),
    ]
    inputs = [b.value("s", b.FLOAT, []), b.value("a", b.FLOAT, [2, 3])]
    outputs = [b.value("sum", b.FLOAT, [2, 3]), b.value("scaled", b.FLOAT, [2, 3])]
    return b.model(nodes, inputs, outputs).SerializeToString()


def test_several_tensors_and_an_error_in_between(tensorrt):
    session = tensorrt.load(tensorrt.build(two_in_two_out(), {"s": (), "a": (2, 3)}))
    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    feeds = {"a": a, "s": np.asarray(3, dtype=np.float32)}
    for _ in range(2):
        total, scaled = session.run(feeds)
        assert session._idle.qsize() == 1
        np.testing.assert_allclose(total, a + 3)
        np.testing.assert_allclose(scaled, a * 3)
        # The only context has to be free again after a failed call.
        with pytest.raises(ValueError, match="was built for"):
            session.run({**feeds, "a": a[:1]})
        assert session._idle.qsize() == 1


def test_outputs_come_in_the_order_of_the_model(tensorrt):
    """Version 8 lists them in another order. The engine file says which one is right."""
    engine = tensorrt.build(two_in_two_out(), {"s": (), "a": (2, 3)})
    size = int.from_bytes(engine[:4], "little")
    assert json.loads(engine[4 : 4 + size]) == ["sum", "scaled"]
    swapped = json.dumps(["scaled", "sum", "scaled"]).encode()
    session = tensorrt.load(len(swapped).to_bytes(4, "little") + swapped + engine[4 + size :])
    feeds = {"a": np.ones((2, 3), dtype=np.float32), "s": np.asarray(3, dtype=np.float32)}
    assert [array[0, 0] for array in session.run(feeds)] == [3, 4, 3]


def test_a_refusal_of_the_engine_is_an_error(tensorrt):
    session = tensorrt.load(tensorrt.build(b.linear().SerializeToString(), {"x": (1, 4)}))

    class Refuses:
        execute_async_v2 = execute_async_v3 = staticmethod(lambda *_: False)

    context = session._idle.get()
    context._context = Refuses()
    session._idle.put(context)
    with pytest.raises(RuntimeError, match="could not run"):
        session.run({"x": np.zeros((1, 4), dtype=np.float32)})


def test_clients_do_not_mix_up_their_data(tensorrt):
    session = tensorrt.load(
        tensorrt.build(b.linear().SerializeToString(), {"x": (1, 4)}), clients=4
    )

    def ask(i):
        x = np.full((1, 4), i, dtype=np.float32)
        return np.array_equal(session.run({"x": x})[0], 2 * x)

    with ThreadPoolExecutor(8) as pool:
        assert all(pool.map(ask, range(400)))
