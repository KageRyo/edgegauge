"""TensorRT backend. This module is only imported inside worker processes.

TensorRT compiles a model for one GPU before it can run it. That takes seconds to minutes, so
it is separate from loading: `build` returns the compiled engine and `load` opens it.

It works with TensorRT 8.2 (JetPack 4.6) and newer. The precision always follows the model
file: 16-bit weights run in FP16, QuantizeLinear/DequantizeLinear pairs run in INT8.
"""

from __future__ import annotations

import ctypes
import io
import json
import queue
import sys
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from edgegauge.backends.base import BackendUnavailable, Placement, tiny_model
from edgegauge.inputs import Feeds

_DTYPES = {
    "FLOAT": "float32",
    "HALF": "float16",
    "INT8": "int8",
    "UINT8": "uint8",
    "INT32": "int32",
    "INT64": "int64",
    "BOOL": "bool",
}

# How the versions of TensorRT name data types when they describe an engine
_PRECISIONS = {
    "FP32": "FP32",
    "Float": "FP32",
    "FP16": "FP16",
    "Half": "FP16",
    "INT8": "INT8",
    "Int8": "INT8",
    "Int32": "INT32",
    "Int64": "INT64",
}


class TensorRtBackend:
    id = "tensorrt"
    label = "TensorRT"
    device: Literal["cpu", "gpu"] = "gpu"

    def prepare(self) -> None:
        # Nothing touches the GPU yet. Starting CUDA is part of loading, as in ONNX Runtime.
        _import()

    def version(self) -> str:
        return f"TensorRT {_import().__version__}"

    def probe(self) -> None:
        self.prepare()
        engine = self.build(tiny_model(), {"x": (1,)})
        self.load(engine).run({"x": np.zeros((1,), dtype=np.float32)})

    def build(self, model: Path | bytes, shapes: dict[str, tuple[int, ...]]) -> bytes:
        """An operator without a GPU version is an error: TensorRT has no CPU to fall back to."""
        import onnx

        trt = _import()
        _Cuda().use()
        parsed = onnx.load_from_string(model if isinstance(model, bytes) else model.read_bytes())
        for value in parsed.graph.input:
            if value.name in shapes:
                sizes = zip(value.type.tensor_type.shape.dim, shapes[value.name], strict=True)
                for dim, size in sizes:
                    dim.dim_value = size
        # Shapes noted for a dynamic size would contradict the fixed one.
        del parsed.graph.value_info[:]

        logger = _logger(trt)
        builder = trt.Builder(logger)
        config = builder.create_builder_config()
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        flags = trt.NetworkDefinitionCreationFlag
        if hasattr(flags, "STRONGLY_TYPED"):
            network = builder.create_network(1 << int(flags.STRONGLY_TYPED))
        else:
            # Before version 10 the builder picks the precision, among those it is allowed to use.
            network = builder.create_network(1 << int(flags.EXPLICIT_BATCH))
            if _widen(parsed):
                config.set_flag(trt.BuilderFlag.FP16)
            if any(n.op_type == "QuantizeLinear" for n in parsed.graph.node):
                config.set_flag(trt.BuilderFlag.INT8)

        parser = trt.OnnxParser(network, logger)
        if not parser.parse(parsed.SerializeToString()):
            problems = [parser.get_error(i) for i in range(parser.num_errors)]
            nodes = parsed.graph.node
            details = [
                f"Operator {nodes[p.node()].op_type}: {p.desc()}"
                if 0 <= p.node() < len(nodes)
                else p.desc()
                for p in problems
            ]
            raise ValueError(f"TensorRT cannot read this model. {logger.explain(details)}")
        engine = builder.build_serialized_network(network, config)
        if engine is None:
            raise ValueError(f"TensorRT cannot compile this model. {logger.explain()}")
        # Old versions list the outputs in an order of their own, so the right one goes along.
        order = json.dumps([o.name for o in parsed.graph.output]).encode()
        return len(order).to_bytes(4, "little") + order + bytes(engine)

    def load(
        self,
        model: Path | bytes,
        *,
        threads: int = 0,
        optimization: str = "all",
        clients: int = 1,
    ) -> TensorRtSession:
        """Open an engine made by `build`. Threads and graph optimization are ORT settings."""
        # Reading in parts keeps a second copy of the engine out of memory and out of the load time.
        with io.BytesIO(model) if isinstance(model, bytes) else model.open("rb", 0) as file:
            outputs = json.loads(file.read(int.from_bytes(file.read(4), "little")))
            return TensorRtSession(file.read(), outputs, clients)


class TensorRtSession:
    """One engine, with an execution context per client because a context is not thread-safe."""

    def __init__(self, content: bytes, outputs: list[str], clients: int) -> None:
        trt = _import()
        self._cuda = _Cuda()
        self._cuda.use()
        self._json = trt.LayerInformationFormat.JSON
        self._logger = _logger(trt)
        self._runtime = trt.Runtime(self._logger)
        self._engine = self._runtime.deserialize_cuda_engine(content)
        if self._engine is None:
            raise ValueError(f"TensorRT cannot open the engine. {self._logger.explain()}")
        tensors = list(_tensors(trt, self._engine))
        for tensor in tensors:
            if any(size < 0 for size in tensor.shape):
                raise ValueError(
                    f"The size of '{tensor.name}' depends on the data. The TensorRT backend needs "
                    "outputs with a fixed size."
                )
        self._idle: queue.SimpleQueue[_Context] = queue.SimpleQueue()
        for _ in range(clients):
            self._idle.put(_Context(self._cuda, self._engine, tensors, outputs))

    def run(self, feeds: Feeds) -> list[np.ndarray[Any, Any]]:
        context = self._idle.get()
        try:
            return context.run(feeds)
        finally:
            self._idle.put(context)

    def placement(self) -> Placement:
        """TensorRT fuses operators into layers, so this counts layers and their data types."""
        text = self._engine.create_engine_inspector().get_engine_information(self._json)
        found: Counter[str] = Counter()
        for layer in json.loads(text).get("Layers", []):
            if isinstance(layer, dict):
                output = (layer.get("Outputs") or [{}])[0]
                text = output.get("Datatype") or output.get("Format/Datatype") or ""
                kind = next((k for word, k in _PRECISIONS.items() if word in text), "")
                found[f"{layer.get('LayerType', 'Layer')} {kind}".strip()] += 1
        return {"TensorRT": dict(found.most_common())}


@dataclass(frozen=True)
class _Tensor:
    name: str
    is_input: bool
    dtype: np.dtype[Any]
    shape: tuple[int, ...]

    @property
    def size_bytes(self) -> int:
        return max(int(np.prod(self.shape, dtype=np.int64)) * self.dtype.itemsize, 1)


def _tensors(trt: Any, engine: Any) -> Iterator[_Tensor]:
    if hasattr(engine, "num_io_tensors"):
        for name in (engine.get_tensor_name(i) for i in range(engine.num_io_tensors)):
            is_input = engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
            dtype, shape = engine.get_tensor_dtype(name), engine.get_tensor_shape(name)
            yield _Tensor(name, is_input, np.dtype(_DTYPES[dtype.name]), tuple(shape))
        return
    # Before version 8.5 tensors were addressed by their position.
    for i in range(engine.num_bindings):
        dtype, shape = engine.get_binding_dtype(i), engine.get_binding_shape(i)
        yield _Tensor(
            engine.get_binding_name(i),
            engine.binding_is_input(i),
            np.dtype(_DTYPES[dtype.name]),
            tuple(shape),
        )


class _Context:
    """Buffers on the GPU, a stream and an execution context for one caller at a time."""

    def __init__(
        self, cuda: _Cuda, engine: Any, tensors: list[_Tensor], outputs: list[str]
    ) -> None:
        self._cuda = cuda
        self._outputs = outputs
        self._context = engine.create_execution_context()
        if self._context is None:
            raise RuntimeError("TensorRT could not allocate memory for an execution context.")
        self._stream = cuda.stream()
        self._buffers = [(tensor, cuda.allocate(tensor.size_bytes)) for tensor in tensors]
        self._by_name = hasattr(self._context, "execute_async_v3")
        if self._by_name:
            for tensor, address in self._buffers:
                self._context.set_tensor_address(tensor.name, address)

    def run(self, feeds: Feeds) -> list[np.ndarray[Any, Any]]:
        self._cuda.use()
        results: dict[str, np.ndarray[Any, Any]] = {}
        for tensor, address in self._buffers:
            if tensor.is_input:
                if tensor.name not in feeds:
                    raise ValueError(
                        f"TensorRT renamed an input to '{tensor.name}'. This happens when an "
                        "input is also an output of the model."
                    )
                # Versions before 10 have no 64-bit types and expect 32 bits instead.
                array = np.asarray(feeds[tensor.name], dtype=tensor.dtype, order="C")
                if array.shape != tensor.shape:
                    raise ValueError(
                        f"'{tensor.name}' has shape {array.shape}, the engine was built for "
                        f"{tensor.shape}."
                    )
                self._cuda.copy_in(address, array, self._stream)
        if self._by_name:
            started = self._context.execute_async_v3(self._stream)
        else:
            started = self._context.execute_async_v2([a for _, a in self._buffers], self._stream)
        if started is False:
            raise RuntimeError("TensorRT could not run the engine.")
        for tensor, address in self._buffers:
            if not tensor.is_input:
                array = np.empty(tensor.shape, dtype=tensor.dtype)
                self._cuda.copy_out(array, address, self._stream)
                results[tensor.name] = array
        self._cuda.wait(self._stream)
        return [results[name] for name in self._outputs]


class _Cuda:
    """The few CUDA driver calls that are needed, without another Python package.

    Nothing is freed, because a worker process ends after its task.
    """

    def __init__(self) -> None:
        name = "nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1"
        try:
            self._driver = ctypes.CDLL(name)
        except OSError as error:
            raise BackendUnavailable(f"The NVIDIA driver was not found: {error}") from error
        device, self._context = ctypes.c_int(), ctypes.c_void_p()
        try:
            self._call("cuInit", 0)
            self._call("cuDeviceGet", ctypes.byref(device), 0)
            # The same context that TensorRT uses.
            self._call("cuDevicePrimaryCtxRetain", ctypes.byref(self._context), device)
        except RuntimeError as error:
            raise BackendUnavailable(str(error)) from error

    def _call(self, name: str, *arguments: Any) -> None:
        code = getattr(self._driver, name)(*arguments)
        if code:
            text = ctypes.c_char_p()
            self._driver.cuGetErrorName(code, ctypes.byref(text))
            raise RuntimeError(f"{name} failed: {(text.value or b'unknown error').decode()}")

    def use(self) -> None:
        """Every thread has to say which context it works in."""
        self._call("cuCtxSetCurrent", self._context)

    def stream(self) -> int:
        stream = ctypes.c_void_p()
        self._call("cuStreamCreate", ctypes.byref(stream), 0)
        return stream.value or 0

    def allocate(self, size: int) -> int:
        address = ctypes.c_uint64()
        self._call("cuMemAlloc_v2", ctypes.byref(address), ctypes.c_size_t(size))
        return address.value

    def copy_in(self, address: int, array: np.ndarray[Any, Any], stream: int) -> None:
        self._call(
            "cuMemcpyHtoDAsync_v2",
            ctypes.c_uint64(address),
            ctypes.c_void_p(array.ctypes.data),
            ctypes.c_size_t(array.nbytes),
            ctypes.c_void_p(stream),
        )

    def copy_out(self, array: np.ndarray[Any, Any], address: int, stream: int) -> None:
        self._call(
            "cuMemcpyDtoHAsync_v2",
            ctypes.c_void_p(array.ctypes.data),
            ctypes.c_uint64(address),
            ctypes.c_size_t(array.nbytes),
            ctypes.c_void_p(stream),
        )

    def wait(self, stream: int) -> None:
        self._call("cuStreamSynchronize", ctypes.c_void_p(stream))


def _widen(model: Any) -> bool:
    """Turn 16-bit numbers into 32-bit ones everywhere and say whether there were any.

    TensorRT 8 accepts 16-bit weights and then calculates wrong results with them. For MobileNetV2
    on a Jetson Nano the cosine similarity with the CPU was 0.25. Given the same weights in 32 bits,
    it may still use its 16-bit kernels, and the results are right.
    """
    from onnx import TensorProto, numpy_helper

    half, full, found = TensorProto.FLOAT16, TensorProto.FLOAT, False
    for graph in _graphs(model.graph):
        attributes = [a for node in graph.node for a in node.attribute]
        constants = [*graph.initializer, *(a.t for a in attributes if a.HasField("t"))]
        for tensor in (t for t in constants if t.data_type == half):
            wide = numpy_helper.to_array(tensor).astype(np.float32)
            tensor.CopyFrom(numpy_helper.from_array(wide, tensor.name))
            found = True
        # The type that Cast, EyeLike and the random operators produce
        for attribute in (a for a in attributes if a.name in ("to", "dtype") and a.i == half):
            attribute.i = full
            found = True
        for value in [*graph.input, *graph.output, *graph.value_info]:
            if value.type.tensor_type.elem_type == half:
                value.type.tensor_type.elem_type = full
                found = True
    return found


def _graphs(graph: Any) -> Iterator[Any]:
    """The graph and those inside it, for example the two branches of an If."""
    yield graph
    for node in graph.node:
        for attribute in node.attribute:
            for inner in [*attribute.graphs, *([attribute.g] if attribute.HasField("g") else [])]:
                yield from _graphs(inner)


def _import() -> Any:
    try:
        import tensorrt
    except (ImportError, OSError) as error:
        raise BackendUnavailable(f"TensorRT for Python is not installed: {error}") from error
    if not hasattr(tensorrt, "Builder"):
        raise BackendUnavailable("The TensorRT package is there, but its libraries did not load.")
    return tensorrt


def _logger(trt: Any) -> Any:
    class Logger(trt.ILogger):  # type: ignore[misc]
        """Keeps error messages, because most calls only return None when they fail."""

        def __init__(self) -> None:
            super().__init__()
            self.errors: list[str] = []

        def log(self, severity: Any, message: str) -> None:
            if severity in (trt.ILogger.Severity.ERROR, trt.ILogger.Severity.INTERNAL_ERROR):
                self.errors.append(message)

        def explain(self, details: list[str] | None = None) -> str:
            text = " ".join(dict.fromkeys(details or self.errors))
            # After the reason, the parser prints the whole node and its own call stack.
            return text.split("ModelImporter.cpp")[0].strip()[:400]

    return Logger()
