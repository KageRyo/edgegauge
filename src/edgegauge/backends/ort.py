"""ONNX Runtime backends. This module is only imported inside worker processes."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np

from edgegauge.backends.base import BackendUnavailable
from edgegauge.inputs import Feeds

_OPTIMIZATION = {
    "disabled": "ORT_DISABLE_ALL",
    "basic": "ORT_ENABLE_BASIC",
    "extended": "ORT_ENABLE_EXTENDED",
    "all": "ORT_ENABLE_ALL",
}


class OrtSession:
    def __init__(self, session: Any) -> None:
        self._session = session

    def run(self, feeds: Feeds) -> list[np.ndarray[Any, Any]]:
        return self._session.run(None, feeds)  # type: ignore[no-any-return]

    def placement(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for part in self._session.get_provider_graph_assignment_info():
            name = part.ep_name.removesuffix("ExecutionProvider")
            counts[name] = counts.get(name, 0) + len(part.get_nodes())
        return counts


class OrtBackend:
    def __init__(
        self, backend_id: str, label: str, device: Literal["cpu", "gpu"], provider: str
    ) -> None:
        self.id = backend_id
        self.label = label
        self.device = device
        self.provider = provider

    def prepare(self) -> None:
        import onnxruntime as ort

        if self.device == "gpu" and hasattr(ort, "preload_dlls"):
            # Finds the CUDA libraries that were installed as Python packages.
            ort.preload_dlls()

    def probe(self) -> None:
        import onnxruntime as ort

        self.prepare()
        if self.provider not in ort.get_available_providers():
            raise BackendUnavailable(
                f"The installed ONNX Runtime package was built without {self.provider}."
            )
        self.load(_identity_model()).run({"x": np.zeros((1,), dtype=np.float32)})

    def load(
        self, model: Path | bytes, *, threads: int = 0, optimization: str = "all"
    ) -> OrtSession:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.intra_op_num_threads = threads
        options.graph_optimization_level = getattr(
            ort.GraphOptimizationLevel, _OPTIMIZATION[optimization]
        )
        options.add_session_config_entry("session.record_ep_graph_assignment_info", "1")
        source = model if isinstance(model, bytes) else str(model)
        session = ort.InferenceSession(source, options, providers=[self.provider])
        # When a provider fails to start, ONNX Runtime prints a message and continues on the
        # CPU. For a benchmark that would label CPU numbers as GPU numbers.
        if self.provider not in session.get_providers():
            raise BackendUnavailable(
                f"{self.provider} did not start, and ONNX Runtime fell back to "
                f"{', '.join(session.get_providers())}. "
                "Check the driver, the CUDA libraries and whether a device is visible."
            )
        session.disable_fallback()
        return OrtSession(session)


def _identity_model() -> bytes:
    from onnx import TensorProto, helper

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])
    graph = helper.make_graph([helper.make_node("Add", ["x", "x"], ["y"])], "probe", [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    return bytes(model.SerializeToString())
