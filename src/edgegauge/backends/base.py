"""What the benchmark needs from an inference runtime."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

from edgegauge.inputs import Feeds

# Device or provider -> kind of operation -> how many of them run there.
Placement = dict[str, dict[str, int]]


class BackendUnavailable(Exception):
    """The backend cannot run on this machine. The message says why."""


class Session(Protocol):
    def run(self, feeds: Feeds) -> list[np.ndarray[Any, Any]]:
        """Run one inference and return the outputs in host memory. Must be thread-safe."""
        ...

    def placement(self) -> Placement:
        """Which operations run where, or an empty dict if unknown."""
        ...


class Backend(Protocol):
    id: str
    label: str
    device: Literal["cpu", "gpu"]

    def prepare(self) -> None:
        """Import the runtime and its libraries, so that load time does not include it."""
        ...

    def version(self) -> str:
        """Name and version of the runtime."""
        ...

    def probe(self) -> None:
        """Run something small for real. Raise BackendUnavailable if it does not work."""
        ...

    def load(
        self,
        model: Path | bytes,
        *,
        threads: int = 0,
        optimization: str = "all",
        clients: int = 1,
    ) -> Session:
        """Load a model for this many callers at once. Raise instead of silently using another
        device."""
        ...


@runtime_checkable
class CompilingBackend(Protocol):
    """A backend that has to compile a model for the device first. `load` then gets the result."""

    def build(self, model: Path | bytes, shapes: dict[str, tuple[int, ...]]) -> bytes:
        """Compile a model for exactly these input shapes."""
        ...


def tiny_model() -> bytes:
    """The smallest thing that proves a backend works: y = x + x."""
    from onnx import TensorProto, helper

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])
    graph = helper.make_graph([helper.make_node("Add", ["x", "x"], ["y"])], "probe", [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=7)
    return bytes(model.SerializeToString())
