"""What the benchmark needs from an inference runtime."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np

from edgegauge.inputs import Feeds


class BackendUnavailable(Exception):
    """The backend cannot run on this machine. The message says why."""


class Session(Protocol):
    def run(self, feeds: Feeds) -> list[np.ndarray[Any, Any]]:
        """Run one inference and return the outputs in host memory. Must be thread-safe."""
        ...

    def placement(self) -> dict[str, int]:
        """Number of graph nodes per device or provider, or an empty dict if unknown."""
        ...


class Backend(Protocol):
    id: str
    label: str
    device: Literal["cpu", "gpu"]

    def prepare(self) -> None:
        """Import the runtime and its libraries, so that load time does not include it."""
        ...

    def probe(self) -> None:
        """Run something small for real. Raise BackendUnavailable if it does not work."""
        ...

    def load(self, model: Path | bytes, *, threads: int = 0, optimization: str = "all") -> Session:
        """Load a model. Raise instead of silently using another device."""
        ...
