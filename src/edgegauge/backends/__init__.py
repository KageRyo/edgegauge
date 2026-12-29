"""Execution backends. To add one, implement `Backend` and list it in `BACKENDS`."""

from __future__ import annotations

from edgegauge.backends.base import Backend, BackendUnavailable, Session
from edgegauge.backends.ort import OrtBackend
from edgegauge.errors import EdgeGaugeError

BACKENDS: dict[str, Backend] = {
    backend.id: backend
    for backend in (
        OrtBackend("cpu", "ONNX Runtime CPU", "cpu", "CPUExecutionProvider"),
        OrtBackend("cuda", "ONNX Runtime CUDA", "gpu", "CUDAExecutionProvider"),
    )
}


def get_backend(backend_id: str) -> Backend:
    try:
        return BACKENDS[backend_id]
    except KeyError:
        raise EdgeGaugeError(
            "unknown_backend",
            f"Unknown backend '{backend_id}'. Choose one of: {', '.join(BACKENDS)}.",
            status=422,
        ) from None


__all__ = ["BACKENDS", "Backend", "BackendUnavailable", "Session", "get_backend"]
