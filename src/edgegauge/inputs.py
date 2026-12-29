"""Turn a model's input signature and a seed into the tensors used for a benchmark."""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np

from edgegauge.errors import EdgeGaugeError
from edgegauge.schemas import Dims, Ranges, TensorSpec

POOL_SIZE = 8
SUPPORTED_DTYPES = frozenset(
    {
        *("float16", "float32", "float64", "bool"),
        *("int8", "int16", "int32", "int64"),
        *("uint8", "uint16", "uint32", "uint64"),
    }
)

Feeds = dict[str, np.ndarray[Any, Any]]


def batch_dims(inputs: list[TensorSpec]) -> set[str]:
    """Names of dynamic dimensions at axis 0. By convention these are the batch size."""
    return {s.shape[0] for s in inputs if s.shape and isinstance(s.shape[0], str)}


def free_dims(inputs: list[TensorSpec]) -> list[str]:
    """Dynamic dimensions other than the batch size, in order of appearance."""
    batch = batch_dims(inputs)
    found: list[str] = []
    for spec in inputs:
        for dim in spec.shape or []:
            if isinstance(dim, str) and dim not in batch and dim not in found:
                found.append(dim)
    return found


def fixed_sizes(inputs: list[TensorSpec]) -> set[int] | None:
    """Batch sizes that make sense for a model with a fixed input, or None if it is dynamic.

    The input never changes for such a model. The batch size only says how many items one
    inference counts as: usually the first axis, but a [16000] audio clip or a [3, 224, 224]
    image is one item, and nothing in the file tells the difference.
    """
    if batch_dims(inputs):
        return None
    return {1, *(int(s.shape[0]) for s in inputs[:1] if s.shape)}


def resolve_shapes(inputs: list[TensorSpec], dims: Dims, batch_size: int) -> list[tuple[int, ...]]:
    known = {name for spec in inputs for name in spec.shape or [] if isinstance(name, str)}
    if unknown := sorted(set(dims) - known):
        raise EdgeGaugeError(
            "unknown_dimension",
            f"The model has no dynamic dimension named {', '.join(unknown)}.",
            status=422,
            details={"known": sorted(known)},
        )
    if taken := sorted(set(dims) & batch_dims(inputs)):
        raise EdgeGaugeError(
            "batch_dimension",
            f"'{taken[0]}' is the first axis, which EdgeGauge treats as the batch size. "
            "Set it with the batch size option.",
            status=422,
        )
    if missing := [d for d in free_dims(inputs) if d not in dims]:
        raise EdgeGaugeError(
            "dimension_required",
            "This model has dynamic dimensions that need a size: " + ", ".join(missing) + ".",
            status=422,
            details={"dims": missing},
        )
    fixed = fixed_sizes(inputs)
    if fixed is not None and batch_size not in fixed:
        allowed = " or ".join(str(n) for n in sorted(fixed))
        raise EdgeGaugeError(
            "fixed_batch",
            f"The input size of this model is fixed, so the batch size can only be {allowed}. "
            "Export it with a dynamic first dimension to test other sizes.",
            status=422,
            details={"allowed": sorted(fixed)},
        )
    sizes = dict.fromkeys(batch_dims(inputs), batch_size) | dims
    return [
        tuple(sizes[d] if isinstance(d, str) else d for d in spec.shape or []) for spec in inputs
    ]


def batch_bytes(inputs: list[TensorSpec], shapes: list[tuple[int, ...]]) -> int:
    return sum(
        math.prod(shape) * np.dtype(spec.dtype).itemsize
        for spec, shape in zip(inputs, shapes, strict=True)
    )


def check_ranges(inputs: list[TensorSpec], ranges: Ranges) -> None:
    by_name = {s.name: s for s in inputs}
    for name, (low, high) in ranges.items():
        if name not in by_name:
            raise EdgeGaugeError(
                "unknown_input",
                f"The model has no input named '{name}'.",
                status=422,
                details={"known": sorted(by_name)},
            )
        dtype = np.dtype(by_name[name].dtype)
        if not low < high:
            raise EdgeGaugeError(
                "invalid_range", f"The range for '{name}' must have low < high.", status=422
            )
        if dtype.kind in "iu":
            info = np.iinfo(dtype)
            if low != int(low) or high != int(high) or low < info.min or high > int(info.max) + 1:
                raise EdgeGaugeError(
                    "invalid_range",
                    f"The range for '{name}' must be whole numbers that fit {dtype.name}.",
                    status=422,
                )
        elif dtype.kind == "f" and max(abs(low), abs(high)) > float(np.finfo(dtype).max):
            raise EdgeGaugeError(
                "invalid_range", f"The range for '{name}' does not fit {dtype.name}.", status=422
            )


def make_batch(
    inputs: list[TensorSpec],
    shapes: list[tuple[int, ...]],
    *,
    seed: int,
    index: int,
    ranges: Ranges | None = None,
) -> Feeds:
    """Build batch number `index`. The same arguments always give the same bytes."""
    rng = np.random.default_rng([seed, index])
    return {
        spec.name: _random_tensor(rng, np.dtype(spec.dtype), shape, (ranges or {}).get(spec.name))
        for spec, shape in zip(inputs, shapes, strict=True)
    }


def _random_tensor(
    rng: np.random.Generator,
    dtype: np.dtype[Any],
    shape: tuple[int, ...],
    limits: tuple[float, float] | None,
) -> np.ndarray[Any, Any]:
    if dtype.kind == "b":
        return np.asarray(rng.integers(0, 2, size=shape)).astype(bool)
    if dtype.kind in "iu":
        if limits:
            low, high = int(limits[0]), int(limits[1])
        elif dtype.itemsize == 1:
            info = np.iinfo(dtype)
            low, high = int(info.min), int(info.max) + 1
        else:
            # Wider integers are usually token ids or masks. 0 and 1 are valid for both.
            low, high = 0, 2
        return np.asarray(rng.integers(low, high, size=shape, dtype=dtype))
    low_f, high_f = limits or (0.0, 1.0)
    return np.asarray(rng.random(size=shape, dtype=np.float64) * (high_f - low_f) + low_f).astype(
        dtype
    )


def digest(batches: list[Feeds]) -> str:
    """Identify the exact input data. Input names are left out so renamed inputs still match."""
    sha = hashlib.sha256()
    for feeds in batches:
        for array in feeds.values():
            sha.update(f"{array.dtype.str}{array.shape}".encode())
            sha.update(np.ascontiguousarray(array).tobytes())
    return sha.hexdigest()
