"""Static checks for an uploaded ONNX file. Runs inside a worker process.

The file is untrusted. It is parsed and checked before ONNX Runtime sees it, and anything
that could make the runtime open other files or load code is refused.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import onnx
from google.protobuf.message import DecodeError, Message
from onnx import ModelProto, NodeProto, TensorProto

from edgegauge.errors import EdgeGaugeError, is_control, readable
from edgegauge.inputs import SUPPORTED_DTYPES

# Operators that are part of ONNX itself or built into ONNX Runtime. Anything else would
# need a custom operator library, which is native code and is never loaded.
ALLOWED_DOMAINS = frozenset({"", "ai.onnx", "ai.onnx.ml", "com.microsoft"})
# EPContext points at a compiled binary for a vendor runtime, possibly by file path.
FORBIDDEN_OPERATORS = frozenset({("com.microsoft", "EPContext")})
# NumPy cannot go higher.
MAX_RANK = 64
# The description leaves the worker, is stored, and is part of every list of models.
MAX_DESCRIPTION = 1_000_000


def inspect_model(path: Path) -> dict[str, Any]:
    model = _parse(path)
    _refuse_unsafe_parts(model)
    initializers = {t.name for t in model.graph.initializer}
    inputs = [_tensor_spec(v) for v in model.graph.input if v.name not in initializers]
    outputs = [_tensor_spec(v, is_input=False) for v in model.graph.output]
    if not inputs:
        raise EdgeGaugeError(
            "no_inputs", "The model has no inputs, so there is nothing to feed.", status=422
        )
    try:
        onnx.checker.check_model(model)
    except Exception as error:
        raise EdgeGaugeError(
            "invalid_model",
            f"The ONNX checker rejected this file: {_first_line(error)}",
            status=422,
        ) from error

    operators = Counter(n.op_type for n in model.graph.node)
    described = {
        "ir_version": model.ir_version,
        "opsets": {o.domain or "ai.onnx": o.version for o in model.opset_import},
        "producer": readable(f"{model.producer_name} {model.producer_version}", 120),
        "node_count": len(model.graph.node),
        "operators": dict(operators.most_common()),
        "inputs": inputs,
        "outputs": outputs,
    }
    if len(json.dumps(described)) > MAX_DESCRIPTION:
        raise EdgeGaugeError(
            "too_many_names",
            "The names of inputs, outputs, dimensions and operators in this file are too long.",
            status=422,
        )
    # The runtime needs names exactly as they are, so they cannot be cleaned up like a message.
    if any(is_control(c) for text in _strings(described) for c in text):
        raise EdgeGaugeError(
            "unprintable_name", "A name in this file has control characters.", status=422
        )
    return described


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        yield from value
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _parse(path: Path) -> ModelProto:
    try:
        model = onnx.load(str(path), load_external_data=False)
    except DecodeError as error:
        raise EdgeGaugeError(
            "not_onnx",
            "This file is not a readable ONNX model. It may be damaged or cut off.",
            status=422,
        ) from error
    # Protobuf accepts many byte strings, including an empty one, as a message without fields.
    if not model.ir_version or not model.graph.node or not model.opset_import:
        raise EdgeGaugeError(
            "not_onnx",
            "This file is not an ONNX model: it has no version or no operators.",
            status=422,
        )
    return model


def _tensor_spec(value: Any, *, is_input: bool = True) -> dict[str, Any]:
    kind = value.type.WhichOneof("value")
    role = "Input" if is_input else "Output"
    if kind != "tensor_type":
        raise EdgeGaugeError(
            "unsupported_type",
            f"{role} '{value.name}' is a {kind or 'value without a type'}. "
            "Only plain tensors are supported.",
            status=422,
        )
    tensor = value.type.tensor_type
    try:
        dtype = onnx.helper.tensor_dtype_to_np_dtype(tensor.elem_type).name
    except (KeyError, TypeError, ValueError):
        dtype = "undefined"
    if is_input and dtype not in SUPPORTED_DTYPES:
        name = TensorProto.DataType.Name(tensor.elem_type)
        raise EdgeGaugeError(
            "unsupported_type",
            f"Input '{value.name}' has type {name}, which EdgeGauge cannot generate data for.",
            status=422,
        )
    if len(tensor.shape.dim) > MAX_RANK:
        raise EdgeGaugeError(
            "unsupported_type",
            f"{role} '{value.name}' has more than {MAX_RANK} dimensions.",
            status=422,
        )
    if not tensor.HasField("shape"):
        if is_input:
            raise EdgeGaugeError(
                "unknown_shape", f"Input '{value.name}' does not declare a shape.", status=422
            )
        return {"name": value.name, "dtype": dtype, "shape": None}
    shape: list[int | str] = []
    for axis, dim in enumerate(tensor.shape.dim):
        if dim.WhichOneof("value") == "dim_value" and dim.dim_value > 0:
            shape.append(dim.dim_value)
        else:
            shape.append(dim.dim_param or f"{value.name}:{axis}")
    return {"name": value.name, "dtype": dtype, "shape": shape}


def _refuse_unsafe_parts(model: ModelProto) -> None:
    local = {(f.domain, f.name) for f in model.functions}
    for part in _walk(model):
        if isinstance(part, TensorProto):
            if part.data_location == TensorProto.EXTERNAL or part.external_data:
                raise EdgeGaugeError(
                    "external_data",
                    f"Tensor '{part.name}' is stored in a separate file. "
                    "Save the model as one file and try again.",
                    status=422,
                )
        elif isinstance(part, NodeProto):
            key = (part.domain, part.op_type)
            built_in = part.domain in ALLOWED_DOMAINS or key in local
            if key in FORBIDDEN_OPERATORS or not built_in:
                raise EdgeGaugeError(
                    "custom_operator",
                    f"Operator '{part.domain or 'ai.onnx'}::{part.op_type}' is not built into "
                    "ONNX Runtime. EdgeGauge does not load custom operator libraries.",
                    status=422,
                )


def _walk(root: Message) -> Iterator[Message]:
    """Every message in the file, wherever it is nested.

    Tensors and nodes can sit in subgraphs, attributes, function bodies, attribute defaults of
    functions and more. Following every field means no such place can be forgotten.
    """
    pending = [root]
    while pending:
        message = pending.pop()
        yield message
        for field, value in message.ListFields():
            if field.message_type is not None:
                pending.extend([value] if isinstance(value, Message) else value)


def _first_line(error: Exception) -> str:
    lines = str(error).strip().splitlines()
    return lines[0][:300] if lines else type(error).__name__
