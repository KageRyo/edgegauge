"""Static checks for an uploaded ONNX file. Runs inside a worker process.

The file is untrusted. It is parsed and checked before ONNX Runtime sees it, and anything
that could make the runtime open other files or load code is refused.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import onnx
from google.protobuf.message import DecodeError
from onnx import GraphProto, ModelProto, NodeProto, TensorProto

from edgegauge.errors import EdgeGaugeError
from edgegauge.inputs import SUPPORTED_DTYPES

# Operators that are part of ONNX itself or built into ONNX Runtime. Anything else would
# need a custom operator library, which is native code and is never loaded.
ALLOWED_DOMAINS = frozenset({"", "ai.onnx", "ai.onnx.ml", "com.microsoft"})
# EPContext points at a compiled binary for a vendor runtime, possibly by file path.
FORBIDDEN_OPERATORS = frozenset({("com.microsoft", "EPContext")})


def inspect_model(path: Path) -> dict[str, Any]:
    model = _parse(path)
    _refuse_external_data(model)
    _refuse_unknown_operators(model)
    try:
        onnx.checker.check_model(model)
    except Exception as error:
        raise EdgeGaugeError(
            "invalid_model",
            f"The ONNX checker rejected this file: {_first_line(error)}",
            status=422,
        ) from error

    initializers = {t.name for t in model.graph.initializer}
    inputs = [_tensor_spec(v) for v in model.graph.input if v.name not in initializers]
    outputs = [_tensor_spec(v, is_input=False) for v in model.graph.output]
    if not inputs:
        raise EdgeGaugeError(
            "no_inputs", "The model has no inputs, so there is nothing to feed.", status=422
        )
    operators = Counter(n.op_type for n in model.graph.node)
    return {
        "ir_version": model.ir_version,
        "opsets": {o.domain or "ai.onnx": o.version for o in model.opset_import},
        "producer": f"{model.producer_name} {model.producer_version}".strip()[:120],
        "node_count": len(model.graph.node),
        "operators": dict(operators.most_common()),
        "inputs": inputs,
        "outputs": outputs,
    }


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


def _refuse_external_data(model: ModelProto) -> None:
    for tensor in _all_tensors(model):
        if tensor.data_location == TensorProto.EXTERNAL or tensor.external_data:
            raise EdgeGaugeError(
                "external_data",
                f"Tensor '{tensor.name}' is stored in a separate file. "
                "Save the model as one file and try again.",
                status=422,
            )


def _refuse_unknown_operators(model: ModelProto) -> None:
    local = {(f.domain, f.name) for f in model.functions}
    for node in _all_nodes(model):
        key = (node.domain, node.op_type)
        if key in FORBIDDEN_OPERATORS or (node.domain not in ALLOWED_DOMAINS and key not in local):
            raise EdgeGaugeError(
                "custom_operator",
                f"Operator '{node.domain or 'ai.onnx'}::{node.op_type}' is not built into "
                "ONNX Runtime. EdgeGauge does not load custom operator libraries.",
                status=422,
            )


def _all_nodes(model: ModelProto) -> Iterator[NodeProto]:
    pending = [*model.graph.node, *(n for f in model.functions for n in f.node)]
    while pending:
        node = pending.pop()
        yield node
        for graph in _subgraphs(node):
            pending.extend(graph.node)


def _all_tensors(model: ModelProto) -> Iterator[TensorProto]:
    yield from _graph_tensors(model.graph)
    for node in _all_nodes(model):
        for attribute in node.attribute:
            # Look at the fields themselves. The declared attribute type can be wrong.
            if attribute.HasField("t"):
                yield attribute.t
            if attribute.HasField("sparse_tensor"):
                yield from (attribute.sparse_tensor.values, attribute.sparse_tensor.indices)
            yield from attribute.tensors
        for graph in _subgraphs(node):
            yield from _graph_tensors(graph)


def _graph_tensors(graph: GraphProto) -> Iterator[TensorProto]:
    yield from graph.initializer
    for sparse in graph.sparse_initializer:
        yield from (sparse.values, sparse.indices)


def _subgraphs(node: NodeProto) -> Iterator[GraphProto]:
    for attribute in node.attribute:
        if attribute.HasField("g"):
            yield attribute.g
        yield from attribute.graphs


def _first_line(error: Exception) -> str:
    lines = str(error).strip().splitlines()
    return lines[0][:300] if lines else type(error).__name__
