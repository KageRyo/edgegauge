"""Small ONNX models, each made to trigger one behaviour."""

from __future__ import annotations

import numpy as np
from onnx import ModelProto, TensorProto, helper, numpy_helper

FLOAT, INT64 = TensorProto.FLOAT, TensorProto.INT64


def value(name, kind, shape):
    return helper.make_tensor_value_info(name, kind, shape)


def model(nodes, inputs, outputs, constants=(), *, domains=(), functions=()) -> ModelProto:
    graph = helper.make_graph(nodes, "test", inputs, outputs, list(constants))
    opsets = [helper.make_opsetid("", 17), *(helper.make_opsetid(d, 1) for d in domains)]
    return helper.make_model(graph, opset_imports=opsets, ir_version=8, functions=functions)


def linear(shape=("batch", 4), *, scale=2.0) -> ModelProto:
    """output = input * scale"""
    factor = numpy_helper.from_array(np.array(scale, dtype=np.float32), "factor")
    node = helper.make_node("Mul", ["x", "factor"], ["y"])
    return model([node], [value("x", FLOAT, shape)], [value("y", FLOAT, shape)], [factor])


def tokens() -> ModelProto:
    """Looks up token ids in a table of 100 rows. Ids from 100 upwards make inference fail."""
    table = numpy_helper.from_array(np.zeros((100, 4), dtype=np.float32), "table")
    node = helper.make_node("Gather", ["table", "ids"], ["y"])
    ids = value("ids", INT64, ["batch", "sequence"])
    return model([node], [ids], [value("y", FLOAT, ["batch", "sequence", 4])], [table])


def slow(repeats=400, size=1000) -> ModelProto:
    """Many large matrix products, so that one inference takes a noticeable time."""
    weight = np.random.default_rng(0).normal(size=(size, size)).astype(np.float32) / size
    nodes, last = [], "x"
    for i in range(repeats):
        nodes.append(helper.make_node("MatMul", [last, "w"], [f"h{i}"]))
        last = f"h{i}"
    nodes.append(helper.make_node("Identity", [last], ["y"]))
    shape = ["batch", size]
    constant = numpy_helper.from_array(weight, "w")
    return model(nodes, [value("x", FLOAT, shape)], [value("y", FLOAT, shape)], [constant])


def hungry(gigabytes=64) -> ModelProto:
    """Asks for far more memory than any limit allows."""
    count = numpy_helper.from_array(np.array([gigabytes * 2**28], dtype=np.int64), "count")
    nodes = [
        helper.make_node("ConstantOfShape", ["count"], ["big"]),
        helper.make_node("ReduceSum", ["big"], ["sum"], keepdims=0),
        helper.make_node("Add", ["x", "sum"], ["y"]),
    ]
    return model(nodes, [value("x", FLOAT, [1])], [value("y", FLOAT, [1])], [count])


def external_tensor(name="weights") -> TensorProto:
    tensor = TensorProto(name=name, data_type=FLOAT, dims=[4])
    tensor.data_location = TensorProto.EXTERNAL
    tensor.external_data.add(key="location", value="../../etc/passwd")
    return tensor
