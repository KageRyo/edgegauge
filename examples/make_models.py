"""Create two versions of a small convolutional network with random weights. Works offline.

Version 2 has twice as many layers, so it is a slowdown that a gate has to catch. The networks
are untrained: they are only useful for measuring speed.

    uv run python examples/make_models.py [folder]
"""

import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def tiny_cnn(layers: int, channels: int = 24, size: int = 64) -> onnx.ModelProto:
    rng = np.random.default_rng(7)

    def weights(name: str, *shape: int) -> onnx.TensorProto:
        values = rng.normal(0, 0.05, size=shape).astype(np.float32)
        return numpy_helper.from_array(values, name)

    nodes, constants, last, depth = [], [], "image", 3
    for i in range(layers):
        constants.append(weights(f"w{i}", channels, depth, 3, 3))
        nodes.append(helper.make_node("Conv", [last, f"w{i}"], [f"c{i}"], pads=[1, 1, 1, 1]))
        nodes.append(helper.make_node("Relu", [f"c{i}"], [f"r{i}"]))
        last, depth = f"r{i}", channels
    constants.append(weights("dense", channels, 10))
    nodes += [
        helper.make_node("GlobalAveragePool", [last], ["pooled"]),
        helper.make_node("Flatten", ["pooled"], ["flat"]),
        helper.make_node("MatMul", ["flat", "dense"], ["scores"]),
    ]
    graph = helper.make_graph(
        nodes,
        "tiny-cnn",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, ["batch", 3, size, size])],
        [helper.make_tensor_value_info("scores", TensorProto.FLOAT, ["batch", 10])],
        constants,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)


def main() -> None:
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "data/models")
    folder.mkdir(parents=True, exist_ok=True)
    for version, layers in (("v1", 6), ("v2", 12)):
        path = folder / f"tiny-cnn-{version}.onnx"
        onnx.save(tiny_cnn(layers), path)
        print(f"{path} saved")


if __name__ == "__main__":
    main()
