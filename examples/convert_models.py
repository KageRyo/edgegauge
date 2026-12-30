"""Make a 16-bit and an 8-bit version of MobileNetV2 that can run on a GPU.

    python examples/fetch_models.py
    python examples/convert_models.py [folder]

The 8-bit model of the ONNX Model Zoo uses the QOperator format. ONNX Runtime runs that format on
the CPU only, and TensorRT refuses it. The one made here uses the QDQ format with symmetric
values, which both can run on a GPU.

It is calibrated on random data. That gives the right speed, but not a usable classifier.
"""

import hashlib
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.transformers.float16 import convert_float_to_float16
from onnxruntime.transformers.onnx_model import OnnxModel


class RandomImages(CalibrationDataReader):
    def __init__(self, count: int = 8) -> None:
        rng = np.random.default_rng(0)
        self.batches = iter([{"input": rng.random((1, 3, 224, 224), "f4")} for _ in range(count)])

    def get_next(self) -> dict[str, np.ndarray] | None:
        return next(self.batches, None)


def main() -> None:
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "data/models")
    source = onnx.load(folder / "mobilenetv2-12.onnx")

    fp16 = folder / "mobilenetv2-12-fp16.onnx"
    # Inputs and outputs stay 32-bit, so that every version is measured with the same data.
    converted = OnnxModel(convert_float_to_float16(source, keep_io_types=True))
    converted.topological_sort()  # The converter appends nodes that belong at the start.
    onnx.save(converted.model, fp16)

    int8 = folder / "mobilenetv2-12-int8-qdq.onnx"
    with tempfile.TemporaryDirectory() as temporary:
        # One scale per channel needs opset 13.
        newer = Path(temporary) / "opset13.onnx"
        onnx.save(onnx.version_converter.convert_version(source, 13), newer)
        quantize_static(
            newer,
            int8,
            RandomImages(),
            quant_format=QuantFormat.QDQ,
            per_channel=True,
            activation_type=QuantType.QInt8,
            weight_type=QuantType.QInt8,
            # What TensorRT expects: signed values around 0, biases left alone, and weights that
            # are stored in 32 bits in front of a pair of nodes.
            extra_options={
                "ActivationSymmetric": True,
                "WeightSymmetric": True,
                "QuantizeBias": False,
                "AddQDQPairToWeight": True,
            },
        )
    for path in (fp16, int8):
        print(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path}")


if __name__ == "__main__":
    main()
