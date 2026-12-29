"""Download small public ONNX models (Apache-2.0) from the ONNX Model Zoo on Hugging Face.

Every file is pinned to a revision and checked against its SHA-256. Needs only the standard library.

    python examples/fetch_models.py [folder]
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

URL = "https://huggingface.co/onnxmodelzoo/{name}/resolve/{revision}/{name}.onnx"
MODELS = {
    # Digit classifier, 26 KB
    "mnist-12": (
        "1cd752f4a3d818fa215aa621c78b8a10a4a1a3a5",
        "5c688690f8bacf667d4c2074af5ad0646ca328d7ab03eccf944a65b320171bdd",
    ),
    # Image classifier with 32-bit weights, 13 MB
    "mobilenetv2-12": (
        "23a2a25eaaa6fcd61865414c8a1acf13dda66b7a",
        "c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5",
    ),
    # The same classifier quantized to 8 bits, 3.5 MB
    "mobilenetv2-12-int8": (
        "b5c248f66acc836ca8893c58229b00d2520c388b",
        "cc028fe6cae7bc11a4ff53cfc9b79c920e8be65ce33a904ec3e2a8f66d77f95f",
    ),
}


def main() -> None:
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "data/models")
    folder.mkdir(parents=True, exist_ok=True)
    for name, (revision, expected) in MODELS.items():
        path = folder / f"{name}.onnx"
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
            print(f"{path} is already there")
            continue
        with urllib.request.urlopen(URL.format(name=name, revision=revision), timeout=60) as reply:
            content = reply.read()
        found = hashlib.sha256(content).hexdigest()
        if found != expected:
            sys.exit(f"{name}: SHA-256 is {found}, expected {expected}. Nothing was saved.")
        path.write_bytes(content)
        print(f"{path} saved")


if __name__ == "__main__":
    main()
