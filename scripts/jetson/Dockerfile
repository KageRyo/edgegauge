# Builds the Python bindings of TensorRT 8.2 (JetPack 4.6) for Python 3.11.
#
# JetPack has them only for its own Python 3.6, and EdgeGauge needs 3.11. The official sources
# are cross-compiled here on a PC, because one file needs 1 GB of memory to compile. The wheel
# holds only the bindings. TensorRT itself stays the copy that JetPack installed.
#
#   docker build --output dist scripts/jetson

FROM ubuntu:18.04 AS build
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
        ca-certificates g++-7-aarch64-linux-gnu git >/dev/null
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv

# TensorRT 8.2.1 and the ONNX parser that belongs to it, by commit
WORKDIR /src
RUN git init -q trt && git -C trt fetch -q --depth 1 https://github.com/NVIDIA/TensorRT.git \
        6f38570b74066ef464744bc789f8512191f1cbc0 && git -C trt checkout -q FETCH_HEAD
RUN git init -q onnx && git -C onnx fetch -q --depth 1 https://github.com/onnx/onnx-tensorrt.git \
        e9456d57605c883cdf985e634ab483e2c1500bb1 && git -C onnx checkout -q FETCH_HEAD

# Headers of Python for ARM64 and of pybind11. From CUDA the sources need only two type names.
RUN uv python install -q --install-dir /python cpython-3.11-linux-aarch64-gnu \
    && uv venv -q --python 3.11 tools \
    && uv pip install -q --python tools pybind11==2.13.6 setuptools==75.8.0 \
        wheel==0.45.1 \
    && printf '%s\n' 'typedef struct CUstream_st* cudaStream_t;' \
        'typedef struct CUevent_st* cudaEvent_t;' > cuda_runtime_api.h

RUN find trt/python/src -name '*.cpp' | xargs -P 4 -I{} sh -ec '\
        aarch64-linux-gnu-g++-7 -c -O2 -std=c++11 -fPIC -fvisibility=hidden -w \
            -I trt/include -I trt/python/include -I trt/python/docstrings -I . -I onnx \
            -I /python/cpython-3.11-linux-aarch64-gnu/include/python3.11 \
            -I tools/lib/python3.11/site-packages/pybind11/include \
            {} -o "$(basename {} .cpp).o"'

# The device has the real libraries. Empty ones with the same names satisfy the linker.
RUN for name in nvinfer nvonnxparser nvparsers nvinfer_plugin; do \
        echo | aarch64-linux-gnu-gcc-7 -shared -x c - -Wl,-soname,lib$name.so.8 -o lib$name.so; \
    done \
    && cp -r trt/python/packaging wheel \
    && sed -i 's/##TENSORRT_VERSION##/8.2.1/' wheel/setup.py wheel/tensorrt/__init__.py \
    && aarch64-linux-gnu-g++-7 -shared -s *.o -L . \
        -Wl,--no-as-needed -lnvinfer -lnvonnxparser -lnvparsers -lnvinfer_plugin \
        -o wheel/tensorrt/tensorrt.so \
    && cd wheel && ../tools/bin/python setup.py -q bdist_wheel \
        --python-tag cp311 --plat-name linux_aarch64

FROM scratch
COPY --from=build /src/wheel/dist/ /
