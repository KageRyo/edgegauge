FROM ghcr.io/astral-sh/uv:0.13-python3.13-trixie-slim AS build
# cpu or gpu
ARG EXTRA=cpu
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project --extra "$EXTRA"
COPY README.md LICENSE ./
COPY src ./src
RUN uv build --wheel --out-dir /dist

FROM python:3.13-slim-trixie
RUN useradd --uid 10001 --create-home app && install -d -o app -g app /data
# The dependencies are a layer of their own: 4 GB for the GPU that a code change must not rewrite.
COPY --from=build /app/.venv /app/.venv
RUN --mount=type=bind,from=build,source=/dist,target=/dist \
    pip --python /app/.venv/bin/python install --no-cache-dir --no-deps /dist/*.whl
# A container has to listen on all interfaces. EdgeGauge refuses that until EDGEGAUGE_ALLOW_REMOTE
# is set, which compose.yaml does next to the setting that publishes the port on 127.0.0.1 only.
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    EDGEGAUGE_HOST=0.0.0.0 \
    EDGEGAUGE_DATA_DIR=/data \
    EDGEGAUGE_LOCK_FILE=/data/execution.lock
USER app
WORKDIR /data
VOLUME /data
EXPOSE 8765
HEALTHCHECK --interval=10s --timeout=3s --start-period=20s CMD \
    ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8765/api/v1/health')"]
CMD ["edgegauge", "serve"]
