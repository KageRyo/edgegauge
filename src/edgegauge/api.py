"""HTTP API and web interface."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, TypeVar

from fastapi import APIRouter, FastAPI, File, Form, Query, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError
from starlette.exceptions import HTTPException

from edgegauge import __version__, export, stats
from edgegauge.errors import EdgeGaugeError
from edgegauge.schemas import (
    Dims,
    ModelRecord,
    Ranges,
    RunConfig,
    RunRecord,
    RunStatus,
    Thresholds,
)
from edgegauge.security import LocalGuard
from edgegauge.service import Executor, Service
from edgegauge.settings import MIB, Settings

T = TypeVar("T")

WEB_DIR = Path(__file__).parent / "web"
MAX_CHART_SAMPLES = 2000


class RunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str
    """Model id, "name:version", or a name for its newest version."""
    config: RunConfig = RunConfig()


class RunPage(BaseModel):
    items: list[RunRecord]
    total: int


class ErrorBody(BaseModel):
    code: str
    message: str
    details: dict[str, Any] = {}


class ErrorResponse(BaseModel):
    error: ErrorBody


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    service = Service(settings)
    executor = Executor(service)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        executor.start()
        yield
        executor.close()

    app = FastAPI(
        title="EdgeGauge",
        version=__version__,
        summary="Register ONNX models, benchmark them, and compare the results.",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )
    app.state.service = service
    app.add_middleware(
        LocalGuard,
        allowed_hosts=settings.allowed_host_set,
        max_body=MIB,
        upload_path="/api/v1/models",
        # Room for the other form fields next to the model file.
        max_upload=(settings.max_model_mb + 1) * MIB,
    )
    app.include_router(_routes(service, executor), prefix="/api/v1")

    @app.exception_handler(EdgeGaugeError)
    def known_error(_: Request, error: EdgeGaugeError) -> JSONResponse:
        return JSONResponse({"error": error.to_dict()}, status_code=error.status)

    @app.exception_handler(RequestValidationError)
    def invalid_request(_: Request, error: RequestValidationError) -> JSONResponse:
        return JSONResponse({"error": _validation_error(error.errors()).to_dict()}, status_code=422)

    @app.exception_handler(UnicodeEncodeError)
    def broken_text(_: Request, error: UnicodeEncodeError) -> JSONResponse:
        problem = EdgeGaugeError("invalid_request", "The request has text that is not Unicode.")
        return JSONResponse({"error": problem.to_dict()}, status_code=422)

    @app.exception_handler(HTTPException)
    def http_error(_: Request, error: HTTPException) -> JSONResponse:
        problem = EdgeGaugeError("http_error", str(error.detail))
        return JSONResponse({"error": problem.to_dict()}, status_code=error.status_code)

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html", headers={"cache-control": "no-cache"})

    app.mount("/static", _Static(directory=WEB_DIR), name="static")
    return app


class _Static(StaticFiles):
    def file_response(self, *args: Any, **kwargs: Any) -> Response:
        response = super().file_response(*args, **kwargs)
        # Files keep their names between releases, so the browser has to ask each time.
        response.headers["cache-control"] = "no-cache"
        return response


def _routes(service: Service, executor: Executor) -> APIRouter:
    router = APIRouter(responses={"4XX": {"model": ErrorResponse}})
    store = service.store

    # Not in the thread pool, which uploads that wait for the machine can fill.
    @router.get("/health", tags=["system"])
    async def health() -> dict[str, str]:
        if not executor.alive:
            raise EdgeGaugeError("queue_stopped", "Benchmarks are not processed.", status=503)
        return {"status": "ok", "version": __version__}

    @router.get("/environment", tags=["system"])
    def environment() -> dict[str, Any]:
        """Hardware, runtime versions, usable backends, and limits. Detected once at startup."""
        settings = service.settings
        return {
            **service.environment(),
            "limits": {
                "max_model_mb": settings.max_model_mb,
                "max_input_mb": settings.max_input_mb,
                "max_memory_mb": settings.max_memory_mb,
                "max_run_seconds": settings.max_run_seconds,
                "max_queued_runs": settings.max_queued_runs,
            },
        }

    @router.post("/environment/refresh", tags=["system"], status_code=204)
    def refresh_environment() -> None:
        """Look for backends again, for example after a driver was installed."""
        service.refresh_environment()

    @router.get("/models", tags=["models"])
    def list_models() -> list[ModelRecord]:
        return store.list_models()

    @router.post("/models", tags=["models"], status_code=201)
    def add_model(
        response: Response,
        file: Annotated[UploadFile, File(description="A single-file ONNX model")],
        name: Annotated[str, Form()],
        version: Annotated[str, Form()],
        dims: Annotated[str, Form(description='JSON, for example {"sequence": 128}')] = "{}",
        input_ranges: Annotated[
            str, Form(description='JSON, for example {"input_ids": [0, 30522]}')
        ] = "{}",
    ) -> ModelRecord:
        """Upload, check and register a model. Sending the same file again returns 200."""
        model, created = service.register_model(
            file.file,
            name=name,
            version=version,
            dims=_json_field("dims", dims, TypeAdapter(Dims)),
            input_ranges=_json_field("input_ranges", input_ranges, TypeAdapter(Ranges)),
        )
        if not created:
            response.status_code = 200
        return model

    @router.get("/models/{model}", tags=["models"])
    def get_model(model: str) -> ModelRecord:
        return store.get_model(model)

    @router.delete("/models/{model}", tags=["models"], status_code=204)
    def delete_model(model: str) -> None:
        """Delete a model together with all of its runs."""
        service.delete_model(model)

    @router.get("/runs", tags=["runs"])
    def list_runs(
        model_id: str | None = None,
        status: RunStatus | None = None,
        limit: Annotated[int, Query(ge=1, le=500)] = 100,
        offset: Annotated[int, Query(ge=0, le=2**31)] = 0,
    ) -> RunPage:
        items, total = store.list_runs(model_id=model_id, status=status, limit=limit, offset=offset)
        return RunPage(items=items, total=total)

    @router.post("/runs", tags=["runs"], status_code=202)
    def add_run(request: RunRequest) -> RunRecord:
        """Queue a benchmark. Runs are executed one at a time, in order."""
        run = service.submit(request.model, request.config)
        executor.wake()
        return run

    @router.get("/runs/export.csv", tags=["export"])
    def export_runs(model_id: str | None = None) -> StreamingResponse:
        """One line per run, with settings, results and environment."""
        runs, _ = store.list_runs(model_id=model_id, limit=10_000)
        return _download(export.runs_to_csv(runs), "edgegauge-runs.csv")

    @router.get("/runs/{run_id}", tags=["runs"])
    def get_run(run_id: str) -> RunRecord:
        return store.get_run(run_id)

    @router.delete("/runs/{run_id}", tags=["runs"], status_code=204)
    def delete_run(run_id: str) -> None:
        store.delete_run(run_id)

    @router.post("/runs/{run_id}/cancel", tags=["runs"])
    def cancel_run(run_id: str) -> RunRecord:
        return store.request_cancel(run_id)

    @router.post("/runs/{run_id}/rerun", tags=["runs"], status_code=202)
    def rerun(run_id: str) -> RunRecord:
        """Queue the same model with exactly the same settings again."""
        run = service.rerun(run_id)
        executor.wake()
        return run

    @router.get("/runs/{run_id}/chart", tags=["runs"])
    def chart(run_id: str) -> dict[str, Any]:
        """Inference samples and resource readings for drawing.

        The histogram covers all samples. The list of single samples is thinned out.
        """
        rows = [s for s in store.samples(store.get_run(run_id).id) if s[0] == "inference"]
        step = max(1, -(-len(rows) // MAX_CHART_SAMPLES))
        return {
            "samples": [
                {"round": s[1], "seq": s[2], "inference_ms": s[5] / 1e6, "ok": bool(s[6])}
                for s in rows[::step]
            ],
            "every": step,
            "histogram": stats.histogram([s[5] / 1e6 for s in rows if s[6]]),
            "timeline": store.timeline(run_id),
        }

    @router.get("/runs/{run_id}/samples.csv", tags=["export"])
    def export_samples(run_id: str) -> StreamingResponse:
        """Every measured inference and every end-to-end request, unmodified."""
        run = store.get_run(run_id)
        return _download(
            export.samples_to_csv(store.samples(run.id)), f"edgegauge-{run.id}-samples.csv"
        )

    @router.get("/runs/{run_id}/export.json", tags=["export"])
    def export_run(run_id: str) -> Response:
        """Settings, environment, summary and every sample in one file."""
        run = store.get_run(run_id)
        body = export.run_to_json(run, store.samples(run.id), store.timeline(run.id))
        return Response(
            json.dumps(body),
            media_type="application/json",
            headers=_attachment(f"edgegauge-{run.id}.json"),
        )

    @router.get("/compare", tags=["compare"])
    def compare(
        baseline: str,
        candidate: Annotated[list[str], Query(min_length=1, max_length=10)],
        p50_pct: Annotated[float, Query(ge=0, le=1000)] = Thresholds().p50_pct,
        p95_pct: Annotated[float, Query(ge=0, le=1000)] = Thresholds().p95_pct,
        throughput_pct: Annotated[float, Query(ge=0, le=100)] = Thresholds().throughput_pct,
        memory_pct: Annotated[float | None, Query(ge=0, le=1000)] = None,
    ) -> dict[str, Any]:
        """Compare completed runs with a baseline, and flag slowdowns beyond the thresholds."""
        thresholds = Thresholds(
            p50_pct=p50_pct, p95_pct=p95_pct, throughput_pct=throughput_pct, memory_pct=memory_pct
        )
        return service.compare(baseline, candidate, thresholds)

    return router


def _json_field(name: str, text: str, adapter: TypeAdapter[T]) -> T:
    try:
        return adapter.validate_json(text or "{}")
    except ValidationError as error:
        problem = _validation_error(error.errors(include_url=False))
        raise EdgeGaugeError(
            problem.code, f"{name}: {problem.message}", status=422, details=problem.details
        ) from error


def _validation_error(errors: Any) -> EdgeGaugeError:
    fields = [
        {
            "field": ".".join(str(p) for p in e["loc"] if p not in ("body", "query", "config")),
            "message": e["msg"].removeprefix("Value error, "),
        }
        for e in errors
    ]
    first = fields[0]
    message = f"{first['field']}: {first['message']}" if first["field"] else first["message"]
    return EdgeGaugeError("invalid_request", message, status=422, details={"fields": fields})


def _download(chunks: Any, filename: str) -> StreamingResponse:
    return StreamingResponse(
        chunks, media_type="text/csv; charset=utf-8", headers=_attachment(filename)
    )


def _attachment(filename: str) -> dict[str, str]:
    return {"content-disposition": f'attachment; filename="{filename}"'}
