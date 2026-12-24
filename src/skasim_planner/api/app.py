"""FastAPI application factory for skasim-planner."""

from __future__ import annotations

import math
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .. import __version__
from .routes import build_router
from .session import SessionGoneError, SessionStore

_DEFAULT_STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

_UPLOAD_PATHS = frozenset({"/api/models", "/api/models/upload-dir"})
_MULTIPART_SLACK_BYTES = 1024 * 1024  # framing and form fields around the file bytes


class _EarlyUploadLimit:
    """Refuse oversized uploads from their Content-Length.

    Multipart bodies are spooled before route code runs; the route's streaming check still
    applies. This is a plain ASGI middleware because with FastAPI's ``@app.middleware("http")``
    the routes never learn that the browser dropped a request (``request.is_disconnected()``).
    """

    def __init__(self, app: Any, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] == "http" and scope["method"] == "POST" and scope["path"] in _UPLOAD_PATHS:
            try:
                declared = int(Request(scope).headers.get("content-length", ""))
            except ValueError:
                declared = 0
            if declared > self.max_bytes:
                refusal = JSONResponse(
                    status_code=413, content={"detail": "Upload exceeds the file size limit."}
                )
                await refusal(scope, receive, send)
                return
        await self.app(scope, receive, send)


def create_app(
    *,
    allow_local_paths: bool = False,
    max_upload_bytes: int = 256 * 1024 * 1024,
    max_session_bytes: int | None = None,
    max_sessions: int = 64,
    session_ttl_seconds: float | None = 3600.0,
    static_dir: Path | None = None,
) -> FastAPI:
    """Create a configured FastAPI application instance."""
    store = SessionStore(
        max_upload_bytes=max_upload_bytes,
        max_session_bytes=max_session_bytes,
        max_sessions=max_sessions,
        ttl_seconds=session_ttl_seconds,
        allow_local_paths=allow_local_paths,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            store.close()

    app = FastAPI(
        title="SKASim Planner API",
        version=__version__,
        lifespan=lifespan,
    )

    def _sanitize_json_numbers(obj: Any) -> Any:
        if isinstance(obj, float):
            return obj if math.isfinite(obj) else str(obj)
        if isinstance(obj, dict):
            return {k: _sanitize_json_numbers(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_sanitize_json_numbers(v) for v in obj]
        return obj

    @app.exception_handler(RequestValidationError)
    async def _validation_error_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        safe_errors = _sanitize_json_numbers(jsonable_encoder(exc.errors()))
        return JSONResponse(status_code=422, content={"detail": safe_errors})

    @app.exception_handler(SessionGoneError)
    async def _session_gone_handler(_request: Request, exc: SessionGoneError) -> JSONResponse:
        content = {"detail": str(exc), "code": "session_gone", "missing_models": exc.missing}
        return JSONResponse(status_code=410, content=content)

    app.add_middleware(_EarlyUploadLimit, max_bytes=store.max_upload_bytes + _MULTIPART_SLACK_BYTES)
    app.state.session_store = store
    app.include_router(build_router())

    sdir = Path(static_dir) if static_dir is not None else _DEFAULT_STATIC_DIR
    assets_dir = sdir / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    index_file = sdir / "index.html"

    def page(file: Path) -> FileResponse:
        # The hashed files under /assets never change, but these keep their name across versions:
        # without this header the browser may go on using the previous version after an upgrade.
        return FileResponse(file, headers={"Cache-Control": "no-cache"})

    @app.get("/", include_in_schema=False)
    def root() -> HTMLResponse:
        if index_file.is_file():
            return page(index_file)  # type: ignore[return-value]
        return HTMLResponse(
            "<h1>SKASim Planner</h1>"
            "<p>API is running. Build the web interface with "
            "<code>cd web && npm run build</code> to serve the UI here.</p>"
        )

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa_fallback(full_path: str) -> HTMLResponse:
        if full_path == "api" or full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")
        candidate = (sdir / full_path).resolve()
        if candidate.is_file() and sdir.resolve() in candidate.parents:
            return page(candidate)  # type: ignore[return-value]
        if index_file.is_file():
            return page(index_file)  # type: ignore[return-value]
        return HTMLResponse("Not found", status_code=404)

    return app
