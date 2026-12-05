"""FastAPI application factory. Models are initialised once in the lifespan handler."""
from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.api.routes import router, v1
from backend.core.config import Settings, get_settings
from backend.core.logging import get_logger, setup_logging
from backend.core.state import AppState, build_state
from backend.services.llm_client import LLMClient

log = get_logger("api")


def create_app(settings: Optional[Settings] = None, llm: Optional[LLMClient] = None) -> FastAPI:
    settings = settings or get_settings()
    setup_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.rs = build_state(settings, llm)
        log.info("ResolveAI ready: mode=%s classifier=%s llm_enabled=%s", settings.app_mode, app.state.rs.ml.version, app.state.rs.llm.enabled)
        yield

    app = FastAPI(title="ResolveAI - Agentic Log Classification & Intelligence", version="1.0.0", lifespan=lifespan,
                  description="Hybrid log classification (regex -> transformer ML -> LLM), RAG troubleshooting and a LangGraph investigation agent.")
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_list, allow_methods=["*"], allow_headers=["*"])

    @app.middleware("http")
    async def guard(request: Request, call_next):
        rid = uuid.uuid4().hex[:12]
        rs: Optional[AppState] = getattr(request.app.state, "rs", None)
        if rs and rs.limiter and request.url.path.startswith("/api/") and not rs.limiter.allow(request.client.host if request.client else "x"):
            return JSONResponse({"error": "rate_limited", "detail": "too many requests", "request_id": rid}, status_code=429, headers={"Retry-After": "30"})
        resp = await call_next(request)
        resp.headers["X-Request-ID"] = rid
        return resp

    @app.exception_handler(RequestValidationError)
    async def validation_handler(request: Request, exc: RequestValidationError):
        errs = [{"loc": list(e.get("loc", [])), "msg": e.get("msg")} for e in exc.errors()]
        return JSONResponse({"error": "validation_error", "detail": errs}, status_code=422)

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception):
        rid = uuid.uuid4().hex[:12]
        log.exception("unhandled error rid=%s path=%s", rid, request.url.path)
        return JSONResponse({"error": "internal_error", "detail": "unexpected server error", "request_id": rid}, status_code=500)

    app.include_router(router)
    app.include_router(v1)
    return app


app = create_app()
