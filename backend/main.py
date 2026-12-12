from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from api.base_controller import router as health_router
from api.organization_controller import router as organization_router
from api.user_controller import router as user_router
from api.workspace_controller import router as workspace_router
from api.document_controller import router as document_router
from api.chat_controller import router as chat_router
from api.consumption_controller import router as consumption_router
from api.mcp_controller import router as mcp_router
from api.ai_credits_controller import router as ai_credits_router
from api.ai_model_config_controller import router as ai_model_config_router
from utils.logger import setup_logging
from utils.telemetry import TelemetryMiddleware, setup_telemetry
from core.exception_handler import global_exception_handler, AppError
from utils.object_storage import ensure_bucket
from database.db_engine import init_db
import logging
import os

FRONTEND_ORIGINS = [
    origin.strip()
    for origin in os.getenv("CORS_ALLOWED_ORIGINS", "http://localhost:3000").split(",")
    if origin.strip()
]



setup_logging()
logger = logging.getLogger("app.main")
setup_telemetry()

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting DocuSama backend...")
    init_db()
    logger.info("Database initialized successfully")
    # Production publisher gate: a named-but-unconfigured transport must
    # fail startup rather than silently swallow document-ready events.
    from events.factory import publisher_health, publisher_strict

    health = publisher_health()
    if publisher_strict() and not health["healthy"]:
        raise RuntimeError(
            f"Event publisher misconfigured for production: {health['detail']}"
        )
    logger.info("Event publisher ready: %s", health["detail"])
    # Storage readiness is not a startup requirement: uploads fail fast on
    # first use if R2 is misconfigured, so a broken/absent object store must
    # not prevent the API from serving (e.g. doc-free eval runs in CI).
    try:
        ensure_bucket()
        logger.info("Object storage ready")
    except Exception as exc:
        logger.warning("Object storage unavailable at startup (deferred to first use): %s", exc)
    yield
    logger.info("Shutting down DocuSama backend...")
    # Stop accepting new chat turn tasks; the pool tracks its live workers
    # so no turn thread silently outlives the process.
    from middlewares.stream_concurrency import chat_turn_pool
    chat_turn_pool().shutdown(wait=False)

app = FastAPI(lifespan=lifespan)

# Rate limiting (slowapi — the standard FastAPI rate-limiting library):
# per-route limits are declared as decorators; the middleware enforces them
# and the registered handler turns RateLimitExceeded into 429 + Retry-After.
from slowapi import _rate_limit_exceeded_handler  # noqa: F401
from slowapi.errors import RateLimitExceeded  # noqa: E402
from middlewares.rate_limiting import (  # noqa: E402
    install_rate_limit_middleware, limiter, rate_limit_exceeded_handler,
)

app.state.limiter = limiter
install_rate_limit_middleware(app)
app.add_middleware(
    CORSMiddleware,
    allow_origins=FRONTEND_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# Outermost middleware: request correlation + HTTP RED metrics for every
# response, including streamed SSE bodies.
app.add_middleware(TelemetryMiddleware)
app.add_exception_handler(AppError, global_exception_handler)
app.add_exception_handler(RateLimitExceeded, rate_limit_exceeded_handler)
app.add_exception_handler(Exception, global_exception_handler)
app.include_router(health_router)
app.include_router(organization_router)
app.include_router(user_router)
app.include_router(workspace_router)
app.include_router(document_router)
app.include_router(chat_router)
app.include_router(consumption_router)
app.include_router(mcp_router)
app.include_router(ai_credits_router)
app.include_router(ai_model_config_router)
