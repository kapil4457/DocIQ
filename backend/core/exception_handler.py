from fastapi.responses import JSONResponse
from fastapi import Request, status
from fastapi.exceptions import RequestValidationError
import logging
import os
import uuid

logger = logging.getLogger("app.errors")


class AppError(Exception):
    status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
    default_detail = "An unexpected error occurred."

    def __init__(self, detail: str | None = None):
        self.detail = detail or self.default_detail
        super().__init__(self.detail)


class NotFoundError(AppError):
    status_code = status.HTTP_404_NOT_FOUND
    default_detail = "Resource not found"


class UnauthorizedError(AppError):
    status_code = status.HTTP_401_UNAUTHORIZED
    default_detail = "Authentication required"


class ForbiddenError(AppError):
    status_code = status.HTTP_403_FORBIDDEN
    default_detail = "Insufficient permissions"


class ConflictError(AppError):
    status_code = status.HTTP_409_CONFLICT
    default_detail = "Resource state conflict"


class BadRequestError(AppError):
    status_code = status.HTTP_400_BAD_REQUEST
    default_detail = "Invalid request"


class ObjectStorageError(AppError):
    status_code = status.HTTP_502_BAD_GATEWAY
    default_detail = "Failed to initialize file upload"


# Detail shown for ANY 5xx: never the exception string. Provider bodies,
# tokens, MCP headers and API keys routinely live there, and the handler
# cannot tell which — so none of them egress.
_INTERNAL_ERROR_DETAIL = "We couldn't complete your request. Please try again."


async def global_exception_handler(request: Request, exc: Exception):
    if isinstance(exc, RequestValidationError):
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "error": "ValidationError",
                "detail": exc.errors(),
            },
        )

    status_code = getattr(exc, "status_code", 500)
    # AppError details are our own safe, actionable messages (404/403/409/…).
    # Everything else — provider bodies, DB errors, third-party exceptions —
    # is replaced by a generic detail and logged server-side with the stack.
    safe_detail = (
        getattr(exc, "detail", None)
        if isinstance(exc, AppError) and status_code < 500
        else _INTERNAL_ERROR_DETAIL
    )
    request_id = (
        getattr(request.state, "request_id", None)
        or os.getenv("REQUEST_ID_OVERRIDE")
        or uuid.uuid4().hex
    )
    try:
        from utils.telemetry import current_request_id, record_event

        request_id = current_request_id() or request_id
        record_event(
            "http.error",
            {
                "request_id": request_id,
                "status": status_code,
                "error_type": type(exc).__name__,
                "http_method": request.method,
                "http_route": request.url.path,
            },
        )
    except Exception:  # noqa: BLE001 — diagnostics must never mask the error
        logger.debug("Telemetry error event failed", exc_info=True)

    # Server-side evidence: the full stack (logs stay internal) correlated
    # with the request id returned to the client. Handled business errors
    # (4xx AppError) are a warning; anything else carries the stack.
    if isinstance(exc, AppError) and status_code < 500:
        logger.warning(
            "Request error on %s %s (request_id=%s): %s",
            request.method, request.url.path, request_id, exc.detail,
        )
    else:
        logger.error(
            "Unhandled error on %s %s (request_id=%s)",
            request.method, request.url.path, request_id,
            exc_info=exc,
        )

    return JSONResponse(
        status_code=status_code,
        content={
            "error": type(exc).__name__,
            "detail": safe_detail,
            "request_id": request_id,
        }
    )
