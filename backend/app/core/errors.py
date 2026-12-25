"""Standard error response shape + exception handlers.

Every error response, regardless of cause, has the shape:
    {"error": {"code": "string", "message": "string", "request_id": "string"}}
"""

from __future__ import annotations

from typing import Any

import structlog
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.middleware import REQUEST_ID_HEADER

logger = structlog.get_logger(__name__)


class AppError(HTTPException):
    """An HTTPException that names its own error code.

    Without this, the code in the response body is derived from the status, so
    every 403 is "forbidden" and every 409 is "http_error" - fine for a human, no
    use to a client that must tell "you have hit your plan limit" from "your role
    does not allow this" in order to show the right message. `extra` adds fields
    the client needs to act (the existing document's id on a duplicate upload).
    """

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        extra: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(status_code=status_code, detail=message)
        self.code = code
        self.extra = extra or {}


def _error_body(
    code: str, message: str, request_id: str, extra: dict[str, Any] | None = None
) -> dict[str, Any]:
    error: dict[str, Any] = {"code": code, "message": message, "request_id": request_id}
    if extra:
        error.update(extra)
    return {"error": error}


def _request_id(request: Request) -> str:
    return getattr(request.state, "request_id", "unknown")


def _error_response(
    status_code: int,
    code: str,
    message: str,
    request_id: str,
    extra: dict[str, Any] | None = None,
) -> JSONResponse:
    # Unhandled exceptions are caught by Starlette's outer ServerErrorMiddleware,
    # which sits above RequestIDMiddleware - that middleware's own post-call_next
    # step (which normally adds this header) never runs for that path, so every
    # handler sets the header itself instead of relying on it.
    response = JSONResponse(
        status_code=status_code,
        content=_error_body(code, message, request_id, extra),
    )
    response.headers[REQUEST_ID_HEADER] = request_id
    return response


async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    # An AppError names its own code and may carry extra fields; everything else
    # gets a code derived from the status.
    if isinstance(exc, AppError):
        return _error_response(
            exc.status_code, exc.code, exc.detail, _request_id(request), exc.extra
        )

    code = "http_error"
    if exc.status_code == status.HTTP_404_NOT_FOUND:
        code = "not_found"
    elif exc.status_code == status.HTTP_401_UNAUTHORIZED:
        code = "unauthorized"
    elif exc.status_code == status.HTTP_403_FORBIDDEN:
        code = "forbidden"
    return _error_response(exc.status_code, code, exc.detail, _request_id(request))


async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    return _error_response(
        status.HTTP_422_UNPROCESSABLE_ENTITY,
        "validation_error",
        "Request validation failed.",
        _request_id(request),
    )


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    request_id = _request_id(request)
    logger.exception("unhandled_exception", request_id=request_id)
    return _error_response(
        status.HTTP_500_INTERNAL_SERVER_ERROR,
        "internal_server_error",
        "An unexpected error occurred.",
        request_id,
    )


def register_exception_handlers(app: FastAPI) -> None:
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)  # type: ignore[arg-type]
    app.add_exception_handler(RequestValidationError, validation_exception_handler)  # type: ignore[arg-type]
    app.add_exception_handler(Exception, unhandled_exception_handler)
