"""Image magic-byte guards, API key auth, rate limiting, and security headers."""

from __future__ import annotations

import hmac
import re
import uuid
from collections.abc import Callable

from fastapi import Header, HTTPException, Request, Response, status
from slowapi import Limiter
from slowapi.util import get_remote_address
from starlette.middleware.base import BaseHTTPMiddleware

from app.core.config import get_settings

limiter = Limiter(key_func=get_remote_address)
SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]")


def detect_image_format(header: bytes) -> str | None:
    if len(header) < 12:
        return None
    if header[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if header[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if header[:2] == b"BM":
        return "bmp"
    if header[:4] == b"RIFF" and header[8:12] == b"WEBP":
        return "webp"
    return None


def validate_image_upload(raw_bytes: bytes, filename: str | None) -> tuple[str, str]:
    settings = get_settings()
    if not raw_bytes:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Empty image upload.")
    if len(raw_bytes) > settings.max_image_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Image exceeds 10 MB safety limit.",
        )
    fmt = detect_image_format(raw_bytes[:16])
    if fmt is None:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Magic-byte check failed. Only PNG, JPEG, BMP, or WEBP images are allowed.",
        )
    base = (filename or f"frame.{fmt}").split("/")[-1].split("\\")[-1]
    safe = SAFE_NAME_RE.sub("_", base)[:120] or f"frame.{fmt}"
    return safe, fmt


def verify_api_key(x_api_key: str | None = Header(default=None)) -> None:
    settings = get_settings()
    if not settings.api_key_enabled:
        return
    if not settings.api_key or not x_api_key:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key.")
    if not hmac.compare_digest(x_api_key.encode("utf-8"), settings.api_key.encode("utf-8")):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key.")


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = req_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Cache-Control"] = "no-store"
        return response
