"""
Yachay SDK exception hierarchy.

All exceptions raised by the client are subclasses of ``YachayError``.
HTTP errors are mapped from status codes in a single place: ``raise_for_status``.
"""

from __future__ import annotations

import json
from typing import Optional


class YachayError(Exception):
    """Base class for all Yachay SDK errors."""


class AuthError(YachayError):
    """Raised when the API key is missing or rejected (HTTP 401)."""

    def __init__(self, message: str, status: int = 401, body: str = "") -> None:
        self.status = status
        self.body = body
        super().__init__(message)


class RateLimitError(YachayError):
    """Raised when the API rate limit is exceeded (HTTP 429)."""

    def __init__(
        self,
        message: str,
        status: int = 429,
        body: str = "",
        retry_after: Optional[int] = None,
    ) -> None:
        self.status = status
        self.body = body
        self.retry_after = retry_after
        super().__init__(message)


class APIError(YachayError):
    """Raised for any non-2xx response not otherwise mapped."""

    def __init__(self, status: int, body: str, message: Optional[str] = None) -> None:
        self.status = status
        self.body = body
        super().__init__(message or f"HTTP {status}: {body}")


def _extract_detail_message(body: str) -> Optional[str]:
    """Attempt to parse the server's structured error message from the response body.

    Supports two server response shapes:
      {"detail": {"code": "...", "message": "..."}}   — structured envelope
      {"detail": "some string message"}               — plain string detail

    Falls back to None on any parse failure so the caller can use the raw body.
    """
    try:
        data = json.loads(body)
    except (ValueError, TypeError):
        return None
    detail = data.get("detail")
    if isinstance(detail, dict):
        msg = detail.get("message")
        if isinstance(msg, str) and msg:
            return msg
    if isinstance(detail, str) and detail:
        return detail
    return None


def raise_for_status(
    status: int,
    body: str,
    headers: Optional[dict] = None,
) -> None:
    """Map an HTTP error status code to the appropriate exception.

    Parses the server's structured error message from the response body when
    available (``{"detail": {"code": ..., "message": ...}}`` or
    ``{"detail": "..."}``), surfacing it as the exception's primary message.
    Falls back to the raw body text on parse failure.

    Args:
        status: HTTP response status code.
        body: Raw response body text (used in error messages).
        headers: Optional response headers dict; used to extract ``Retry-After``
            for :class:`RateLimitError`.

    Raises:
        AuthError: For 401 Unauthorized.
        RateLimitError: For 429 Too Many Requests.
        APIError: For any other non-2xx status.
    """
    detail_msg = _extract_detail_message(body)

    if status == 401:
        base = detail_msg or body
        raise AuthError(
            f"Invalid or missing API key (HTTP 401): {base}. "
            f"Set your key via the YACHAY_API_KEY environment variable "
            f"or pass api_key= to Client().",
            status=status,
            body=body,
        )
    if status == 429:
        base = detail_msg or body
        retry_after: Optional[int] = None
        if headers:
            raw = headers.get("retry-after") or headers.get("Retry-After")
            if raw is not None:
                try:
                    retry_after = int(raw)
                except (ValueError, TypeError):
                    pass
        raise RateLimitError(
            f"Rate limit exceeded (HTTP 429): {base}. "
            f"Please slow down your requests.",
            status=status,
            body=body,
            retry_after=retry_after,
        )
    if status >= 400:
        message = detail_msg or None
        raise APIError(status=status, body=body, message=message and f"HTTP {status}: {message}")
