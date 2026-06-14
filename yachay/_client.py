"""
Yachay Python SDK client.

Usage::

    from yachay import Client

    client = Client(api_key="yck_...")

    response = client.chat.completions.create(
        model="llama-3.1-8b",
        messages=[{"role": "user", "content": "Hello!"}],
    )
    print(response.choices[0].message.content)
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Union

import httpx

from ._exceptions import APIError, AuthError, raise_for_status
from ._models import ChatCompletion, ModelList

# Avoid circular import: __init__.py imports from _client, so we read the
# version via importlib.metadata rather than importing from __init__.
try:
    from importlib.metadata import version as _pkg_version
    _VERSION = _pkg_version("yachay")
except Exception:
    # Fallback for editable installs where metadata may not be present.
    _VERSION = "0.0.0"

__all__ = ["Client"]

_DEFAULT_BASE_URL = "https://api.yachaymodels.com/v1"
_USER_AGENT = f"yachay-python/{_VERSION}"


class _Completions:
    """Namespace for ``client.chat.completions.*``."""

    def __init__(self, http: httpx.Client, base_url: str) -> None:
        self._http = http
        self._base_url = base_url.rstrip("/")

    def create(
        self,
        model: str,
        messages: List[Dict[str, str]],
        *,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        stream: bool = False,
    ) -> ChatCompletion:
        """Send a chat completion request.

        Args:
            model: Model ID to use. Currently supported:
                ``"llama-3.1-8b"`` and ``"deepseek-r1-distill-llama-8b"``.
            messages: Conversation history. Each item must have ``role``
                (``"system"``, ``"user"``, or ``"assistant"``) and ``content``.
            max_tokens: Maximum tokens to generate. Defaults to the model's
                built-in limit when omitted.
            temperature: Sampling temperature (0.0–2.0). Defaults to the
                model's default when omitted.

        Returns:
            A :class:`~yachay._models.ChatCompletion` instance.

        Raises:
            AuthError: If the API key is invalid.
            RateLimitError: If the rate limit is exceeded.
            APIError: For other non-2xx responses.

        Note:
            Streaming (``stream=True``) is not supported in v1 of this SDK.
            Pass ``stream=False`` or omit the argument entirely.
        """
        if stream:
            raise APIError(
                status=400,
                body="",
                message="Streaming is not yet supported. Remove stream=True.",
            )
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if temperature is not None:
            payload["temperature"] = temperature

        try:
            response = self._http.post(
                f"{self._base_url}/chat/completions",
                json=payload,
            )
        except httpx.TimeoutException as exc:
            raise APIError(status=408, body="", message="Request timed out.") from exc
        except httpx.TransportError as exc:
            raise APIError(status=0, body="", message=f"Connection error: {exc}") from exc
        if response.status_code >= 400:
            raise_for_status(response.status_code, response.text, dict(response.headers))
        return ChatCompletion._from_dict(response.json())


class _Chat:
    """Namespace for ``client.chat.*``."""

    def __init__(self, http: httpx.Client, base_url: str) -> None:
        self.completions = _Completions(http, base_url)


class _Models:
    """Namespace for ``client.models.*``."""

    def __init__(self, http: httpx.Client, base_url: str) -> None:
        self._http = http
        self._base_url = base_url.rstrip("/")

    def list(self) -> ModelList:
        """Return the list of models currently available for inference.

        Returns:
            A :class:`~yachay._models.ModelList` whose ``.data`` attribute
            contains :class:`~yachay._models.Model` objects with an ``id`` field.

        Raises:
            AuthError: If the API key is invalid.
            RateLimitError: If the rate limit is exceeded.
            APIError: For other non-2xx responses.
        """
        try:
            response = self._http.get(
                f"{self._base_url}/infer/playground/models",
            )
        except httpx.TimeoutException as exc:
            raise APIError(status=408, body="", message="Request timed out.") from exc
        except httpx.TransportError as exc:
            raise APIError(status=0, body="", message=f"Connection error: {exc}") from exc
        if response.status_code >= 400:
            raise_for_status(response.status_code, response.text, dict(response.headers))
        return ModelList._from_dict(response.json())


class Client:
    """Synchronous Yachay API client.

    Mirrors the OpenAI SDK's nested-namespace pattern so that existing
    OpenAI-compatible code can be migrated by swapping the import and
    client instantiation.

    Args:
        api_key: Your Yachay customer API key (``yck_...``). If omitted, the
            ``YACHAY_API_KEY`` environment variable is used.
        base_url: API base URL. Defaults to the public Yachay inference
            endpoint. Override for testing or when targeting a private
            deployment.
        timeout: Request timeout in seconds. Defaults to 60.

    Example::

        import yachay

        client = yachay.Client()  # reads YACHAY_API_KEY

        response = client.chat.completions.create(
            model="llama-3.1-8b",
            messages=[{"role": "user", "content": "What is machine learning?"}],
        )
        print(response.choices[0].message.content)

    Context-manager support::

        with yachay.Client(api_key="yck_...") as client:
            response = client.chat.completions.create(...)

    Note:
        Streaming responses are not supported in SDK v1. The underlying API
        supports a ``stream`` parameter but the client will not expose it
        until server-sent event handling is implemented.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = _DEFAULT_BASE_URL,
        timeout: float = 60.0,
    ) -> None:
        resolved_key = api_key or os.environ.get("YACHAY_API_KEY")
        if not resolved_key:
            raise AuthError(
                "No API key provided. Pass api_key= to Client() or set the "
                "YACHAY_API_KEY environment variable."
            )

        self._http = httpx.Client(
            headers={
                "Authorization": f"Bearer {resolved_key}",
                "User-Agent": _USER_AGENT,
                "Accept": "application/json",
                "Content-Type": "application/json",
            },
            timeout=httpx.Timeout(connect=10.0, read=timeout, write=30.0, pool=10.0),
        )
        self._base_url = base_url.rstrip("/")

        self.chat = _Chat(self._http, self._base_url)
        self.models = _Models(self._http, self._base_url)

    # ------------------------------------------------------------------
    # Connection lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the underlying HTTP connection pool."""
        self._http.close()

    def __enter__(self) -> "Client":
        return self

    def __exit__(
        self,
        exc_type: Any,
        exc_val: Any,
        exc_tb: Any,
    ) -> None:
        self.close()
