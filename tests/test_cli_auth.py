"""
Tests for yachay.cli.auth — auth resolution, token refresh logic.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Optional
from unittest.mock import MagicMock, patch

import httpx
import pytest

from yachay.cli.auth import (
    CONDORBOX_WEB_API_KEY,
    SessionExpiredError,
    _refresh_id_token,
    _SECURETOKEN_URL,
    resolve_auth,
)
from yachay.cli.config import load_identity, save_identity
from yachay.cli.credentials import get_refresh_token, store_refresh_token

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_response(status: int, body: Any) -> httpx.Response:
    content = json.dumps(body).encode()
    return httpx.Response(
        status_code=status,
        headers={"content-type": "application/json"},
        content=content,
        request=httpx.Request("POST", _SECURETOKEN_URL),
    )


class _MockTransport(httpx.BaseTransport):
    def __init__(self, status: int, body: Any) -> None:
        self._status = status
        self._body = body
        self.last_request: Optional[httpx.Request] = None

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        self.last_request = request
        return _make_response(self._status, self._body)


# ---------------------------------------------------------------------------
# resolve_auth — precedence tests
# ---------------------------------------------------------------------------

class TestResolveAuthPrecedence:
    def test_explicit_api_key_wins(self) -> None:
        """Explicit --api-key flag takes precedence over env and stored session."""
        with patch.dict(os.environ, {"YACHAY_API_KEY": "yck_env_key"}):
            header, mode = resolve_auth(explicit_api_key="yck_explicit")
        assert header == "Bearer yck_explicit"
        assert mode == "api-key"

    def test_env_var_beats_stored_session(self, tmp_path) -> None:
        """YACHAY_API_KEY env var takes priority over stored Firebase session."""
        with patch.dict(os.environ, {"YACHAY_API_KEY": "yck_from_env"}):
            header, mode = resolve_auth(explicit_api_key=None)
        assert header == "Bearer yck_from_env"
        assert mode == "api-key"

    def test_no_auth_raises_runtime_error(self, tmp_path) -> None:
        """If no auth source is available, RuntimeError is raised."""
        with patch.dict(os.environ, {}, clear=True):
            env = {k: v for k, v in os.environ.items() if k != "YACHAY_API_KEY"}
            with patch.dict(os.environ, env, clear=True):
                with patch("yachay.cli.auth.load_identity", return_value=None):
                    with pytest.raises(RuntimeError, match="Not authenticated"):
                        resolve_auth(explicit_api_key=None)

    def test_firebase_session_used_when_token_valid(self, tmp_path) -> None:
        """A non-expired Firebase session is returned without a refresh."""
        future_expiry = time.time() + 7200  # 2 hours from now
        identity = {
            "uid": "user123",
            "email": "test@example.com",
            "id_token": "fake-id-token",
            "id_token_expiry": future_expiry,
        }
        with patch.dict(os.environ, {}, clear=True):
            env = {k: v for k, v in os.environ.items() if k != "YACHAY_API_KEY"}
            with patch.dict(os.environ, env, clear=True):
                with patch("yachay.cli.auth.load_identity", return_value=identity):
                    with patch("yachay.cli.auth.get_refresh_token", return_value="rt_abc"):
                        header, mode = resolve_auth(explicit_api_key=None)
        assert header == "Bearer fake-id-token"
        assert mode == "firebase"

    def test_firebase_token_refreshed_when_expired(self, tmp_path) -> None:
        """An expired id_token is refreshed before use."""
        past_expiry = time.time() - 100  # already expired
        identity = {
            "uid": "user123",
            "email": "test@example.com",
            "id_token": "old-id-token",
            "id_token_expiry": past_expiry,
        }
        new_token_body = {
            "id_token": "new-id-token",
            "refresh_token": "new-rt",
        }
        transport = _MockTransport(200, new_token_body)
        http = httpx.Client(transport=transport)

        with patch.dict(os.environ, {}, clear=True):
            env = {k: v for k, v in os.environ.items() if k != "YACHAY_API_KEY"}
            with patch.dict(os.environ, env, clear=True):
                with patch("yachay.cli.auth.load_identity", return_value=identity):
                    with patch("yachay.cli.auth.get_refresh_token", return_value="old-rt"):
                        with patch("yachay.cli.auth.save_identity") as mock_save:
                            with patch("yachay.cli.auth.store_refresh_token") as mock_store:
                                header, mode = resolve_auth(
                                    explicit_api_key=None,
                                    http_client=http,
                                )
        assert header == "Bearer new-id-token"
        assert mode == "firebase"
        mock_save.assert_called_once()
        mock_store.assert_called_once_with("user123", "new-rt")

    def test_firebase_missing_refresh_token_raises(self) -> None:
        """If keychain has no refresh token, RuntimeError is raised."""
        identity = {
            "uid": "user123",
            "email": "test@example.com",
            "id_token": "fake-token",
            "id_token_expiry": time.time() + 7200,
        }
        with patch.dict(os.environ, {}, clear=True):
            env = {k: v for k, v in os.environ.items() if k != "YACHAY_API_KEY"}
            with patch.dict(os.environ, env, clear=True):
                with patch("yachay.cli.auth.load_identity", return_value=identity):
                    with patch("yachay.cli.auth.get_refresh_token", return_value=None):
                        with pytest.raises(RuntimeError, match="incomplete"):
                            resolve_auth(explicit_api_key=None)


# ---------------------------------------------------------------------------
# Token refresh
# ---------------------------------------------------------------------------

class TestTokenRefresh:
    def test_successful_refresh(self) -> None:
        """Successful refresh returns (new_id_token, new_refresh_token)."""
        body = {"id_token": "id_new", "refresh_token": "rt_new"}
        transport = _MockTransport(200, body)
        http = httpx.Client(transport=transport)

        id_token, rt = _refresh_id_token("uid1", "old-rt", http_client=http)
        assert id_token == "id_new"
        assert rt == "rt_new"

    def test_refresh_posts_to_securetoken(self) -> None:
        """Refresh must POST to the securetoken endpoint.

        Item 19: API key must be sent via X-Goog-Api-Key header, NOT ?key= query param.
        """
        body = {"id_token": "tok", "refresh_token": "rt"}
        transport = _MockTransport(200, body)
        http = httpx.Client(transport=transport)

        _refresh_id_token("uid1", "rt_old", http_client=http)
        req = transport.last_request
        assert req is not None
        assert "securetoken.googleapis.com" in str(req.url)
        # Key must be in header, not in the URL query string (keeps it out of logs)
        assert CONDORBOX_WEB_API_KEY not in str(req.url), (
            "API key must not appear in URL query string"
        )
        assert req.headers.get("x-goog-api-key") == CONDORBOX_WEB_API_KEY, (
            "API key must be sent via X-Goog-Api-Key header"
        )

    def test_refresh_sends_grant_type(self) -> None:
        """Request body must include grant_type=refresh_token."""
        body = {"id_token": "tok", "refresh_token": "rt"}
        transport = _MockTransport(200, body)
        http = httpx.Client(transport=transport)

        _refresh_id_token("uid1", "rt_old", http_client=http)
        req = transport.last_request
        assert req is not None
        # Form-encoded body
        request_body = req.content.decode()
        assert "grant_type=refresh_token" in request_body
        assert "refresh_token=rt_old" in request_body

    def test_non_200_raises_session_expired(self) -> None:
        """A non-200 response must raise SessionExpiredError."""
        body = {"error": {"code": 400, "message": "TOKEN_EXPIRED"}}
        transport = _MockTransport(400, body)
        http = httpx.Client(transport=transport)

        with pytest.raises(SessionExpiredError, match="expired"):
            _refresh_id_token("uid1", "bad-rt", http_client=http)

    def test_missing_id_token_in_response_raises(self) -> None:
        """Response without id_token field must raise SessionExpiredError."""
        body = {"refresh_token": "rt_new"}  # id_token missing
        transport = _MockTransport(200, body)
        http = httpx.Client(transport=transport)

        with pytest.raises(SessionExpiredError):
            _refresh_id_token("uid1", "rt_old", http_client=http)

    def test_refresh_token_falls_back_to_old_when_absent(self) -> None:
        """If the response omits refresh_token, the old one is returned."""
        body = {"id_token": "new-id"}  # refresh_token absent
        transport = _MockTransport(200, body)
        http = httpx.Client(transport=transport)

        id_token, rt = _refresh_id_token("uid1", "original-rt", http_client=http)
        assert id_token == "new-id"
        assert rt == "original-rt"


# ---------------------------------------------------------------------------
# CONDORBOX_WEB_API_KEY — sanity
# ---------------------------------------------------------------------------

class TestFirebaseConfig:
    def test_web_api_key_is_embedded(self) -> None:
        """The condorbox public Firebase API key must be present."""
        assert CONDORBOX_WEB_API_KEY == "AIzaSyBWoLMGZk7Zf39TILPYG1nB69xJxiXBX3s"

    def test_securetoken_url_no_key_in_query(self) -> None:
        """Item 19: API key must NOT appear in the securetoken URL (sent via header instead)."""
        assert "securetoken.googleapis.com" in _SECURETOKEN_URL
        assert CONDORBOX_WEB_API_KEY not in _SECURETOKEN_URL, (
            "API key must not appear in URL query string — use X-Goog-Api-Key header"
        )
