"""
SDK hardening tests — behavioral fixes from adversarial review.

Covers items 1–10 not already exercised by test_client.py or test_cli_commands.py.
"""

from __future__ import annotations

import json
import sys
from io import StringIO
from typing import Any, Dict, Optional
from unittest.mock import MagicMock, patch

import httpx
import pytest
from typer.testing import CliRunner

import yachay
from yachay import APIError, AuthError, ChatCompletion, Client, Model, ModelList, RateLimitError
from yachay._client import _DEFAULT_BASE_URL, _USER_AGENT
from yachay._exceptions import raise_for_status
from yachay.cli.__main__ import app

runner = CliRunner()
FAKE_KEY = "yck_hardening_test"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_response(status: int, body: Any, headers: Optional[dict] = None) -> httpx.Response:
    content = json.dumps(body).encode()
    h = {"content-type": "application/json"}
    if headers:
        h.update(headers)
    return httpx.Response(
        status_code=status,
        headers=h,
        content=content,
        request=httpx.Request("GET", "https://api.yachaymodels.com/v1"),
    )


class _RaisingTransport(httpx.BaseTransport):
    """Transport that raises a given exception when a request is attempted."""

    def __init__(self, exc: Exception) -> None:
        self._exc = exc

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        raise self._exc


def _client_raising(exc: Exception) -> Client:
    client = Client(api_key=FAKE_KEY)
    client._http = httpx.Client(
        transport=_RaisingTransport(exc),
        headers={"Authorization": f"Bearer {FAKE_KEY}", "User-Agent": _USER_AGENT},
    )
    from yachay._client import _Chat, _Models
    client.chat = _Chat(client._http, client._base_url)
    client.models = _Models(client._http, client._base_url)
    return client


class _StaticTransport(httpx.BaseTransport):
    def __init__(self, status: int, body: Any, headers: Optional[dict] = None) -> None:
        self._status = status
        self._body = body
        self._headers = headers or {}

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        return _make_response(self._status, self._body, self._headers)


def _client_with_static(status: int, body: Any, headers: Optional[dict] = None) -> Client:
    client = Client(api_key=FAKE_KEY)
    client._http = httpx.Client(
        transport=_StaticTransport(status, body, headers),
        headers={"Authorization": f"Bearer {FAKE_KEY}", "User-Agent": _USER_AGENT},
    )
    from yachay._client import _Chat, _Models
    client.chat = _Chat(client._http, client._base_url)
    client.models = _Models(client._http, client._base_url)
    return client


CHAT_PAYLOAD: Dict[str, Any] = {
    "id": "cmpl-hardening",
    "object": "chat.completion",
    "created": 1718000001,
    "model": "llama-3.1-8b",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "hi"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
}


# ---------------------------------------------------------------------------
# Item 1 — Model._from_dict handles slug-keyed backend shape
# ---------------------------------------------------------------------------

class TestModelSlugParsing:
    def test_model_id_from_slug(self) -> None:
        m = Model._from_dict({"slug": "llama-3.1-8b", "display_name": "Llama 3.1 8B"})
        assert m.id == "llama-3.1-8b"

    def test_model_display_name_parsed(self) -> None:
        m = Model._from_dict({"slug": "llama-3.1-8b", "display_name": "Llama 3.1 8B"})
        assert m.display_name == "Llama 3.1 8B"

    def test_model_id_falls_back_through_id_then_model_id_then_slug(self) -> None:
        assert Model._from_dict({"id": "a", "slug": "b"}).id == "a"
        assert Model._from_dict({"model_id": "b", "slug": "c"}).id == "b"
        assert Model._from_dict({"slug": "c"}).id == "c"

    def test_model_display_name_empty_when_absent(self) -> None:
        m = Model._from_dict({"slug": "llama-3.1-8b"})
        assert m.display_name == ""

    def test_model_from_plain_string(self) -> None:
        m = Model._from_dict("llama-3.1-8b")  # type: ignore[arg-type]
        assert m.id == "llama-3.1-8b"


# ---------------------------------------------------------------------------
# Item 2 — TimeoutException / TransportError → APIError / YachayError
# ---------------------------------------------------------------------------

class TestNetworkErrorWrapping:
    def test_timeout_on_chat_raises_api_error(self) -> None:
        client = _client_raising(httpx.TimeoutException("timed out"))
        with pytest.raises(APIError) as exc_info:
            client.chat.completions.create(
                model="llama-3.1-8b",
                messages=[{"role": "user", "content": "hi"}],
            )
        assert exc_info.value.status == 408
        assert "timed out" in str(exc_info.value).lower() or "timed" in str(exc_info.value).lower()
        client.close()

    def test_timeout_on_chat_is_yachay_error(self) -> None:
        client = _client_raising(httpx.TimeoutException("timed out"))
        with pytest.raises(yachay.YachayError):
            client.chat.completions.create(
                model="llama-3.1-8b",
                messages=[{"role": "user", "content": "hi"}],
            )
        client.close()

    def test_connect_error_on_chat_raises_api_error(self) -> None:
        client = _client_raising(httpx.ConnectError("connection refused"))
        with pytest.raises(APIError) as exc_info:
            client.chat.completions.create(
                model="llama-3.1-8b",
                messages=[{"role": "user", "content": "hi"}],
            )
        assert exc_info.value.status == 0
        client.close()

    def test_connect_error_on_chat_is_yachay_error(self) -> None:
        client = _client_raising(httpx.ConnectError("connection refused"))
        with pytest.raises(yachay.YachayError):
            client.chat.completions.create(
                model="llama-3.1-8b",
                messages=[{"role": "user", "content": "hi"}],
            )
        client.close()

    def test_timeout_on_models_list_raises_api_error(self) -> None:
        client = _client_raising(httpx.TimeoutException("timed out"))
        with pytest.raises(APIError) as exc_info:
            client.models.list()
        assert exc_info.value.status == 408
        client.close()

    def test_connect_error_on_models_list_raises_api_error(self) -> None:
        client = _client_raising(httpx.ConnectError("connection refused"))
        with pytest.raises(APIError) as exc_info:
            client.models.list()
        assert exc_info.value.status == 0
        client.close()

    def test_transport_error_chained_from_original(self) -> None:
        """The APIError must chain __cause__ from the original httpx exception."""
        original = httpx.ConnectError("connection refused")
        client = _client_raising(original)
        with pytest.raises(APIError) as exc_info:
            client.chat.completions.create(
                model="llama-3.1-8b",
                messages=[{"role": "user", "content": "hi"}],
            )
        assert exc_info.value.__cause__ is original
        client.close()


# ---------------------------------------------------------------------------
# Item 3 — ChatCompletion.created field
# ---------------------------------------------------------------------------

class TestChatCompletionCreated:
    def test_created_field_parsed(self) -> None:
        client = _client_with_static(200, CHAT_PAYLOAD)
        result = client.chat.completions.create(
            model="llama-3.1-8b",
            messages=[{"role": "user", "content": "hi"}],
        )
        assert result.created == 1718000001
        client.close()

    def test_created_defaults_to_zero_when_missing(self) -> None:
        payload_no_created = {k: v for k, v in CHAT_PAYLOAD.items() if k != "created"}
        client = _client_with_static(200, payload_no_created)
        result = client.chat.completions.create(
            model="llama-3.1-8b",
            messages=[{"role": "user", "content": "hi"}],
        )
        assert result.created == 0
        client.close()

    def test_created_is_int(self) -> None:
        client = _client_with_static(200, CHAT_PAYLOAD)
        result = client.chat.completions.create(
            model="llama-3.1-8b",
            messages=[{"role": "user", "content": "hi"}],
        )
        assert isinstance(result.created, int)
        client.close()


# ---------------------------------------------------------------------------
# Item 5 — _USER_AGENT tracks __version__
# ---------------------------------------------------------------------------

class TestUserAgentVersion:
    def test_user_agent_contains_current_version(self) -> None:
        assert yachay.__version__ in _USER_AGENT

    def test_user_agent_format(self) -> None:
        assert _USER_AGENT.startswith("yachay-python/")


# ---------------------------------------------------------------------------
# Item 6 — AuthError / RateLimitError have status + body attributes
# ---------------------------------------------------------------------------

class TestExceptionHierarchyAttributes:
    def test_auth_error_has_status(self) -> None:
        with pytest.raises(AuthError) as exc_info:
            raise_for_status(401, '{"detail": "bad key"}')
        assert exc_info.value.status == 401

    def test_auth_error_has_body(self) -> None:
        body = '{"detail": "bad key"}'
        with pytest.raises(AuthError) as exc_info:
            raise_for_status(401, body)
        assert exc_info.value.body == body

    def test_rate_limit_error_has_status(self) -> None:
        with pytest.raises(RateLimitError) as exc_info:
            raise_for_status(429, "rate limited")
        assert exc_info.value.status == 429

    def test_rate_limit_error_has_body(self) -> None:
        body = "rate limited"
        with pytest.raises(RateLimitError) as exc_info:
            raise_for_status(429, body)
        assert exc_info.value.body == body

    def test_rate_limit_retry_after_parsed(self) -> None:
        with pytest.raises(RateLimitError) as exc_info:
            raise_for_status(429, "slow down", headers={"retry-after": "30"})
        assert exc_info.value.retry_after == 30

    def test_rate_limit_retry_after_none_when_absent(self) -> None:
        with pytest.raises(RateLimitError) as exc_info:
            raise_for_status(429, "slow down")
        assert exc_info.value.retry_after is None

    def test_except_yachay_error_gives_status_on_auth(self) -> None:
        """Catch-all except YachayError as e: e.status must work for 401."""
        with pytest.raises(yachay.YachayError) as exc_info:
            raise_for_status(401, "unauthorized")
        assert exc_info.value.status == 401  # type: ignore[attr-defined]

    def test_except_yachay_error_gives_status_on_rate_limit(self) -> None:
        """Catch-all except YachayError as e: e.status must work for 429."""
        with pytest.raises(yachay.YachayError) as exc_info:
            raise_for_status(429, "too many")
        assert exc_info.value.status == 429  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Item 7 — stream=True raises APIError with helpful message
# ---------------------------------------------------------------------------

class TestStreamNotSupported:
    def test_stream_true_raises_api_error(self) -> None:
        client = Client(api_key=FAKE_KEY)
        with pytest.raises(APIError) as exc_info:
            client.chat.completions.create(
                model="llama-3.1-8b",
                messages=[{"role": "user", "content": "hi"}],
                stream=True,
            )
        assert "streaming" in str(exc_info.value).lower()
        client.close()

    def test_stream_true_status_400(self) -> None:
        client = Client(api_key=FAKE_KEY)
        with pytest.raises(APIError) as exc_info:
            client.chat.completions.create(
                model="llama-3.1-8b",
                messages=[{"role": "user", "content": "hi"}],
                stream=True,
            )
        assert exc_info.value.status == 400
        client.close()

    def test_stream_false_does_not_raise_immediately(self) -> None:
        """stream=False must not raise before the HTTP call is made."""
        # We deliberately let it try to connect and fail at the network level,
        # but NOT with a stream-related error.
        client = _client_raising(httpx.ConnectError("no network"))
        with pytest.raises(APIError) as exc_info:
            client.chat.completions.create(
                model="llama-3.1-8b",
                messages=[{"role": "user", "content": "hi"}],
                stream=False,
            )
        # Should be a connection error (status=0), NOT a streaming error (status=400)
        assert exc_info.value.status == 0
        client.close()


# ---------------------------------------------------------------------------
# Item 8 — CLI --json mode emits JSON on auth failure
# ---------------------------------------------------------------------------

class TestCliJsonAuthFailure:
    def _extract_json_from_output(self, output: str) -> dict:
        """Parse rich's pretty-printed JSON block from CliRunner output."""
        # rich.print_json emits multi-line pretty JSON; json.loads handles that.
        try:
            return json.loads(output.strip())
        except json.JSONDecodeError:
            # Try each line (for embedded single-line JSON)
            for line in output.strip().splitlines():
                line = line.strip()
                if line.startswith("{") and line.endswith("}"):
                    try:
                        return json.loads(line)
                    except json.JSONDecodeError:
                        pass
            pytest.fail(f"No JSON object found in output: {output!r}")

    def test_no_creds_json_mode_emits_json_on_stderr(self) -> None:
        """--json mode: unauthenticated command → JSON on stderr, not plain text."""
        with patch("yachay.cli.__main__.resolve_auth", side_effect=RuntimeError("not authenticated")):
            result = runner.invoke(app, ["--json", "account", "me"], catch_exceptions=False)
        assert result.exit_code == 1
        parsed = self._extract_json_from_output(result.output)
        assert "error" in parsed
        assert "type" in parsed

    def test_session_expired_json_mode_emits_json(self) -> None:
        """--json mode: SessionExpiredError → JSON on stderr."""
        from yachay.cli.auth import SessionExpiredError
        with patch(
            "yachay.cli.__main__.resolve_auth",
            side_effect=SessionExpiredError("session expired"),
        ):
            result = runner.invoke(app, ["--json", "account", "me"], catch_exceptions=False)
        assert result.exit_code == 1
        parsed = self._extract_json_from_output(result.output)
        assert "error" in parsed
        assert "type" in parsed


# ---------------------------------------------------------------------------
# Item 9 — version subcommand honours --json
# ---------------------------------------------------------------------------

class TestVersionSubcommandJson:
    def test_version_subcommand_json_output(self) -> None:
        result = runner.invoke(app, ["--json", "version"])
        assert result.exit_code == 0
        # rich.print_json outputs multi-line pretty JSON; parse the whole block
        parsed = json.loads(result.output.strip())
        assert "version" in parsed
        assert parsed["version"] == yachay.__version__

    def test_version_subcommand_plain_output(self) -> None:
        result = runner.invoke(app, ["version"])
        assert result.exit_code == 0
        assert yachay.__version__ in result.output


# ---------------------------------------------------------------------------
# Item 10 — compare_base defaults to False
# ---------------------------------------------------------------------------

class TestCompareBaseDefault:
    def test_compare_base_default_is_false(self) -> None:
        """--compare-base must default to False to avoid accidental double-billing."""
        captured_kwargs: dict = {}

        def fake_cmd_infer_playground(**kwargs):  # type: ignore[override]
            captured_kwargs.update(kwargs)

        with patch("yachay.cli.__main__.resolve_auth", return_value=("Bearer yck_test", "api-key")):
            with patch("yachay.cli.__main__.cmd_infer_playground", side_effect=fake_cmd_infer_playground):
                runner.invoke(
                    app,
                    ["infer", "playground", "--model", "llama-3.1-8b", "--prompt", "hi"],
                    catch_exceptions=False,
                )

        assert "compare_base" in captured_kwargs, "compare_base was not passed to cmd_infer_playground"
        assert captured_kwargs["compare_base"] is False, (
            f"compare_base should default False; got {captured_kwargs['compare_base']!r}"
        )
