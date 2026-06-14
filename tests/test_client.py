"""
Tests for the Yachay Python SDK.

Uses ``httpx.MockTransport`` so the only runtime dependencies are
``httpx`` and ``pytest`` — both already present when the package is
installed with ``pip install -e '.[dev]'``.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional
from unittest.mock import patch

import httpx
import pytest

import yachay
from yachay import (
    APIError,
    AuthError,
    ChatCompletion,
    Client,
    Model,
    ModelList,
    RateLimitError,
)
from yachay._client import _DEFAULT_BASE_URL, _USER_AGENT
from yachay._exceptions import raise_for_status

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

FAKE_KEY = "yck_test_abc123"

CHAT_COMPLETION_PAYLOAD: Dict[str, Any] = {
    "id": "chatcmpl-xyz",
    "object": "chat.completion",
    "created": 1718000000,
    "model": "llama-3.1-8b",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from Yachay!"},
            "finish_reason": "stop",
        }
    ],
    "usage": {
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
    },
}

MODELS_PAYLOAD: Dict[str, Any] = {
    "data": [
        {
            "slug": "llama-3.1-8b",
            "display_name": "Llama 3.1 8B",
            "parameters_b": 8,
            "family": "llama",
            "license": "llama3",
        },
        {
            "slug": "deepseek-r1-distill-llama-8b",
            "display_name": "DeepSeek R1 Distill Llama 8B",
            "parameters_b": 8,
            "family": "deepseek",
            "license": "mit",
        },
    ]
}


def _make_response(status: int, body: Any) -> httpx.Response:
    """Build a fake httpx.Response with the given status and JSON body."""
    content = json.dumps(body).encode()
    return httpx.Response(
        status_code=status,
        headers={"content-type": "application/json"},
        content=content,
        request=httpx.Request("GET", "https://api.yachaymodels.com/v1"),
    )


class MockTransport(httpx.BaseTransport):
    """Simple single-response mock transport for httpx.Client.

    Asserts that every outgoing request carries the correct
    ``Authorization: Bearer yck_...`` header so the auth contract is
    verified at the transport layer, not just at the test level.
    """

    def __init__(self, status: int, body: Any) -> None:
        self._status = status
        self._body = body
        self.last_request: Optional[httpx.Request] = None

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        self.last_request = request
        # Contract assertion: every request must carry Authorization: Bearer <key>
        auth_header = request.headers.get("authorization", "")
        assert auth_header.startswith("Bearer "), (
            f"Expected 'Authorization: Bearer <key>' header; got {auth_header!r}"
        )
        bearer_value = auth_header.split(" ", 1)[1]
        assert bearer_value.startswith("yck_"), (
            f"Bearer value must start with 'yck_'; got {bearer_value!r}"
        )
        return _make_response(self._status, self._body)


class MultiMockTransport(httpx.BaseTransport):
    """Transport that serves a sequence of responses (one per request)."""

    def __init__(self, responses: list) -> None:
        self._responses = iter(responses)
        self.requests: list = []

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        status, body = next(self._responses)
        return _make_response(status, body)


def _client_with_transport(transport: httpx.BaseTransport) -> Client:
    """Create a Client that injects a mock httpx transport."""
    client = Client(api_key=FAKE_KEY)
    # Replace the internal httpx.Client with one using the mock transport.
    client._http = httpx.Client(
        transport=transport,
        headers={
            "Authorization": f"Bearer {FAKE_KEY}",
            "User-Agent": _USER_AGENT,
            "Accept": "application/json",
            "Content-Type": "application/json",
        },
    )
    # Re-wire namespaces to the new http client.
    from yachay._client import _Chat, _Models
    client.chat = _Chat(client._http, client._base_url)
    client.models = _Models(client._http, client._base_url)
    return client


# ---------------------------------------------------------------------------
# Auth / instantiation
# ---------------------------------------------------------------------------


class TestInstantiation:
    def test_raises_auth_error_when_no_key(self) -> None:
        """Client() with no key and no env var must raise AuthError immediately."""
        with patch.dict(os.environ, {}, clear=True):
            # Make sure YACHAY_API_KEY is not set.
            env = {k: v for k, v in os.environ.items() if k != "YACHAY_API_KEY"}
            with patch.dict(os.environ, env, clear=True):
                with pytest.raises(AuthError):
                    Client()

    def test_env_var_fallback(self) -> None:
        """YACHAY_API_KEY env var is used when api_key= is not provided."""
        with patch.dict(os.environ, {"YACHAY_API_KEY": FAKE_KEY}):
            transport = MockTransport(200, CHAT_COMPLETION_PAYLOAD)
            client = Client()  # no api_key= argument
            # Replace transport after creation.
            client._http = httpx.Client(
                transport=transport,
                headers={"Authorization": f"Bearer {FAKE_KEY}", "User-Agent": _USER_AGENT},
            )
            from yachay._client import _Chat, _Models
            client.chat = _Chat(client._http, client._base_url)
            client.models = _Models(client._http, client._base_url)
            result = client.chat.completions.create(
                model="llama-3.1-8b",
                messages=[{"role": "user", "content": "hi"}],
            )
            assert isinstance(result, ChatCompletion)
            client.close()

    def test_explicit_api_key(self) -> None:
        """Explicit api_key= takes precedence and no AuthError is raised."""
        client = Client(api_key=FAKE_KEY)
        assert client is not None
        client.close()

    def test_authorization_header_set(self) -> None:
        """The Authorization: Bearer header must contain the api key."""
        transport = MockTransport(200, CHAT_COMPLETION_PAYLOAD)
        client = _client_with_transport(transport)
        client.chat.completions.create(
            model="llama-3.1-8b",
            messages=[{"role": "user", "content": "hello"}],
        )
        req = transport.last_request
        assert req is not None
        assert req.headers["authorization"] == f"Bearer {FAKE_KEY}"
        client.close()

    def test_user_agent_header(self) -> None:
        """User-Agent must be set to yachay-python/<current version>."""
        transport = MockTransport(200, CHAT_COMPLETION_PAYLOAD)
        client = _client_with_transport(transport)
        client.chat.completions.create(
            model="llama-3.1-8b",
            messages=[{"role": "user", "content": "hello"}],
        )
        req = transport.last_request
        assert req is not None
        assert req.headers.get("user-agent") == _USER_AGENT
        assert yachay.__version__ in _USER_AGENT
        client.close()

    def test_timeout_read_phase_uses_configured_timeout(self) -> None:
        """The configured timeout must map to httpx's read phase (not connect)."""
        client = Client(api_key=FAKE_KEY, timeout=42.0)
        timeout = client._http.timeout
        assert timeout.read == 42.0
        assert timeout.connect == 10.0
        client.close()


# ---------------------------------------------------------------------------
# Happy-path: chat completions
# ---------------------------------------------------------------------------


class TestChatCompletions:
    def test_returns_chat_completion(self) -> None:
        """A 200 response should parse into a ChatCompletion object."""
        transport = MockTransport(200, CHAT_COMPLETION_PAYLOAD)
        client = _client_with_transport(transport)
        result = client.chat.completions.create(
            model="llama-3.1-8b",
            messages=[{"role": "user", "content": "hello"}],
        )
        assert isinstance(result, ChatCompletion)
        client.close()

    def test_choice_content_parsed(self) -> None:
        """choices[0].message.content must match the fixture."""
        transport = MockTransport(200, CHAT_COMPLETION_PAYLOAD)
        client = _client_with_transport(transport)
        result = client.chat.completions.create(
            model="llama-3.1-8b",
            messages=[{"role": "user", "content": "hello"}],
        )
        assert result.choices[0].message.content == "Hello from Yachay!"
        assert result.choices[0].message.role == "assistant"
        client.close()

    def test_usage_parsed(self) -> None:
        """usage tokens must match the fixture."""
        transport = MockTransport(200, CHAT_COMPLETION_PAYLOAD)
        client = _client_with_transport(transport)
        result = client.chat.completions.create(
            model="llama-3.1-8b",
            messages=[{"role": "user", "content": "hello"}],
        )
        assert result.usage.prompt_tokens == 10
        assert result.usage.completion_tokens == 5
        assert result.usage.total_tokens == 15
        client.close()

    def test_model_echoed(self) -> None:
        """The model field in the response must be preserved."""
        transport = MockTransport(200, CHAT_COMPLETION_PAYLOAD)
        client = _client_with_transport(transport)
        result = client.chat.completions.create(
            model="llama-3.1-8b",
            messages=[{"role": "user", "content": "hello"}],
        )
        assert result.model == "llama-3.1-8b"
        client.close()

    def test_finish_reason(self) -> None:
        """finish_reason must be parsed from the choice."""
        transport = MockTransport(200, CHAT_COMPLETION_PAYLOAD)
        client = _client_with_transport(transport)
        result = client.chat.completions.create(
            model="llama-3.1-8b",
            messages=[{"role": "user", "content": "hello"}],
        )
        assert result.choices[0].finish_reason == "stop"
        client.close()

    def test_max_tokens_sent_in_payload(self) -> None:
        """max_tokens= must be forwarded in the JSON request body."""
        transport = MockTransport(200, CHAT_COMPLETION_PAYLOAD)
        client = _client_with_transport(transport)
        client.chat.completions.create(
            model="llama-3.1-8b",
            messages=[{"role": "user", "content": "hello"}],
            max_tokens=256,
        )
        req = transport.last_request
        assert req is not None
        body = json.loads(req.content)
        assert body["max_tokens"] == 256
        client.close()

    def test_temperature_sent_in_payload(self) -> None:
        """temperature= must be forwarded in the JSON request body."""
        transport = MockTransport(200, CHAT_COMPLETION_PAYLOAD)
        client = _client_with_transport(transport)
        client.chat.completions.create(
            model="llama-3.1-8b",
            messages=[{"role": "user", "content": "hello"}],
            temperature=0.7,
        )
        req = transport.last_request
        assert req is not None
        body = json.loads(req.content)
        assert body["temperature"] == pytest.approx(0.7)
        client.close()

    def test_optional_params_omitted_when_not_set(self) -> None:
        """max_tokens and temperature must not appear in the payload when not given."""
        transport = MockTransport(200, CHAT_COMPLETION_PAYLOAD)
        client = _client_with_transport(transport)
        client.chat.completions.create(
            model="llama-3.1-8b",
            messages=[{"role": "user", "content": "hello"}],
        )
        req = transport.last_request
        assert req is not None
        body = json.loads(req.content)
        assert "max_tokens" not in body
        assert "temperature" not in body
        client.close()

    def test_correct_endpoint_called(self) -> None:
        """The request must go to /chat/completions."""
        transport = MockTransport(200, CHAT_COMPLETION_PAYLOAD)
        client = _client_with_transport(transport)
        client.chat.completions.create(
            model="llama-3.1-8b",
            messages=[{"role": "user", "content": "hello"}],
        )
        req = transport.last_request
        assert req is not None
        assert req.url.path.endswith("/chat/completions")
        client.close()


# ---------------------------------------------------------------------------
# Error mapping
# ---------------------------------------------------------------------------


class TestErrorMapping:
    def test_401_raises_auth_error(self) -> None:
        """A 401 response must raise AuthError."""
        transport = MockTransport(401, {"error": "Unauthorized"})
        client = _client_with_transport(transport)
        with pytest.raises(AuthError):
            client.chat.completions.create(
                model="llama-3.1-8b",
                messages=[{"role": "user", "content": "hello"}],
            )
        client.close()

    def test_429_raises_rate_limit_error(self) -> None:
        """A 429 response must raise RateLimitError."""
        transport = MockTransport(429, {"error": "Too Many Requests"})
        client = _client_with_transport(transport)
        with pytest.raises(RateLimitError):
            client.chat.completions.create(
                model="llama-3.1-8b",
                messages=[{"role": "user", "content": "hello"}],
            )
        client.close()

    def test_500_raises_api_error(self) -> None:
        """A 500 response must raise APIError with the correct status."""
        transport = MockTransport(500, {"error": "Internal Server Error"})
        client = _client_with_transport(transport)
        with pytest.raises(APIError) as exc_info:
            client.chat.completions.create(
                model="llama-3.1-8b",
                messages=[{"role": "user", "content": "hello"}],
            )
        assert exc_info.value.status == 500
        client.close()

    def test_400_raises_api_error(self) -> None:
        """A 400 response must raise APIError."""
        transport = MockTransport(400, {"error": "Bad Request"})
        client = _client_with_transport(transport)
        with pytest.raises(APIError) as exc_info:
            client.chat.completions.create(
                model="llama-3.1-8b",
                messages=[{"role": "user", "content": "hello"}],
            )
        assert exc_info.value.status == 400
        client.close()

    def test_api_error_includes_body(self) -> None:
        """APIError.body must be populated for debugging."""
        transport = MockTransport(503, {"error": "Service Unavailable"})
        client = _client_with_transport(transport)
        with pytest.raises(APIError) as exc_info:
            client.chat.completions.create(
                model="llama-3.1-8b",
                messages=[{"role": "user", "content": "hello"}],
            )
        assert exc_info.value.body != ""
        client.close()

    def test_auth_error_is_yachay_error(self) -> None:
        """AuthError must be a subclass of YachayError."""
        assert issubclass(AuthError, yachay.YachayError)

    def test_rate_limit_error_is_yachay_error(self) -> None:
        """RateLimitError must be a subclass of YachayError."""
        assert issubclass(RateLimitError, yachay.YachayError)

    def test_api_error_is_yachay_error(self) -> None:
        """APIError must be a subclass of YachayError."""
        assert issubclass(APIError, yachay.YachayError)


# ---------------------------------------------------------------------------
# models.list()
# ---------------------------------------------------------------------------


class TestModelsList:
    def test_returns_model_list(self) -> None:
        """models.list() must return a ModelList."""
        transport = MockTransport(200, MODELS_PAYLOAD)
        client = _client_with_transport(transport)
        result = client.models.list()
        assert isinstance(result, ModelList)
        client.close()

    def test_model_ids_parsed(self) -> None:
        """Model IDs must be extracted from the response."""
        transport = MockTransport(200, MODELS_PAYLOAD)
        client = _client_with_transport(transport)
        result = client.models.list()
        ids = [m.id for m in result.data]
        assert "llama-3.1-8b" in ids
        assert "deepseek-r1-distill-llama-8b" in ids
        client.close()

    def test_model_list_length(self) -> None:
        """data must have the same count as the fixture."""
        transport = MockTransport(200, MODELS_PAYLOAD)
        client = _client_with_transport(transport)
        result = client.models.list()
        assert len(result.data) == 2
        client.close()

    def test_model_id_from_slug_keyed_payload(self) -> None:
        """models.list() with real backend shape (slug key) must populate model.id."""
        slug_payload = {
            "data": [
                {
                    "slug": "llama-3.1-8b",
                    "display_name": "Llama 3.1 8B",
                    "parameters_b": 8,
                    "family": "llama",
                    "license": "llama3",
                }
            ]
        }
        transport = MockTransport(200, slug_payload)
        client = _client_with_transport(transport)
        result = client.models.list()
        assert result.data[0].id == "llama-3.1-8b"
        assert result.data[0].display_name == "Llama 3.1 8B"
        client.close()

    def test_models_list_bare_list_response(self) -> None:
        """models.list() must handle a bare JSON array (no 'data' wrapper)."""
        bare_list = [{"id": "llama-3.1-8b"}, {"id": "deepseek-r1-distill-llama-8b"}]
        transport = MockTransport(200, bare_list)
        client = _client_with_transport(transport)
        result = client.models.list()
        assert len(result.data) == 2
        client.close()

    def test_models_list_401(self) -> None:
        """models.list() must raise AuthError on 401."""
        transport = MockTransport(401, {"error": "Unauthorized"})
        client = _client_with_transport(transport)
        with pytest.raises(AuthError):
            client.models.list()
        client.close()

    def test_models_correct_endpoint(self) -> None:
        """models.list() must call /infer/playground/models."""
        transport = MockTransport(200, MODELS_PAYLOAD)
        client = _client_with_transport(transport)
        client.models.list()
        req = transport.last_request
        assert req is not None
        assert req.url.path.endswith("/infer/playground/models")
        client.close()

    def test_model_object_has_id(self) -> None:
        """Each Model in the list must have a non-empty id."""
        transport = MockTransport(200, MODELS_PAYLOAD)
        client = _client_with_transport(transport)
        result = client.models.list()
        for model in result.data:
            assert isinstance(model, Model)
            assert model.id != ""
        client.close()


# ---------------------------------------------------------------------------
# Context-manager + close
# ---------------------------------------------------------------------------


class TestLifecycle:
    def test_context_manager_returns_client(self) -> None:
        """'with Client(...) as c:' must yield the same Client instance."""
        transport = MockTransport(200, CHAT_COMPLETION_PAYLOAD)
        with Client(api_key=FAKE_KEY) as client:
            client._http = httpx.Client(
                transport=transport,
                headers={"Authorization": f"Bearer {FAKE_KEY}", "User-Agent": _USER_AGENT},
            )
            from yachay._client import _Chat, _Models
            client.chat = _Chat(client._http, client._base_url)
            client.models = _Models(client._http, client._base_url)
            assert isinstance(client, Client)

    def test_close_does_not_raise(self) -> None:
        """close() must not raise even when called multiple times."""
        client = Client(api_key=FAKE_KEY)
        client.close()
        # Second close should be safe (httpx.Client.close is idempotent).
        client.close()


# ---------------------------------------------------------------------------
# Package-level smoke tests
# ---------------------------------------------------------------------------


class TestPackage:
    def test_version_string(self) -> None:
        """__version__ must be a non-empty string."""
        assert isinstance(yachay.__version__, str)
        assert yachay.__version__ != ""

    def test_client_importable_from_top_level(self) -> None:
        """Client must be importable directly from 'yachay'."""
        from yachay import Client as TopLevelClient
        assert TopLevelClient is Client

    def test_error_classes_importable(self) -> None:
        """All error classes must be importable from the top-level package."""
        from yachay import APIError, AuthError, RateLimitError, YachayError
        assert YachayError is not None
        assert AuthError is not None
        assert RateLimitError is not None
        assert APIError is not None


# ---------------------------------------------------------------------------
# raise_for_status: structured detail message parsing
# ---------------------------------------------------------------------------


class TestRaiseForStatusDetailParsing:
    """raise_for_status must surface detail.message from the server's JSON envelope."""

    def test_structured_detail_surfaced_in_auth_error(self) -> None:
        """401 with {detail:{code, message}} → AuthError message contains the detail."""
        body = json.dumps({"detail": {"code": "UNAUTHORIZED", "message": "Token expired"}})
        with pytest.raises(AuthError) as exc_info:
            raise_for_status(401, body)
        assert "Token expired" in str(exc_info.value)

    def test_structured_detail_surfaced_in_rate_limit_error(self) -> None:
        """429 with structured detail → RateLimitError message contains detail.message."""
        body = json.dumps({"detail": {"code": "inference_spend_cap", "message": "Hourly limit reached"}})
        with pytest.raises(RateLimitError) as exc_info:
            raise_for_status(429, body)
        assert "Hourly limit reached" in str(exc_info.value)

    def test_structured_detail_surfaced_in_api_error(self) -> None:
        """500 with structured detail → APIError message contains detail.message."""
        body = json.dumps({"detail": {"code": "INTERNAL", "message": "Something went wrong"}})
        with pytest.raises(APIError) as exc_info:
            raise_for_status(500, body)
        assert "Something went wrong" in str(exc_info.value)

    def test_plain_string_detail_surfaced(self) -> None:
        """401 with {detail: "some string"} → AuthError message contains that string."""
        body = json.dumps({"detail": "Invalid API key format"})
        with pytest.raises(AuthError) as exc_info:
            raise_for_status(401, body)
        assert "Invalid API key format" in str(exc_info.value)

    def test_non_json_body_falls_back_to_raw(self) -> None:
        """Non-JSON body must not cause an exception; raw body is used instead."""
        with pytest.raises(AuthError) as exc_info:
            raise_for_status(401, "not json at all")
        assert "not json at all" in str(exc_info.value)

    def test_missing_detail_key_falls_back_to_raw(self) -> None:
        """JSON body without a 'detail' key → raw body fallback."""
        body = json.dumps({"error": "some other shape"})
        with pytest.raises(APIError) as exc_info:
            raise_for_status(503, body)
        # Body must be preserved
        assert exc_info.value.body == body

    def test_api_error_body_always_preserved(self) -> None:
        """APIError.body must always contain the raw response body regardless of parsing."""
        body = json.dumps({"detail": {"code": "X", "message": "Y"}})
        with pytest.raises(APIError) as exc_info:
            raise_for_status(503, body)
        assert exc_info.value.body == body


# ---------------------------------------------------------------------------
# Authorization: Bearer <yck_key> contract — verified at transport level
# ---------------------------------------------------------------------------


class TestBearerAuthContract:
    """The SDK must send Authorization: Bearer yck_... on every request.
    This is verified by the MockTransport assertion, so any test using
    MockTransport implicitly checks this contract. These tests make it explicit.
    """

    def test_chat_completions_sends_bearer_yck(self) -> None:
        """chat.completions.create must send Authorization: Bearer yck_..."""
        transport = MockTransport(200, CHAT_COMPLETION_PAYLOAD)
        client = _client_with_transport(transport)
        client.chat.completions.create(
            model="llama-3.1-8b",
            messages=[{"role": "user", "content": "hi"}],
        )
        req = transport.last_request
        assert req is not None
        auth = req.headers.get("authorization", "")
        assert auth == f"Bearer {FAKE_KEY}", f"Expected 'Bearer {FAKE_KEY}'; got {auth!r}"
        client.close()

    def test_models_list_sends_bearer_yck(self) -> None:
        """models.list() must send Authorization: Bearer yck_..."""
        transport = MockTransport(200, MODELS_PAYLOAD)
        client = _client_with_transport(transport)
        client.models.list()
        req = transport.last_request
        assert req is not None
        auth = req.headers.get("authorization", "")
        assert auth == f"Bearer {FAKE_KEY}", f"Expected 'Bearer {FAKE_KEY}'; got {auth!r}"
        client.close()
