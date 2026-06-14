"""
Tests for yachay.cli.api.CLIApiClient — typed methods + error handling.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import httpx
import pytest

from yachay._exceptions import APIError, AuthError, RateLimitError
from yachay.cli.api import (
    CLIApiClient,
    _USER_AGENT,
    _parse_error_envelope,
    _raise_for_response,
)

FAKE_AUTH = "Bearer yck_test_abc123"
BASE_URL = "https://api.yachaymodels.com/v1"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_response(status: int, body: Any, headers: dict = None) -> httpx.Response:
    content = json.dumps(body).encode()
    hdrs = {"content-type": "application/json"}
    if headers:
        hdrs.update(headers)
    return httpx.Response(
        status_code=status,
        headers=hdrs,
        content=content,
        request=httpx.Request("GET", BASE_URL),
    )


class _MockTransport(httpx.BaseTransport):
    """Single-response mock transport."""

    def __init__(self, status: int, body: Any, headers: dict = None) -> None:
        self._status = status
        self._body = body
        self._headers = headers or {}
        self.last_request: Optional[httpx.Request] = None

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        self.last_request = request
        return _make_response(self._status, self._body, self._headers)


class _MultiMockTransport(httpx.BaseTransport):
    def __init__(self, responses: list) -> None:
        self._iter = iter(responses)
        self.requests: list = []

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        status, body = next(self._iter)
        return _make_response(status, body)


def _client(transport: httpx.BaseTransport) -> CLIApiClient:
    c = CLIApiClient(auth_header=FAKE_AUTH, api_url=BASE_URL)
    c._http = httpx.Client(
        transport=transport,
        headers={
            "Authorization": FAKE_AUTH,
            "User-Agent": _USER_AGENT,
            "Accept": "application/json",
            "Content-Type": "application/json",
        },
    )
    return c


# ---------------------------------------------------------------------------
# Error envelope parsing
# ---------------------------------------------------------------------------

class TestParseErrorEnvelope:
    def test_error_dict_envelope(self) -> None:
        body = json.dumps({"error": {"code": "X", "message": "bad thing", "request_id": "req1"}})
        msg, rid = _parse_error_envelope(body)
        assert msg == "bad thing"
        assert rid == "req1"

    def test_detail_dict_envelope(self) -> None:
        body = json.dumps({"detail": {"message": "detail msg", "request_id": "r2"}})
        msg, rid = _parse_error_envelope(body)
        assert msg == "detail msg"

    def test_detail_string_envelope(self) -> None:
        body = json.dumps({"detail": "plain detail"})
        msg, rid = _parse_error_envelope(body)
        assert msg == "plain detail"

    def test_non_json_returns_none_pair(self) -> None:
        msg, rid = _parse_error_envelope("not json")
        assert msg is None
        assert rid is None

    def test_empty_error_returns_none_pair(self) -> None:
        body = json.dumps({"other": "data"})
        msg, rid = _parse_error_envelope(body)
        assert msg is None


# ---------------------------------------------------------------------------
# _raise_for_response
# ---------------------------------------------------------------------------

class TestRaiseForResponse:
    def test_200_does_not_raise(self) -> None:
        r = _make_response(200, {"ok": True})
        _raise_for_response(r)  # no exception

    def test_401_raises_auth_error(self) -> None:
        r = _make_response(401, {"error": {"message": "Unauthorized"}})
        with pytest.raises(AuthError):
            _raise_for_response(r)

    def test_429_raises_rate_limit_error(self) -> None:
        r = _make_response(429, {"error": {"message": "Too many"}})
        with pytest.raises(RateLimitError):
            _raise_for_response(r)

    def test_429_includes_retry_after(self) -> None:
        r = _make_response(429, {}, headers={"Retry-After": "30"})
        with pytest.raises(RateLimitError, match="30"):
            _raise_for_response(r)

    def test_500_raises_api_error(self) -> None:
        r = _make_response(500, {"error": {"message": "Internal error"}})
        with pytest.raises(APIError) as ei:
            _raise_for_response(r)
        assert ei.value.status == 500

    def test_request_id_in_error_message(self) -> None:
        body = {"error": {"message": "fail", "request_id": "req-abc"}}
        r = _make_response(400, body)
        with pytest.raises(APIError, match="req-abc"):
            _raise_for_response(r)


# ---------------------------------------------------------------------------
# models_list
# ---------------------------------------------------------------------------

MODELS_PAYLOAD = {"data": [{"id": "llama-3.1-8b"}, {"id": "phi-4-mini"}]}


class TestModelsListMethod:
    def test_returns_list(self) -> None:
        t = _MockTransport(200, MODELS_PAYLOAD)
        c = _client(t)
        result = c.models_list()
        assert isinstance(result, list)
        assert len(result) == 2
        c.close()

    def test_correct_endpoint(self) -> None:
        t = _MockTransport(200, MODELS_PAYLOAD)
        c = _client(t)
        c.models_list()
        assert t.last_request.url.path.endswith("/models")
        c.close()

    def test_bare_list_response(self) -> None:
        t = _MockTransport(200, [{"id": "a"}, {"id": "b"}])
        c = _client(t)
        result = c.models_list()
        assert len(result) == 2
        c.close()

    def test_401_raises_auth_error(self) -> None:
        t = _MockTransport(401, {"error": {"message": "Unauthorized"}})
        c = _client(t)
        with pytest.raises(AuthError):
            c.models_list()
        c.close()


# ---------------------------------------------------------------------------
# list_jobs
# ---------------------------------------------------------------------------

JOBS_PAYLOAD = {
    "jobs": [
        {"job_id": "j1", "status": "completed", "model_slug": "llama-3.1-8b"},
        {"job_id": "j2", "status": "queued", "model_slug": "phi-4-mini"},
    ],
    "next_cursor": None,
}


class TestListJobs:
    def test_returns_dict(self) -> None:
        t = _MockTransport(200, JOBS_PAYLOAD)
        c = _client(t)
        result = c.list_jobs()
        assert "jobs" in result
        c.close()

    def test_status_filter_sent(self) -> None:
        t = _MockTransport(200, JOBS_PAYLOAD)
        c = _client(t)
        c.list_jobs(status="completed")
        assert "status=completed" in str(t.last_request.url)
        c.close()

    def test_limit_sent(self) -> None:
        t = _MockTransport(200, JOBS_PAYLOAD)
        c = _client(t)
        c.list_jobs(limit=5)
        assert "limit=5" in str(t.last_request.url)
        c.close()

    def test_cursor_sent(self) -> None:
        t = _MockTransport(200, JOBS_PAYLOAD)
        c = _client(t)
        c.list_jobs(cursor="next_page_token")
        assert "cursor=next_page_token" in str(t.last_request.url)
        c.close()


# ---------------------------------------------------------------------------
# get_job
# ---------------------------------------------------------------------------

JOB_PAYLOAD = {
    "job_id": "j1",
    "status": "running",
    "model_slug": "llama-3.1-8b",
    "progress_pct": 42.0,
}


class TestGetJob:
    def test_returns_dict(self) -> None:
        t = _MockTransport(200, JOB_PAYLOAD)
        c = _client(t)
        result = c.get_job("j1")
        assert result["job_id"] == "j1"
        c.close()

    def test_correct_endpoint(self) -> None:
        t = _MockTransport(200, JOB_PAYLOAD)
        c = _client(t)
        c.get_job("j1")
        assert t.last_request.url.path.endswith("/jobs/j1")
        c.close()


# ---------------------------------------------------------------------------
# submit_job
# ---------------------------------------------------------------------------

SUBMIT_RESPONSE = {
    "job_id": "job_new",
    "upload_url": "https://storage.googleapis.com/bucket/dataset?sig=abc",
    "upload_expires_at": "2026-06-15T00:00:00Z",
}


class TestSubmitJob:
    def test_returns_dict(self) -> None:
        t = _MockTransport(200, SUBMIT_RESPONSE)
        c = _client(t)
        result = c.submit_job({"model_slug": "llama-3.1-8b", "agreed_max_usd": 5.0})
        assert result["job_id"] == "job_new"
        c.close()

    def test_sends_json_body(self) -> None:
        t = _MockTransport(200, SUBMIT_RESPONSE)
        c = _client(t)
        payload = {"model_slug": "llama-3.1-8b", "agreed_max_usd": 5.0}
        c.submit_job(payload)
        req_body = json.loads(t.last_request.content)
        assert req_body["model_slug"] == "llama-3.1-8b"
        c.close()

    def test_idempotency_key_sent(self) -> None:
        t = _MockTransport(200, SUBMIT_RESPONSE)
        c = _client(t)
        c.submit_job({}, idempotency_key="idem-key-123")
        assert t.last_request.headers.get("Idempotency-Key") == "idem-key-123"
        c.close()

    def test_400_raises_api_error(self) -> None:
        t = _MockTransport(400, {"error": {"message": "bad request"}})
        c = _client(t)
        with pytest.raises(APIError):
            c.submit_job({})
        c.close()


# ---------------------------------------------------------------------------
# download_job
# ---------------------------------------------------------------------------

DOWNLOAD_RESPONSE = {
    "adapter_url": "https://storage.googleapis.com/adapter",
    "readme_url": "https://storage.googleapis.com/readme",
    "license_url": "https://storage.googleapis.com/license",
}


class TestDownloadJob:
    def test_returns_dict(self) -> None:
        t = _MockTransport(200, DOWNLOAD_RESPONSE)
        c = _client(t)
        result = c.download_job("j1")
        assert "adapter_url" in result
        c.close()

    def test_correct_endpoint(self) -> None:
        t = _MockTransport(200, DOWNLOAD_RESPONSE)
        c = _client(t)
        c.download_job("j1")
        assert t.last_request.url.path.endswith("/jobs/j1/download")
        c.close()


# ---------------------------------------------------------------------------
# upload_dataset (direct GCS PUT)
# ---------------------------------------------------------------------------

class TestUploadDataset:
    def test_gcs_put_no_auth_header(self, tmp_path) -> None:
        """The GCS PUT must NOT include the API auth header.

        We verify this by inspecting what headers the CLIApiClient passes to
        the inner httpx.Client.put() call — the GCS client is constructed
        without any Authorization header by design.
        """
        dataset = tmp_path / "train.jsonl"
        content = b'{"prompt":"x","completion":"y"}\n'
        dataset.write_bytes(content)

        captured = {}

        import unittest.mock

        # Stub the gcs_client that's created inside upload_dataset
        fake_put_resp = httpx.Response(
            200,
            content=b"",
            request=httpx.Request("PUT", "https://storage.googleapis.com/test"),
        )
        mock_gcs_client = unittest.mock.MagicMock()
        mock_gcs_client.__enter__ = unittest.mock.MagicMock(return_value=mock_gcs_client)
        mock_gcs_client.__exit__ = unittest.mock.MagicMock(return_value=False)

        def _capture_put(url, content=None, headers=None, **kw):
            captured["headers"] = headers or {}
            return fake_put_resp

        mock_gcs_client.put.side_effect = _capture_put

        with unittest.mock.patch("yachay.cli.api.httpx.Client", return_value=mock_gcs_client):
            c = CLIApiClient(auth_header=FAKE_AUTH, api_url=BASE_URL)
            # Bypass the main http client creation (it also calls httpx.Client)
            # by directly calling upload_dataset after construction
            c.upload_dataset("https://storage.googleapis.com/bucket/object?sig=x", dataset)
            c.close()

        # The headers dict passed to gcs_client.put must not have Authorization
        assert "authorization" not in {k.lower(): v for k, v in captured["headers"].items()}

    def test_gcs_put_sends_file_bytes(self, tmp_path) -> None:
        """The GCS PUT must stream the file contents (not load all bytes into memory)."""
        dataset = tmp_path / "train.jsonl"
        content = b'{"prompt":"hi","completion":"hello"}\n'
        dataset.write_bytes(content)

        received_body = {}

        import unittest.mock

        fake_put_resp = httpx.Response(
            200,
            content=b"",
            request=httpx.Request("PUT", "https://storage.googleapis.com/test"),
        )
        mock_gcs_client = unittest.mock.MagicMock()
        mock_gcs_client.__enter__ = unittest.mock.MagicMock(return_value=mock_gcs_client)
        mock_gcs_client.__exit__ = unittest.mock.MagicMock(return_value=False)

        def _capture_put(url, content=None, headers=None, **kw):
            # Read the stream while the file is still open; store the bytes read
            received_body["is_file_like"] = hasattr(content, "read")
            received_body["bytes"] = content.read() if hasattr(content, "read") else content
            return fake_put_resp

        mock_gcs_client.put.side_effect = _capture_put

        with unittest.mock.patch("yachay.cli.api.httpx.Client", return_value=mock_gcs_client):
            c = CLIApiClient(auth_header=FAKE_AUTH, api_url=BASE_URL)
            c.upload_dataset("https://storage.googleapis.com/bucket/obj?sig=x", dataset)
            c.close()

        # The body must have been a file-like object (streaming), not raw bytes
        assert received_body.get("is_file_like") is True, (
            "upload_dataset must pass a file object (not bytes) to stream large datasets"
        )
        assert received_body["bytes"] == content


# ---------------------------------------------------------------------------
# billing_summary
# ---------------------------------------------------------------------------

BILLING_PAYLOAD = {
    "plan": "pro",
    "total_spent_usd": 12.345,
    "credits_remaining_usd": 87.655,
}


class TestBillingSummary:
    def test_returns_dict(self) -> None:
        t = _MockTransport(200, BILLING_PAYLOAD)
        c = _client(t)
        result = c.billing_summary()
        assert result["plan"] == "pro"
        c.close()

    def test_correct_endpoint(self) -> None:
        t = _MockTransport(200, BILLING_PAYLOAD)
        c = _client(t)
        c.billing_summary()
        assert t.last_request.url.path.endswith("/billing/summary")
        c.close()


# ---------------------------------------------------------------------------
# chat_completion
# ---------------------------------------------------------------------------

CHAT_RESPONSE = {
    "id": "chatcmpl-1",
    "choices": [
        {"index": 0, "message": {"role": "assistant", "content": "Hi!"}, "finish_reason": "stop"}
    ],
    "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
}


class TestChatCompletion:
    def test_returns_dict(self) -> None:
        t = _MockTransport(200, CHAT_RESPONSE)
        c = _client(t)
        result = c.chat_completion(
            "llama-3.1-8b", [{"role": "user", "content": "hi"}]
        )
        assert result["choices"][0]["message"]["content"] == "Hi!"
        c.close()

    def test_stream_false_in_body(self) -> None:
        t = _MockTransport(200, CHAT_RESPONSE)
        c = _client(t)
        c.chat_completion("llama-3.1-8b", [{"role": "user", "content": "hi"}])
        body = json.loads(t.last_request.content)
        assert body["stream"] is False
        c.close()

    def test_max_tokens_forwarded(self) -> None:
        t = _MockTransport(200, CHAT_RESPONSE)
        c = _client(t)
        c.chat_completion("llama-3.1-8b", [], max_tokens=512)
        body = json.loads(t.last_request.content)
        assert body["max_tokens"] == 512
        c.close()

    def test_temperature_forwarded(self) -> None:
        t = _MockTransport(200, CHAT_RESPONSE)
        c = _client(t)
        c.chat_completion("llama-3.1-8b", [], temperature=0.7)
        body = json.loads(t.last_request.content)
        assert abs(body["temperature"] - 0.7) < 1e-9
        c.close()

    def test_correct_endpoint(self) -> None:
        t = _MockTransport(200, CHAT_RESPONSE)
        c = _client(t)
        c.chat_completion("llama-3.1-8b", [])
        assert t.last_request.url.path.endswith("/chat/completions")
        c.close()


# ---------------------------------------------------------------------------
# account_update_prefs — goes through _send (401-refresh path)
# ---------------------------------------------------------------------------

class TestAccountUpdatePrefs:
    def test_update_prefs_uses_patch_method(self) -> None:
        """account_update_prefs must use _patch (routes through _send)."""
        import unittest.mock

        t = _MockTransport(200, {"notification_prefs": {"job_completion_email": True}})
        c = _client(t)

        with unittest.mock.patch.object(c, "_patch", wraps=c._patch) as spy:
            result = c.account_update_prefs({"job_completion_email": True})
            spy.assert_called_once()
            call_url = spy.call_args[0][0]
            assert call_url.endswith("/me/preferences")

        assert result["notification_prefs"]["job_completion_email"] is True
        c.close()

    def test_update_prefs_sends_json_body(self) -> None:
        """account_update_prefs must wrap the prefs dict in notification_prefs key."""
        t = _MockTransport(200, {"notification_prefs": {"weekly_billing_email": False}})
        c = _client(t)
        c.account_update_prefs({"weekly_billing_email": False})
        body = json.loads(t.last_request.content)
        assert "notification_prefs" in body
        assert body["notification_prefs"]["weekly_billing_email"] is False
        c.close()

    def test_update_prefs_401_refresh_path(self) -> None:
        """account_update_prefs must go through _send, enabling 401 refresh for firebase sessions."""
        import unittest.mock

        call_log = []

        class _FakeHttp:
            def __init__(self):
                self.headers = {"Authorization": "Bearer old_token"}

            def patch(self, url, **kwargs):
                token = self.headers.get("Authorization", "")
                call_log.append(("patch", token))
                if "old_token" in token:
                    resp = unittest.mock.MagicMock()
                    resp.status_code = 401
                    resp.text = '{"error": "token expired"}'
                    resp.headers = {}
                    return resp
                resp = unittest.mock.MagicMock()
                resp.status_code = 200
                resp.json.return_value = {"notification_prefs": {}}
                resp.text = '{}'
                resp.headers = {}
                return resp

        client = CLIApiClient.__new__(CLIApiClient)
        client._base = "https://api.yachaymodels.com/v1"
        client._auth = "Bearer old_token"
        client._auth_mode = "firebase"
        client._http = _FakeHttp()

        with unittest.mock.patch("yachay.cli.api.get_stored_identity", return_value={
            "uid": "uid1", "email": "t@t.com"
        }):
            with unittest.mock.patch("yachay.cli.api._get_refresh_token", return_value="rt_abc"):
                with unittest.mock.patch("yachay.cli.api.refresh_and_retry_auth", return_value="new_token"):
                    client.account_update_prefs({"job_completion_email": True})

        # Must have been called twice: once with old (401), once with refreshed token
        assert len(call_log) == 2, (
            f"Expected 2 PATCH calls (initial + retry after 401 refresh), got {len(call_log)}"
        )
        assert "old_token" in call_log[0][1]
        assert "new_token" in call_log[1][1]
