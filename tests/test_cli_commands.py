"""
Tests for CLI commands via typer.testing.CliRunner.

All tests mock the HTTP transport and auth resolution — no real network calls.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Optional
from unittest.mock import MagicMock, patch

import httpx
import pytest
from typer.testing import CliRunner

from yachay.cli.__main__ import app
from yachay.cli.auth import SessionExpiredError
from yachay._exceptions import APIError, AuthError, RateLimitError

runner = CliRunner()

FAKE_AUTH = "Bearer yck_test_abc"
BASE_URL = "https://api.yachaymodels.com/v1"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_response(status: int, body: Any) -> httpx.Response:
    content = json.dumps(body).encode()
    return httpx.Response(
        status_code=status,
        headers={"content-type": "application/json"},
        content=content,
        request=httpx.Request("GET", BASE_URL),
    )


class _MockTransport(httpx.BaseTransport):
    def __init__(self, status: int, body: Any) -> None:
        self._status = status
        self._body = body
        self.last_request: Optional[httpx.Request] = None

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        self.last_request = request
        return _make_response(self._status, self._body)


def _patch_auth(api_key: str = "yck_test_abc"):
    """Context manager that patches resolve_auth to return an api-key auth."""
    return patch(
        "yachay.cli.__main__.resolve_auth",
        return_value=(f"Bearer {api_key}", "api-key"),
    )


def _patch_client_method(method_name: str, return_value: Any):
    """Patch a CLIApiClient instance method.

    If return_value is a MagicMock with a side_effect, the side_effect is
    used directly (so exceptions are raised). Otherwise, the value is returned.
    """
    from yachay.cli.api import CLIApiClient
    if isinstance(return_value, MagicMock) and return_value.side_effect is not None:
        # Wrap in a lambda so calling the method raises the side_effect
        exc = return_value.side_effect
        def _raiser(self, *a, **kw):
            raise exc
        return patch.object(CLIApiClient, method_name, _raiser)
    return patch.object(CLIApiClient, method_name, return_value=return_value)


# ---------------------------------------------------------------------------
# --version
# ---------------------------------------------------------------------------

class TestVersion:
    def test_version_flag(self) -> None:
        import yachay as _pkg
        result = runner.invoke(app, ["--version"])
        assert result.exit_code == 0
        assert _pkg.__version__ in result.output

    def test_version_short_flag(self) -> None:
        import yachay as _pkg
        result = runner.invoke(app, ["-V"])
        assert result.exit_code == 0
        assert _pkg.__version__ in result.output

    def test_version_subcommand(self) -> None:
        """yachay version prints something version-like and exits 0."""
        result = runner.invoke(app, ["version"])
        assert result.exit_code == 0
        # Should contain at least one digit-dot-digit version pattern
        import re
        assert re.search(r"\d+\.\d+", result.output), (
            f"Expected version number in output, got: {result.output!r}"
        )

    def test_version_subcommand_contains_yachay(self) -> None:
        result = runner.invoke(app, ["version"])
        assert result.exit_code == 0
        assert "yachay" in result.output.lower()


# ---------------------------------------------------------------------------
# YACHAY_API_BASE env var + --api-url flag override
# ---------------------------------------------------------------------------

class TestApiBaseOverride:
    def test_yachay_api_base_env_changes_url(self) -> None:
        """YACHAY_API_BASE env var causes the client to hit the overridden URL."""
        staging_base = "https://staging-api.yachaymodels.com/v1"
        captured = {}

        from yachay.cli.api import CLIApiClient

        def _mock_models_list(self):
            captured["base"] = self._base
            return MODELS_PAYLOAD

        with patch.dict(os.environ, {"YACHAY_API_BASE": staging_base}):
            with _patch_auth():
                with patch.object(CLIApiClient, "models_list", _mock_models_list):
                    result = runner.invoke(app, ["models", "list"])

        assert result.exit_code == 0
        assert captured.get("base") == staging_base

    def test_yachay_api_base_trailing_slash_normalized(self) -> None:
        """A trailing slash in YACHAY_API_BASE is stripped before use."""
        staging_base = "https://staging-api.yachaymodels.com/v1/"
        captured = {}

        from yachay.cli.api import CLIApiClient

        def _mock_models_list(self):
            captured["base"] = self._base
            return MODELS_PAYLOAD

        with patch.dict(os.environ, {"YACHAY_API_BASE": staging_base}):
            with _patch_auth():
                with patch.object(CLIApiClient, "models_list", _mock_models_list):
                    result = runner.invoke(app, ["models", "list"])

        assert result.exit_code == 0
        assert not captured.get("base", "").endswith("/"), (
            f"Trailing slash not stripped: {captured.get('base')!r}"
        )

    def test_absent_env_var_uses_production_default(self) -> None:
        """When YACHAY_API_BASE is not set, the production URL is used."""
        captured = {}

        from yachay.cli.api import CLIApiClient

        def _mock_models_list(self):
            captured["base"] = self._base
            return MODELS_PAYLOAD

        env_without_base = {k: v for k, v in os.environ.items() if k != "YACHAY_API_BASE"}
        with patch.dict(os.environ, env_without_base, clear=True):
            with _patch_auth():
                with patch.object(CLIApiClient, "models_list", _mock_models_list):
                    result = runner.invoke(app, ["models", "list"])

        assert result.exit_code == 0
        assert captured.get("base") == "https://api.yachaymodels.com/v1"

    def test_flag_overrides_env_var(self) -> None:
        """--api-url flag takes precedence over YACHAY_API_BASE env var."""
        flag_base = "https://flag-api.yachaymodels.com/v1"
        env_base = "https://env-api.yachaymodels.com/v1"
        captured = {}

        from yachay.cli.api import CLIApiClient

        def _mock_models_list(self):
            captured["base"] = self._base
            return MODELS_PAYLOAD

        with patch.dict(os.environ, {"YACHAY_API_BASE": env_base}):
            with _patch_auth():
                with patch.object(CLIApiClient, "models_list", _mock_models_list):
                    result = runner.invoke(
                        app,
                        ["--api-url", flag_base, "models", "list"],
                    )

        assert result.exit_code == 0
        assert captured.get("base") == flag_base

    def test_auth_endpoints_unaffected_by_env_var(self) -> None:
        """YACHAY_API_BASE must not change the auth/federation URLs (securetoken, condorbox.ai)."""
        from yachay.cli.auth import _SECURETOKEN_URL, CONDORBOX_WEB_API_KEY
        from yachay.cli.commands.auth_cmds import _CONDORBOX_AUTH_URL, _GLOBAL_LOGOUT_URL

        staging_base = "https://staging-api.yachaymodels.com/v1"
        with patch.dict(os.environ, {"YACHAY_API_BASE": staging_base}):
            # Auth URLs are hardcoded constants — they must remain pointing at condorbox.ai
            assert "condorbox.ai" in _CONDORBOX_AUTH_URL or "cloudfunctions.net" in _GLOBAL_LOGOUT_URL
            assert "securetoken.googleapis.com" in _SECURETOKEN_URL
            assert staging_base not in _SECURETOKEN_URL
            assert staging_base not in _CONDORBOX_AUTH_URL
            assert staging_base not in _GLOBAL_LOGOUT_URL


# ---------------------------------------------------------------------------
# --help
# ---------------------------------------------------------------------------

class TestHelp:
    def test_root_help(self) -> None:
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        assert "yachay" in result.output.lower()

    def test_jobs_help(self) -> None:
        result = runner.invoke(app, ["jobs", "--help"])
        assert result.exit_code == 0

    def test_models_help(self) -> None:
        result = runner.invoke(app, ["models", "--help"])
        assert result.exit_code == 0

    def test_auth_help(self) -> None:
        result = runner.invoke(app, ["auth", "--help"])
        assert result.exit_code == 0


# ---------------------------------------------------------------------------
# models list
# ---------------------------------------------------------------------------

MODELS_PAYLOAD = [{"id": "llama-3.1-8b"}, {"id": "phi-4-mini"}]


class TestModelsListCmd:
    def test_models_list_table(self) -> None:
        with _patch_auth():
            with _patch_client_method("models_list", MODELS_PAYLOAD):
                result = runner.invoke(app, ["models", "list"])
        assert result.exit_code == 0
        assert "llama-3.1-8b" in result.output

    def test_models_list_json(self) -> None:
        with _patch_auth():
            with _patch_client_method("models_list", MODELS_PAYLOAD):
                result = runner.invoke(app, ["--json", "models", "list"])
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert isinstance(data, list)
        assert data[0]["id"] == "llama-3.1-8b"

    def test_models_list_auth_error_exit_1(self) -> None:
        with _patch_auth():
            with _patch_client_method(
                "models_list", MagicMock(side_effect=AuthError("bad key"))
            ):
                result = runner.invoke(app, ["models", "list"])
        assert result.exit_code == 1

    def test_models_list_api_error_exit_1(self) -> None:
        with _patch_auth():
            with _patch_client_method(
                "models_list",
                MagicMock(side_effect=APIError(500, "body", "server error")),
            ):
                result = runner.invoke(app, ["models", "list"])
        assert result.exit_code == 1

    def test_models_list_no_auth_still_succeeds(self) -> None:
        """F3: GET /v1/models is public — missing credentials must NOT block the call.

        When resolve_auth raises (no stored session, no YACHAY_API_KEY), the
        models-list handler must fall through to an anonymous CLIApiClient and
        return exit code 0 with catalog rows rendered.
        """
        rich_models = [
            {
                "slug": "llama-3.1-8b",
                "display_name": "Llama 3.1 8B",
                "parameters_b": 8,
                "typical_tune_cost_usd": 3.50,
            }
        ]
        from yachay.cli.api import CLIApiClient

        def _mock_models_list(self):
            return rich_models

        with patch(
            "yachay.cli.__main__.resolve_auth",
            side_effect=RuntimeError("Not authenticated. Run `yachay login` or set YACHAY_API_KEY."),
        ):
            with patch.object(CLIApiClient, "models_list", _mock_models_list):
                result = runner.invoke(app, ["models", "list"])

        assert result.exit_code == 0, (
            f"Expected exit 0 for public endpoint with no credentials, got {result.exit_code}.\n"
            f"Output: {result.output!r}"
        )
        assert "llama-3.1-8b" in result.output, (
            "Expected model slug in rendered table output"
        )
        # Must NOT print the "Not authenticated" error to the user
        assert "Not authenticated" not in result.output

    def test_models_list_no_auth_json_output(self) -> None:
        """F3: --json output also works anonymously."""
        rich_models = [
            {
                "slug": "phi-4-mini",
                "display_name": "Phi 4 Mini",
                "parameters_b": 3.8,
                "typical_tune_cost_usd": 1.00,
            }
        ]
        from yachay.cli.api import CLIApiClient

        def _mock_models_list(self):
            return rich_models

        with patch(
            "yachay.cli.__main__.resolve_auth",
            side_effect=RuntimeError("Not authenticated. Run `yachay login` or set YACHAY_API_KEY."),
        ):
            with patch.object(CLIApiClient, "models_list", _mock_models_list):
                result = runner.invoke(app, ["--json", "models", "list"])

        assert result.exit_code == 0, (
            f"Expected exit 0 for public endpoint with no credentials (--json), got {result.exit_code}.\n"
            f"Output: {result.output!r}"
        )
        data = json.loads(result.output.strip())
        assert isinstance(data, list)
        assert data[0]["slug"] == "phi-4-mini"

    def test_models_list_session_expired_falls_back_to_anonymous(self) -> None:
        """When resolve_auth raises SessionExpiredError, models list falls back to anonymous.

        This mirrors test_models_list_no_auth_still_succeeds but exercises the
        SessionExpiredError branch (e.g. network error during token refresh wraps
        as SessionExpiredError). The handler must treat it identically to a missing
        credential: fall back to anonymous, exit 0, render rows.
        """
        rich_models = [
            {
                "slug": "llama-3.1-8b",
                "display_name": "Llama 3.1 8B",
                "parameters_b": 8,
                "typical_tune_cost_usd": 3.50,
            }
        ]
        from yachay.cli.api import CLIApiClient

        def _mock_models_list(self):
            return rich_models

        with patch(
            "yachay.cli.__main__.resolve_auth",
            side_effect=SessionExpiredError("Network error refreshing session: [Errno 8] nodename nor servname provided"),
        ):
            with patch.object(CLIApiClient, "models_list", _mock_models_list):
                result = runner.invoke(app, ["models", "list"])

        assert result.exit_code == 0, (
            f"Expected exit 0 when resolve_auth raises SessionExpiredError (anonymous fallback), "
            f"got {result.exit_code}.\nOutput: {result.output!r}"
        )
        assert "llama-3.1-8b" in result.output, (
            "Expected model slug in rendered table output"
        )
        # Must NOT print a session-expired error to the user
        assert "Session expired" not in result.output
        assert "Traceback" not in result.output


# ---------------------------------------------------------------------------
# jobs list
# ---------------------------------------------------------------------------

JOBS_PAYLOAD = {
    "jobs": [
        {
            "job_id": "j1",
            "status": "completed",
            "model_slug": "llama-3.1-8b",
            "tune_type": "lora",
            "created_at": "2026-06-01T00:00:00Z",
        }
    ],
    "next_cursor": None,
}


class TestJobsListCmd:
    def test_jobs_list_table(self) -> None:
        with _patch_auth():
            with _patch_client_method("list_jobs", JOBS_PAYLOAD):
                result = runner.invoke(app, ["jobs", "list"])
        assert result.exit_code == 0
        assert "j1" in result.output

    def test_jobs_list_json(self) -> None:
        with _patch_auth():
            with _patch_client_method("list_jobs", JOBS_PAYLOAD):
                result = runner.invoke(app, ["--json", "jobs", "list"])
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert "jobs" in data

    def test_jobs_list_status_flag(self) -> None:
        call_args = {}

        def _mock_list_jobs(self, status=None, limit=20, cursor=None):
            call_args["status"] = status
            return JOBS_PAYLOAD

        from yachay.cli.api import CLIApiClient
        with _patch_auth():
            with patch.object(CLIApiClient, "list_jobs", _mock_list_jobs):
                result = runner.invoke(app, ["jobs", "list", "--status", "completed"])
        assert result.exit_code == 0
        assert call_args["status"] == "completed"

    def test_jobs_list_limit_flag(self) -> None:
        call_args = {}

        def _mock_list_jobs(self, status=None, limit=20, cursor=None):
            call_args["limit"] = limit
            return JOBS_PAYLOAD

        from yachay.cli.api import CLIApiClient
        with _patch_auth():
            with patch.object(CLIApiClient, "list_jobs", _mock_list_jobs):
                result = runner.invoke(app, ["jobs", "list", "--limit", "5"])
        assert result.exit_code == 0
        assert call_args["limit"] == 5


# ---------------------------------------------------------------------------
# jobs status
# ---------------------------------------------------------------------------

JOB_DETAIL = {
    "job_id": "j1",
    "status": "running",
    "model_slug": "llama-3.1-8b",
    "tune_type": "lora",
    "progress_pct": 55.0,
    "created_at": "2026-06-01T00:00:00Z",
}


class TestJobsStatusCmd:
    def test_jobs_status_shows_job_id(self) -> None:
        with _patch_auth():
            with _patch_client_method("get_job", JOB_DETAIL):
                result = runner.invoke(app, ["jobs", "status", "j1"])
        assert result.exit_code == 0
        assert "j1" in result.output

    def test_jobs_status_json(self) -> None:
        with _patch_auth():
            with _patch_client_method("get_job", JOB_DETAIL):
                result = runner.invoke(app, ["--json", "jobs", "status", "j1"])
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert data["job_id"] == "j1"

    def test_jobs_status_shows_progress(self) -> None:
        with _patch_auth():
            with _patch_client_method("get_job", JOB_DETAIL):
                result = runner.invoke(app, ["jobs", "status", "j1"])
        assert result.exit_code == 0
        assert "55" in result.output  # progress_pct


# ---------------------------------------------------------------------------
# jobs submit (mocked — no real file upload)
# ---------------------------------------------------------------------------

SUBMIT_RESPONSE = {
    "job_id": "job_new_123",
    "upload_url": "https://storage.googleapis.com/bucket/obj?sig=x",
    "upload_expires_at": "2026-06-15T00:00:00Z",
}


class TestJobsSubmitCmd:
    def test_submit_creates_job(self, tmp_path) -> None:
        dataset = tmp_path / "train.jsonl"
        dataset.write_text('{"prompt":"hi","completion":"hello"}\n', encoding="utf-8")

        from yachay.cli.api import CLIApiClient

        def _mock_submit(self, payload, idempotency_key=None):
            return SUBMIT_RESPONSE

        def _mock_upload(self, upload_url, file_path):
            pass  # no-op

        ESTIMATE_RESP = {"estimated_price_usd": 3.50, "max_charge_usd": 5.0}

        with _patch_auth():
            with patch.object(CLIApiClient, "submit_job", _mock_submit):
                with patch.object(CLIApiClient, "upload_dataset", _mock_upload):
                    with patch.object(CLIApiClient, "estimate_job", return_value=ESTIMATE_RESP):
                        result = runner.invoke(
                            app,
                            [
                                "jobs", "submit",
                                "--model", "llama-3.1-8b",
                                "--model-name", "my-model",
                                "--dataset", str(dataset),
                                "--agreed-max-usd", "5.0",
                                "--yes",  # B1: bypass the new cost-estimate confirmation
                            ],
                        )

        assert result.exit_code == 0
        assert "job_new_123" in result.output

    def test_submit_missing_dataset_exit_2(self, tmp_path) -> None:
        missing = tmp_path / "nonexistent.jsonl"
        with _patch_auth():
            result = runner.invoke(
                app,
                [
                    "jobs", "submit",
                    "--model", "llama-3.1-8b",
                    "--model-name", "my-model",
                    "--dataset", str(missing),
                    "--agreed-max-usd", "5.0",
                ],
            )
        assert result.exit_code != 0

    def test_submit_prints_next_step_hint(self, tmp_path) -> None:
        dataset = tmp_path / "train.jsonl"
        dataset.write_text('{"prompt":"a","completion":"b"}\n', encoding="utf-8")

        from yachay.cli.api import CLIApiClient
        ESTIMATE_RESP = {"estimated_price_usd": 3.50, "max_charge_usd": 5.0}

        with _patch_auth():
            with patch.object(CLIApiClient, "submit_job", return_value=SUBMIT_RESPONSE):
                with patch.object(CLIApiClient, "upload_dataset", return_value=None):
                    with patch.object(CLIApiClient, "estimate_job", return_value=ESTIMATE_RESP):
                        result = runner.invoke(
                            app,
                            [
                                "jobs", "submit",
                                "--model", "llama-3.1-8b",
                                "--model-name", "my-model",
                                "--dataset", str(dataset),
                                "--agreed-max-usd", "5.0",
                                "--yes",  # B1: bypass the new cost-estimate confirmation
                            ],
                        )

        assert "jobs status" in result.output or "job_new_123" in result.output

    def test_submit_json_output(self, tmp_path) -> None:
        dataset = tmp_path / "train.jsonl"
        dataset.write_text('{"prompt":"a","completion":"b"}\n', encoding="utf-8")

        from yachay.cli.api import CLIApiClient

        with _patch_auth():
            with patch.object(CLIApiClient, "submit_job", return_value=SUBMIT_RESPONSE):
                with patch.object(CLIApiClient, "upload_dataset", return_value=None):
                    result = runner.invoke(
                        app,
                        [
                            "--json",
                            "jobs", "submit",
                            "--model", "llama-3.1-8b",
                            "--model-name", "my-model",
                            "--dataset", str(dataset),
                            "--agreed-max-usd", "5.0",
                        ],
                    )

        assert result.exit_code == 0
        # JSON output should appear somewhere in output
        assert "job_new_123" in result.output


# ---------------------------------------------------------------------------
# billing
# ---------------------------------------------------------------------------

BILLING_PAYLOAD = {
    "plan": "pro",
    "total_spent_usd": 12.345,
    "credits_remaining_usd": 87.655,
}


class TestBillingCmd:
    def test_billing_table(self) -> None:
        with _patch_auth():
            with _patch_client_method("billing_summary", BILLING_PAYLOAD):
                result = runner.invoke(app, ["billing"])
        assert result.exit_code == 0
        assert "pro" in result.output

    def test_billing_json(self) -> None:
        with _patch_auth():
            with _patch_client_method("billing_summary", BILLING_PAYLOAD):
                result = runner.invoke(app, ["--json", "billing"])
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert data["plan"] == "pro"


# ---------------------------------------------------------------------------
# chat
# ---------------------------------------------------------------------------

CHAT_RESPONSE = {
    "id": "c1",
    "choices": [
        {"index": 0, "message": {"role": "assistant", "content": "Hello!"}, "finish_reason": "stop"}
    ],
    "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
}


class TestChatCmd:
    def test_chat_one_shot(self) -> None:
        with _patch_auth():
            with _patch_client_method("chat_completion", CHAT_RESPONSE):
                result = runner.invoke(
                    app,
                    ["chat", "--model", "llama-3.1-8b", "--prompt", "Say hi"],
                )
        assert result.exit_code == 0
        assert "Hello!" in result.output

    def test_chat_json_output(self) -> None:
        with _patch_auth():
            with _patch_client_method("chat_completion", CHAT_RESPONSE):
                result = runner.invoke(
                    app,
                    ["--json", "chat", "--model", "llama-3.1-8b", "--prompt", "hi"],
                )
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert data["choices"][0]["message"]["content"] == "Hello!"

    def test_chat_shows_token_usage(self) -> None:
        with _patch_auth():
            with _patch_client_method("chat_completion", CHAT_RESPONSE):
                result = runner.invoke(
                    app,
                    ["chat", "--model", "llama-3.1-8b", "--prompt", "hi"],
                )
        assert result.exit_code == 0
        # Token usage line should appear
        assert "Tokens" in result.output or "token" in result.output.lower()

    def test_chat_auth_error_exit_1(self) -> None:
        with _patch_auth():
            with _patch_client_method(
                "chat_completion",
                MagicMock(side_effect=AuthError("bad key")),
            ):
                result = runner.invoke(
                    app,
                    ["chat", "--model", "llama-3.1-8b", "--prompt", "hi"],
                )
        assert result.exit_code == 1


# ---------------------------------------------------------------------------
# auth status / whoami
# ---------------------------------------------------------------------------

class TestAuthStatusCmd:
    def test_whoami_not_logged_in(self) -> None:
        """Item 23: auth status exits non-zero in human mode when not authenticated."""
        with patch("yachay.cli.__main__.resolve_auth", side_effect=RuntimeError("Not authenticated")):
            with patch("yachay.cli.commands.auth_cmds.get_stored_identity", return_value=None):
                result = runner.invoke(app, ["whoami"])
        assert result.exit_code == 1, (
            "auth status should exit 1 when not authenticated (human mode)"
        )
        assert "not" in result.output.lower() or "login" in result.output.lower()

    def test_whoami_json_not_authenticated(self) -> None:
        with patch("yachay.cli.__main__.resolve_auth", side_effect=RuntimeError("Not authenticated")):
            with patch("yachay.cli.commands.auth_cmds.get_stored_identity", return_value=None):
                result = runner.invoke(app, ["--json", "whoami"])
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert data["authenticated"] is False

    def test_whoami_json_with_api_key(self) -> None:
        with patch(
            "yachay.cli.__main__.resolve_auth",
            return_value=("Bearer yck_test", "api-key"),
        ):
            with patch("yachay.cli.commands.auth_cmds.get_stored_identity", return_value=None):
                result = runner.invoke(app, ["--json", "--api-key", "yck_test", "whoami"])
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert data["mode"] == "api-key"
        assert data["authenticated"] is True


# ---------------------------------------------------------------------------
# jobs download
# ---------------------------------------------------------------------------

DOWNLOAD_RESPONSE = {
    "adapter_url": None,
    "readme_url": None,
    "license_url": None,
}


class TestJobsDownloadCmd:
    def test_download_no_urls(self, tmp_path) -> None:
        with _patch_auth():
            with _patch_client_method("download_job", DOWNLOAD_RESPONSE):
                result = runner.invoke(
                    app,
                    ["jobs", "download", "j1", "--output", str(tmp_path)],
                )
        # Item 16 (download exit-1 fix): when no URLs are provided, the
        # download command now exits 1 to signal that nothing was fetched.
        assert result.exit_code == 1, (
            "download should exit 1 when backend returns no download URLs"
        )

    def test_download_with_file(self, tmp_path) -> None:
        """When adapter_url is provided, the download logic runs without error.

        Item 15 (download fixes): code now uses _httpx.stream() not _httpx.Client,
        and saves to 'adapter_model.safetensors' (not 'adapter.bin').
        """
        from contextlib import contextmanager

        download_urls = {
            "adapter_url": "https://storage.googleapis.com/adapter",
            "readme_url": None,
            "license_url": None,
        }

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.iter_bytes.return_value = iter([b"fake adapter bytes"])
        mock_response.__enter__ = MagicMock(return_value=mock_response)
        mock_response.__exit__ = MagicMock(return_value=False)

        with _patch_auth():
            with _patch_client_method("download_job", download_urls):
                with patch("yachay.cli.commands.job_cmds._httpx") as mock_httpx:
                    mock_httpx.stream.return_value = mock_response
                    result = runner.invoke(
                        app,
                        ["jobs", "download", "j1", "--output", str(tmp_path / "out")],
                    )

        assert result.exit_code == 0
        # Confirm the file was saved with the correct name (item 15 fix)
        assert (tmp_path / "out" / "adapter_model.safetensors").exists()


# ---------------------------------------------------------------------------
# Global --api-url flag
# ---------------------------------------------------------------------------

class TestGlobalApiUrlFlag:
    def test_api_url_flag_overrides_config(self) -> None:
        """--api-url flag should be accepted without error."""
        with _patch_auth():
            with _patch_client_method("models_list", MODELS_PAYLOAD):
                result = runner.invoke(
                    app,
                    ["--api-url", "https://custom.example.com/v1", "models", "list"],
                )
        assert result.exit_code == 0


# ---------------------------------------------------------------------------
# Error envelope → clean error output (no raw traceback)
# ---------------------------------------------------------------------------

class TestErrorOutput:
    def test_api_error_shows_message_not_traceback(self) -> None:
        with _patch_auth():
            with _patch_client_method(
                "models_list",
                MagicMock(side_effect=APIError(503, "raw body", "service unavailable")),
            ):
                result = runner.invoke(app, ["models", "list"])
        assert result.exit_code == 1
        # No raw Python traceback
        assert "Traceback" not in result.output
        assert "Traceback" not in (result.stderr or "")

    def test_rate_limit_error_shows_message(self) -> None:
        with _patch_auth():
            with _patch_client_method(
                "models_list",
                MagicMock(side_effect=RateLimitError("slow down")),
            ):
                result = runner.invoke(app, ["models", "list"])
        assert result.exit_code == 1
        combined = result.output + (result.stderr or "")
        assert "slow down" in combined or "Rate" in combined


# ---------------------------------------------------------------------------
# M2 — path traversal sanitization in jobs download
# ---------------------------------------------------------------------------

class TestJobsDownloadPathTraversal:
    def test_traversal_job_id_is_sanitized(self, tmp_path) -> None:
        """M2 fix: a server-controlled job_id with path components must be stripped to basename."""
        from pathlib import Path
        from yachay.cli.commands.job_cmds import cmd_jobs_download
        from unittest.mock import MagicMock, patch

        traversal_id = "../../etc/evil"
        safe_name = Path(traversal_id).name  # "evil"

        mock_client = MagicMock()
        mock_client.download_job.return_value = {
            "adapter_url": None,
            "readme_url": None,
            "license_url": None,
        }

        import typer as _typer
        # Item 16: cmd_jobs_download now raises Exit(1) when no files are downloaded.
        # The directory is still created before the download loop runs.
        with patch("yachay.cli.commands.job_cmds.Path.cwd", return_value=tmp_path):
            with pytest.raises(_typer.Exit):
                cmd_jobs_download(client=mock_client, job_id=traversal_id)

        expected_dir = tmp_path / safe_name
        assert expected_dir.exists(), (
            f"Output dir should be cwd/{safe_name!r} not the traversal path"
        )
        # The traversal target must NOT have been created
        traversal_target = tmp_path.parent.parent / "etc" / "evil"
        assert not traversal_target.exists()

    def test_normal_job_id_unchanged(self, tmp_path) -> None:
        """A normal job_id (no slashes) is passed through as-is."""
        from yachay.cli.commands.job_cmds import cmd_jobs_download
        from unittest.mock import MagicMock, patch
        import typer as _typer

        mock_client = MagicMock()
        mock_client.download_job.return_value = {
            "adapter_url": None,
            "readme_url": None,
            "license_url": None,
        }

        # Item 16: raises Exit(1) when no URLs, but the directory is still created.
        with patch("yachay.cli.commands.job_cmds.Path.cwd", return_value=tmp_path):
            with pytest.raises(_typer.Exit):
                cmd_jobs_download(client=mock_client, job_id="job-abc123")

        assert (tmp_path / "job-abc123").exists()
