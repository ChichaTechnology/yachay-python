"""
Tests for Wave B2 CLI commands:
  jobs estimate / cancel / metrics / extend-storage
  datasets generate / commit / upload
  infer playground
  endpoints deploy / list / status / undeploy / api-keys
  account me / prefs / export
  setup-card

All tests mock the HTTP transport and auth resolution — no real network calls.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional
from unittest.mock import MagicMock, call, patch

import httpx
import pytest
from typer.testing import CliRunner

from yachay._exceptions import APIError, AuthError, RateLimitError
from yachay.cli.__main__ import app

runner = CliRunner()

BASE_URL = "https://api.yachaymodels.com/v1"


# ---------------------------------------------------------------------------
# Helpers (mirrors test_cli_commands.py)
# ---------------------------------------------------------------------------

def _make_response(status: int, body: Any) -> httpx.Response:
    content = json.dumps(body).encode()
    return httpx.Response(
        status_code=status,
        headers={"content-type": "application/json"},
        content=content,
        request=httpx.Request("GET", BASE_URL),
    )


def _patch_auth(api_key: str = "yck_test_abc"):
    return patch(
        "yachay.cli.__main__.resolve_auth",
        return_value=(f"Bearer {api_key}", "api-key"),
    )


def _patch_method(method_name: str, return_value: Any):
    from yachay.cli.api import CLIApiClient
    if isinstance(return_value, MagicMock) and return_value.side_effect is not None:
        exc = return_value.side_effect
        def _raiser(self, *a, **kw):
            raise exc
        return patch.object(CLIApiClient, method_name, _raiser)
    return patch.object(CLIApiClient, method_name, return_value=return_value)


# ===========================================================================
# jobs estimate
# ===========================================================================

ESTIMATE_PAYLOAD = {
    "queue_position": 3,
    "estimated_wait_seconds": 180,
    "estimated_price_usd": 2.50,
    "estimated_duration_minutes": 45,
    "estimated_storage_gb": 1.2,
    "bond_required_usd": 0.0,
    "billing_model": "card_on_file",
    "expires_at": "2026-06-16T00:00:00Z",
    "estimated_training_tokens": 100000,
    "estimated_price_per_million_tokens_usd": 0.50,
    "max_charge_usd": 3.75,
    "scheduling_mode": "flex_start",
    "capacity_available_now": True,
    "estimated_wait_seconds": 180,
    "estimated_completion_seconds": 2880,
}


class TestJobsEstimateCmd:
    def test_estimate_shows_cost(self) -> None:
        with _patch_auth():
            with _patch_method("estimate_job", ESTIMATE_PAYLOAD):
                result = runner.invoke(
                    app,
                    [
                        "jobs", "estimate",
                        "--model", "llama-3.1-8b",
                        "--dataset-size-mb", "5.0",
                    ],
                )
        assert result.exit_code == 0
        assert "2.50" in result.output

    def test_estimate_shows_queue_position(self) -> None:
        with _patch_auth():
            with _patch_method("estimate_job", ESTIMATE_PAYLOAD):
                result = runner.invoke(
                    app,
                    [
                        "jobs", "estimate",
                        "--model", "llama-3.1-8b",
                        "--dataset-size-mb", "5.0",
                    ],
                )
        assert result.exit_code == 0
        assert "3" in result.output  # queue position

    def test_estimate_json_output(self) -> None:
        with _patch_auth():
            with _patch_method("estimate_job", ESTIMATE_PAYLOAD):
                result = runner.invoke(
                    app,
                    [
                        "--json",
                        "jobs", "estimate",
                        "--model", "llama-3.1-8b",
                        "--dataset-size-mb", "5.0",
                    ],
                )
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert data["estimated_price_usd"] == 2.50

    def test_estimate_passes_correct_payload(self) -> None:
        from yachay.cli.api import CLIApiClient
        captured = {}

        def _mock_estimate(self, payload):
            captured.update(payload)
            return ESTIMATE_PAYLOAD

        with _patch_auth():
            with patch.object(CLIApiClient, "estimate_job", _mock_estimate):
                runner.invoke(
                    app,
                    [
                        "jobs", "estimate",
                        "--model", "phi-4-mini",
                        "--dataset-size-mb", "3.5",
                        "--epochs", "5",
                        "--tune-type", "lora",
                        "--scheduling-mode", "on_demand",
                    ],
                )
        assert captured["model_slug"] == "phi-4-mini"
        assert captured["dataset_size_mb"] == 3.5
        assert captured["epochs"] == 5
        assert captured["scheduling_mode"] == "on_demand"

    def test_estimate_api_error_exit_1(self) -> None:
        with _patch_auth():
            with _patch_method(
                "estimate_job",
                MagicMock(side_effect=APIError(503, "body", "unavailable")),
            ):
                result = runner.invoke(
                    app,
                    [
                        "jobs", "estimate",
                        "--model", "llama-3.1-8b",
                        "--dataset-size-mb", "5.0",
                    ],
                )
        assert result.exit_code == 1

    def test_estimate_real_schema_renders_non_blank_price(self) -> None:
        """estimated_price_usd from a real backend response renders as a dollar amount."""
        with _patch_auth():
            with _patch_method("estimate_job", ESTIMATE_PAYLOAD):
                result = runner.invoke(
                    app,
                    [
                        "jobs", "estimate",
                        "--model", "llama-3.1-8b",
                        "--dataset-size-mb", "5.0",
                    ],
                )
        assert result.exit_code == 0
        # Must not be blank dash — the real field name renders the price
        assert "$2.50" in result.output
        assert "—" not in result.output or "$2.50" in result.output

    def test_estimate_real_schema_renders_duration_minutes(self) -> None:
        """estimated_duration_minutes renders as a human-readable duration."""
        with _patch_auth():
            with _patch_method("estimate_job", ESTIMATE_PAYLOAD):
                result = runner.invoke(
                    app,
                    [
                        "jobs", "estimate",
                        "--model", "llama-3.1-8b",
                        "--dataset-size-mb", "5.0",
                    ],
                )
        assert result.exit_code == 0
        # 45 minutes → "~45m"
        assert "45m" in result.output

    def test_estimate_no_hardware_tier_row(self) -> None:
        """Hardware tier row must not appear — there is no such field in the schema."""
        with _patch_auth():
            with _patch_method("estimate_job", ESTIMATE_PAYLOAD):
                result = runner.invoke(
                    app,
                    [
                        "jobs", "estimate",
                        "--model", "llama-3.1-8b",
                        "--dataset-size-mb", "5.0",
                    ],
                )
        assert result.exit_code == 0
        assert "Hardware tier" not in result.output


# ===========================================================================
# jobs cancel
# ===========================================================================

CANCEL_PAYLOAD = {
    "status": "cancelled",
    "consumed_cost_usd": 0.85,
    "final_invoice_usd": 0.85,
    "bond_forfeited_usd": 0.15,
    "total_charged_usd": 1.00,
    "cancel_invoice_id": "in_cancel_test_abc",
    "message": "Job cancelled by user.",
}


class TestJobsCancelCmd:
    def test_cancel_with_yes_flag(self) -> None:
        with _patch_auth():
            with _patch_method("cancel_job", CANCEL_PAYLOAD):
                result = runner.invoke(app, ["jobs", "cancel", "j1", "--yes"])
        assert result.exit_code == 0
        assert "cancelled" in result.output.lower()

    def test_cancel_shows_cost(self) -> None:
        # B3: total_charged_usd is shown (not the old refund_usd)
        with _patch_auth():
            with _patch_method("cancel_job", CANCEL_PAYLOAD):
                result = runner.invoke(app, ["jobs", "cancel", "j1", "--yes"])
        assert "1.00" in result.output  # total_charged_usd

    def test_cancel_shows_bond_forfeited(self) -> None:
        # B3: bond_forfeited_usd shown when > 0
        with _patch_auth():
            with _patch_method("cancel_job", CANCEL_PAYLOAD):
                result = runner.invoke(app, ["jobs", "cancel", "j1", "--yes"])
        assert "0.15" in result.output  # bond_forfeited_usd

    def test_cancel_json_output(self) -> None:
        with _patch_auth():
            with _patch_method("cancel_job", CANCEL_PAYLOAD):
                result = runner.invoke(app, ["--json", "jobs", "cancel", "j1", "--yes"])
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert data["status"] == "cancelled"

    def test_cancel_confirmation_abort(self) -> None:
        """Without --yes, if user inputs 'n', the job should NOT be cancelled."""
        from yachay.cli.api import CLIApiClient
        cancel_called = []

        def _mock_cancel(self, job_id):
            cancel_called.append(job_id)
            return CANCEL_PAYLOAD

        with _patch_auth():
            with patch.object(CLIApiClient, "cancel_job", _mock_cancel):
                # Provide 'n\n' as stdin to answer confirmation prompt
                result = runner.invoke(app, ["jobs", "cancel", "j1"], input="n\n")
        assert len(cancel_called) == 0
        assert result.exit_code == 0  # abort is not an error

    def test_cancel_auth_error_exit_1(self) -> None:
        with _patch_auth():
            with _patch_method(
                "cancel_job",
                MagicMock(side_effect=AuthError("bad token")),
            ):
                result = runner.invoke(app, ["jobs", "cancel", "j1", "--yes"])
        assert result.exit_code == 1


# ===========================================================================
# jobs metrics
# ===========================================================================

METRICS_PAYLOAD = {
    "available": True,
    "loss_curve": [
        {"step": 10, "train_loss": 2.1},
        {"step": 20, "train_loss": 1.8},
        {"step": 30, "train_loss": 1.5, "eval_loss": 1.6},
    ],
    "final_train_loss": 1.5,
    "final_val_loss": 1.6,
    "total_steps": 30,
}


class TestJobsMetricsCmd:
    def test_metrics_shows_table(self) -> None:
        with _patch_auth():
            with _patch_method("get_job_metrics", METRICS_PAYLOAD):
                result = runner.invoke(app, ["jobs", "metrics", "j1"])
        assert result.exit_code == 0
        assert "1.5" in result.output  # final_train_loss

    def test_metrics_json_output(self) -> None:
        with _patch_auth():
            with _patch_method("get_job_metrics", METRICS_PAYLOAD):
                result = runner.invoke(app, ["--json", "jobs", "metrics", "j1"])
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert data["available"] is True
        assert len(data["loss_curve"]) == 3

    def test_metrics_unavailable_message(self) -> None:
        with _patch_auth():
            with _patch_method("get_job_metrics", {"available": False}):
                result = runner.invoke(app, ["jobs", "metrics", "j1"])
        assert result.exit_code == 0
        combined = result.output.lower()
        assert "not yet available" in combined or "available" in combined

    def test_metrics_api_error_exit_1(self) -> None:
        with _patch_auth():
            with _patch_method(
                "get_job_metrics",
                MagicMock(side_effect=APIError(404, "body", "not found")),
            ):
                result = runner.invoke(app, ["jobs", "metrics", "j1"])
        assert result.exit_code == 1


# ===========================================================================
# jobs extend-storage
# ===========================================================================

EXTEND_PAYLOAD = {
    "new_expires_at": "2027-01-01T00:00:00Z",
    "charge_usd": 1.00,
    "stripe_invoice_id": "in_test_abc",
}


class TestJobsExtendStorageCmd:
    def test_extend_shows_new_expiry(self) -> None:
        with _patch_auth():
            with _patch_method("extend_job_storage", EXTEND_PAYLOAD):
                result = runner.invoke(app, ["jobs", "extend-storage", "j1", "--yes"])
        assert result.exit_code == 0
        assert "2027" in result.output

    def test_extend_json_output(self) -> None:
        with _patch_auth():
            with _patch_method("extend_job_storage", EXTEND_PAYLOAD):
                result = runner.invoke(app, ["--json", "jobs", "extend-storage", "j1"])
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert data["new_expires_at"] == "2027-01-01T00:00:00Z"

    def test_extend_passes_months(self) -> None:
        from yachay.cli.api import CLIApiClient
        captured = {}

        def _mock_extend(self, job_id, additional_months):
            captured["job_id"] = job_id
            captured["months"] = additional_months
            return EXTEND_PAYLOAD

        with _patch_auth():
            with patch.object(CLIApiClient, "extend_job_storage", _mock_extend):
                runner.invoke(app, ["jobs", "extend-storage", "j42", "--months", "3", "--yes"])
        assert captured["job_id"] == "j42"
        assert captured["months"] == 3

    def test_extend_api_error_exit_1(self) -> None:
        with _patch_auth():
            with _patch_method(
                "extend_job_storage",
                MagicMock(side_effect=APIError(402, "body", "payment required")),
            ):
                result = runner.invoke(app, ["jobs", "extend-storage", "j1"])
        assert result.exit_code == 1


# ===========================================================================
# datasets generate
# ===========================================================================

GENERATE_PAYLOAD = {
    "generation_id": "gen_abc123",
    "total": 20,
    "daily_remaining": 480,
    "sample": [
        {"prompt": "Hello", "completion": "Hi there!"},
        {"prompt": "Bye", "completion": "Goodbye!"},
    ],
}


class TestDatasetsGenerateCmd:
    def test_generate_shows_generation_id(self) -> None:
        with _patch_auth():
            with _patch_method("dataset_generate", GENERATE_PAYLOAD):
                result = runner.invoke(
                    app,
                    [
                        "datasets", "generate",
                        "--task-type", "chat",
                        "--source", "Customer service docs",
                    ],
                )
        assert result.exit_code == 0
        assert "gen_abc123" in result.output

    def test_generate_shows_sample(self) -> None:
        with _patch_auth():
            with _patch_method("dataset_generate", GENERATE_PAYLOAD):
                result = runner.invoke(
                    app,
                    [
                        "datasets", "generate",
                        "--task-type", "chat",
                        "--source", "docs",
                    ],
                )
        assert result.exit_code == 0
        assert "Hello" in result.output or "Sample" in result.output

    def test_generate_json_output(self) -> None:
        with _patch_auth():
            with _patch_method("dataset_generate", GENERATE_PAYLOAD):
                result = runner.invoke(
                    app,
                    [
                        "--json",
                        "datasets", "generate",
                        "--task-type", "chat",
                        "--source", "docs",
                    ],
                )
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert data["generation_id"] == "gen_abc123"

    def test_generate_passes_correct_payload(self) -> None:
        from yachay.cli.api import CLIApiClient
        captured = {}

        def _mock_generate(self, payload):
            captured.update(payload)
            return GENERATE_PAYLOAD

        with _patch_auth():
            with patch.object(CLIApiClient, "dataset_generate", _mock_generate):
                runner.invoke(
                    app,
                    [
                        "datasets", "generate",
                        "--task-type", "completion",
                        "--source", "my source",
                        "--num-examples", "50",
                    ],
                )
        assert captured["task_type"] == "completion"
        assert captured["source_material"] == "my source"
        assert captured["num_examples"] == 50

    def test_generate_api_error_exit_1(self) -> None:
        with _patch_auth():
            with _patch_method(
                "dataset_generate",
                MagicMock(side_effect=APIError(503, "body", "feature off")),
            ):
                result = runner.invoke(
                    app,
                    [
                        "datasets", "generate",
                        "--task-type", "chat",
                        "--source", "docs",
                    ],
                )
        assert result.exit_code == 1


# ===========================================================================
# datasets commit
# ===========================================================================

COMMIT_PAYLOAD = {
    "examples": [
        {"prompt": "Q1", "completion": "A1"},
        {"prompt": "Q2", "completion": "A2"},
    ],
    "task_type": "chat",
    "total": 2,
}


class TestDatasetsCommitCmd:
    def test_commit_shows_total(self) -> None:
        with _patch_auth():
            with _patch_method("dataset_commit", COMMIT_PAYLOAD):
                result = runner.invoke(app, ["datasets", "commit", "gen_abc123"])
        assert result.exit_code == 0
        assert "2" in result.output

    def test_commit_saves_to_file(self, tmp_path) -> None:
        out_file = tmp_path / "dataset.jsonl"
        with _patch_auth():
            with _patch_method("dataset_commit", COMMIT_PAYLOAD):
                result = runner.invoke(
                    app,
                    ["datasets", "commit", "gen_abc123", "--output", str(out_file)],
                )
        assert result.exit_code == 0
        assert out_file.exists()
        lines = out_file.read_text(encoding="utf-8").strip().split("\n")
        assert len(lines) == 2
        assert json.loads(lines[0])["prompt"] == "Q1"

    def test_commit_json_output(self) -> None:
        with _patch_auth():
            with _patch_method("dataset_commit", COMMIT_PAYLOAD):
                result = runner.invoke(
                    app, ["--json", "datasets", "commit", "gen_abc123"]
                )
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert data["total"] == 2

    def test_commit_api_error_exit_1(self) -> None:
        with _patch_auth():
            with _patch_method(
                "dataset_commit",
                MagicMock(side_effect=APIError(404, "body", "generation not found")),
            ):
                result = runner.invoke(app, ["datasets", "commit", "gen_bad"])
        assert result.exit_code == 1


# ===========================================================================
# datasets upload
# ===========================================================================

UPLOAD_REQUEST_PAYLOAD = {
    "job_id": "j_upload_1",
    "upload_url": "https://storage.googleapis.com/bucket/obj?sig=fake",
    "upload_method": "PUT",
    "upload_expires_at": "2026-06-16T00:00:00Z",
}


class TestDatasetsUploadCmd:
    def test_upload_missing_file_exit_2(self, tmp_path) -> None:
        missing = tmp_path / "does_not_exist.jsonl"
        with _patch_auth():
            result = runner.invoke(
                app,
                [
                    "datasets", "upload", str(missing),
                    "--model", "llama-3.1-8b",
                    "--model-name", "my-model",
                    "--agreed-max-usd", "10.0",
                ],
            )
        assert result.exit_code == 2

    def test_upload_directory_path_exit_2(self, tmp_path) -> None:
        with _patch_auth():
            result = runner.invoke(
                app,
                [
                    "datasets", "upload", str(tmp_path),
                    "--model", "llama-3.1-8b",
                    "--model-name", "my-model",
                    "--agreed-max-usd", "10.0",
                ],
            )
        assert result.exit_code == 2

    def test_upload_success(self, tmp_path) -> None:
        dataset_file = tmp_path / "data.jsonl"
        dataset_file.write_text('{"prompt":"a","completion":"b"}\n', encoding="utf-8")

        from yachay.cli.api import CLIApiClient
        ESTIMATE_RESP = {"estimated_price_usd": 5.00, "max_charge_usd": 10.0}

        def _mock_upload_request(self, payload):
            return UPLOAD_REQUEST_PAYLOAD

        def _mock_upload_signed(self, upload_url, file_path):
            pass  # no-op

        with _patch_auth():
            with patch.object(CLIApiClient, "estimate_job", return_value=ESTIMATE_RESP):
                with patch.object(CLIApiClient, "dataset_upload_request", _mock_upload_request):
                    with patch.object(CLIApiClient, "upload_dataset_signed", _mock_upload_signed):
                        result = runner.invoke(
                            app,
                            [
                                "datasets", "upload", str(dataset_file),
                                "--model", "llama-3.1-8b",
                                "--model-name", "my-model",
                                "--agreed-max-usd", "10.0",
                                "--yes",  # B1b: bypass the new cost-estimate confirmation
                            ],
                        )
        assert result.exit_code == 0
        assert "j_upload_1" in result.output

    def test_upload_signed_url_has_no_auth_header(self, tmp_path) -> None:
        """The signed-URL PUT must NOT send Authorization header."""
        dataset_file = tmp_path / "data.jsonl"
        dataset_file.write_text('{"prompt":"a","completion":"b"}\n', encoding="utf-8")

        captured_headers: dict = {}

        def _fake_put(url, content, headers=None):
            captured_headers.update(headers or {})
            resp = MagicMock()
            resp.status_code = 200
            return resp

        from yachay.cli.api import CLIApiClient
        import httpx

        def _mock_upload_request(self, payload):
            return UPLOAD_REQUEST_PAYLOAD

        class _FakeGCSClient:
            def __enter__(self):
                return self
            def __exit__(self, *_):
                pass
            def put(self, url, content, headers=None):
                captured_headers.update(headers or {})
                resp = MagicMock()
                resp.status_code = 200
                return resp

        with _patch_auth():
            with patch.object(CLIApiClient, "dataset_upload_request", _mock_upload_request):
                with patch("yachay.cli.api.httpx.Client", return_value=_FakeGCSClient()):
                    result = runner.invoke(
                        app,
                        [
                            "datasets", "upload", str(dataset_file),
                            "--model", "llama-3.1-8b",
                            "--model-name", "my-model",
                            "--agreed-max-usd", "10.0",
                        ],
                    )
        # The GCS PUT must not contain Authorization header
        auth_key = next(
            (k for k in captured_headers if k.lower() == "authorization"), None
        )
        assert auth_key is None, (
            f"Signed GCS PUT must NOT include Authorization header; "
            f"found key {auth_key!r} in {captured_headers}"
        )

    def test_upload_signed_url_content_type_ndjson(self, tmp_path) -> None:
        """The signed-URL PUT must send Content-Type: application/x-ndjson
        to match what the backend signs the URL with."""
        dataset_file = tmp_path / "data.jsonl"
        dataset_file.write_text('{"prompt":"a","completion":"b"}\n', encoding="utf-8")

        captured_headers: dict = {}

        from yachay.cli.api import CLIApiClient
        ESTIMATE_RESP = {"estimated_price_usd": 5.00, "max_charge_usd": 10.0}

        def _mock_upload_request(self, payload):
            return UPLOAD_REQUEST_PAYLOAD

        class _FakeGCSClient:
            def __enter__(self):
                return self
            def __exit__(self, *_):
                pass
            def put(self, url, content, headers=None):
                captured_headers.update(headers or {})
                resp = MagicMock()
                resp.status_code = 200
                return resp

        with _patch_auth():
            with patch.object(CLIApiClient, "estimate_job", return_value=ESTIMATE_RESP):
                with patch.object(CLIApiClient, "dataset_upload_request", _mock_upload_request):
                    with patch("yachay.cli.api.httpx.Client", return_value=_FakeGCSClient()):
                        runner.invoke(
                            app,
                            [
                                "datasets", "upload", str(dataset_file),
                                "--model", "llama-3.1-8b",
                                "--model-name", "my-model",
                                "--agreed-max-usd", "10.0",
                                "--yes",  # B1b: bypass the new cost-estimate confirmation
                            ],
                        )
        content_type = captured_headers.get("Content-Type", "")
        assert content_type == "application/x-ndjson", (
            f"Signed GCS PUT must use Content-Type: application/x-ndjson "
            f"(matches backend signature); got {content_type!r}"
        )


# ===========================================================================
# infer playground
# ===========================================================================

PLAYGROUND_SESSION = {
    "token_id": "tok_play_1",
    "status": "queued",
    "estimated_warmup_seconds": 30,
}

PLAYGROUND_COMPLETED = {
    "token_id": "tok_play_1",
    "status": "completed",
    "response_tuned": "I am the tuned response.",
    "response_base": "I am the base response.",
    "billed_usd": 0.0012,
    "input_tokens": 10,
    "output_tokens": 20,
}


class TestInferPlaygroundCmd:
    def test_playground_requires_exactly_one_of_job_id_or_model(self) -> None:
        with _patch_auth():
            # Neither provided
            result = runner.invoke(
                app,
                ["infer", "playground", "--prompt", "Hello"],
            )
        assert result.exit_code != 0

    def test_playground_both_job_id_and_model_errors(self) -> None:
        with _patch_auth():
            result = runner.invoke(
                app,
                [
                    "infer", "playground",
                    "--prompt", "Hello",
                    "--job-id", "j1",
                    "--model", "llama-3.1-8b",
                ],
            )
        assert result.exit_code != 0

    def test_playground_with_job_id(self) -> None:
        from yachay.cli.api import CLIApiClient

        calls = []

        def _mock_create(self, payload):
            calls.append(("create", payload))
            return PLAYGROUND_SESSION

        def _mock_poll(self, token_id):
            calls.append(("poll", token_id))
            return PLAYGROUND_COMPLETED

        with _patch_auth():
            with patch.object(CLIApiClient, "playground_create", _mock_create):
                with patch.object(CLIApiClient, "playground_poll", _mock_poll):
                    result = runner.invoke(
                        app,
                        [
                            "infer", "playground",
                            "--prompt", "Hello!",
                            "--job-id", "j1",
                        ],
                    )
        assert result.exit_code == 0
        assert "tuned response" in result.output.lower() or "I am" in result.output

    def test_playground_with_model_slug(self) -> None:
        from yachay.cli.api import CLIApiClient

        def _mock_create(self, payload):
            assert "model_slug" in payload
            assert "job_id" not in payload
            return PLAYGROUND_SESSION

        def _mock_poll(self, token_id):
            return PLAYGROUND_COMPLETED

        with _patch_auth():
            with patch.object(CLIApiClient, "playground_create", _mock_create):
                with patch.object(CLIApiClient, "playground_poll", _mock_poll):
                    result = runner.invoke(
                        app,
                        [
                            "infer", "playground",
                            "--prompt", "test",
                            "--model", "llama-3.1-8b",
                        ],
                    )
        assert result.exit_code == 0

    def test_playground_json_output(self) -> None:
        from yachay.cli.api import CLIApiClient

        def _mock_create(self, payload):
            return PLAYGROUND_SESSION

        def _mock_poll(self, token_id):
            return PLAYGROUND_COMPLETED

        with _patch_auth():
            with patch.object(CLIApiClient, "playground_create", _mock_create):
                with patch.object(CLIApiClient, "playground_poll", _mock_poll):
                    result = runner.invoke(
                        app,
                        [
                            "--json",
                            "infer", "playground",
                            "--prompt", "hi",
                            "--job-id", "j1",
                        ],
                    )
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert data["status"] == "completed"

    def test_playground_failed_status_shows_error(self) -> None:
        from yachay.cli.api import CLIApiClient

        def _mock_create(self, payload):
            return PLAYGROUND_SESSION

        def _mock_poll(self, token_id):
            return {"status": "failed", "error_message": "OOM on warmup"}

        with _patch_auth():
            with patch.object(CLIApiClient, "playground_create", _mock_create):
                with patch.object(CLIApiClient, "playground_poll", _mock_poll):
                    result = runner.invoke(
                        app,
                        [
                            "infer", "playground",
                            "--prompt", "hi",
                            "--job-id", "j1",
                        ],
                    )
        combined = result.output + (result.stderr or "")
        assert "failed" in combined.lower() or "OOM" in combined

    def test_playground_api_error_on_create_exit_1(self) -> None:
        with _patch_auth():
            with _patch_method(
                "playground_create",
                MagicMock(side_effect=APIError(503, "body", "flag off")),
            ):
                result = runner.invoke(
                    app,
                    [
                        "infer", "playground",
                        "--prompt", "hi",
                        "--job-id", "j1",
                    ],
                )
        assert result.exit_code == 1


# ===========================================================================
# endpoints deploy
# ===========================================================================

DEPLOY_PAYLOAD = {
    "endpoint_id": "ep_abc",
    "job_id": "j1",
    "status": "deploying",
    "display_name": "My Endpoint",
    "inference_url": "https://infer.yachaymodels.com/v1/endpoints/ep_abc",
}


class TestEndpointsDeployCmd:
    def test_deploy_shows_endpoint_id(self) -> None:
        with _patch_auth():
            with _patch_method("endpoints_deploy", DEPLOY_PAYLOAD):
                result = runner.invoke(
                    app,
                    [
                        "endpoints", "deploy",
                        "--job-id", "j1",
                        "--name", "My Endpoint",
                        "--yes",
                    ],
                )
        assert result.exit_code == 0
        assert "ep_abc" in result.output

    def test_deploy_json_output(self) -> None:
        with _patch_auth():
            with _patch_method("endpoints_deploy", DEPLOY_PAYLOAD):
                result = runner.invoke(
                    app,
                    [
                        "--json",
                        "endpoints", "deploy",
                        "--job-id", "j1",
                        "--name", "My Endpoint",
                    ],
                )
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert data["endpoint_id"] == "ep_abc"

    def test_deploy_passes_idle_timeout(self) -> None:
        from yachay.cli.api import CLIApiClient
        captured = {}

        def _mock_deploy(self, payload):
            captured.update(payload)
            return DEPLOY_PAYLOAD

        with _patch_auth():
            with patch.object(CLIApiClient, "endpoints_deploy", _mock_deploy):
                runner.invoke(
                    app,
                    [
                        "endpoints", "deploy",
                        "--job-id", "j1",
                        "--name", "Test",
                        "--idle-timeout", "30",
                        "--yes",
                    ],
                )
        assert captured["idle_timeout_minutes"] == 30

    def test_deploy_api_error_exit_1(self) -> None:
        with _patch_auth():
            with _patch_method(
                "endpoints_deploy",
                MagicMock(side_effect=APIError(503, "body", "hosted inference off")),
            ):
                result = runner.invoke(
                    app,
                    ["endpoints", "deploy", "--job-id", "j1", "--name", "x", "--yes"],
                )
        assert result.exit_code == 1


# ===========================================================================
# endpoints list
# ===========================================================================

LIST_ENDPOINTS_PAYLOAD = {
    "endpoints": [
        {
            "endpoint_id": "ep_1",
            "display_name": "My Endpoint",
            "status": "running",
            "job_id": "j1",
            "total_output_tokens": 1000,
            "total_billed_usd": 0.02,
        }
    ],
    "next_cursor": None,
}


class TestEndpointsListCmd:
    def test_list_shows_endpoint_id(self) -> None:
        with _patch_auth():
            with _patch_method("endpoints_list", LIST_ENDPOINTS_PAYLOAD):
                result = runner.invoke(app, ["endpoints", "list"])
        assert result.exit_code == 0
        assert "ep_1" in result.output

    def test_list_json_output(self) -> None:
        with _patch_auth():
            with _patch_method("endpoints_list", LIST_ENDPOINTS_PAYLOAD):
                result = runner.invoke(app, ["--json", "endpoints", "list"])
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert data["endpoints"][0]["endpoint_id"] == "ep_1"

    def test_list_empty(self) -> None:
        with _patch_auth():
            with _patch_method("endpoints_list", {"endpoints": [], "next_cursor": None}):
                result = runner.invoke(app, ["endpoints", "list"])
        assert result.exit_code == 0
        assert "No endpoints" in result.output


# ===========================================================================
# endpoints status
# ===========================================================================

STATUS_ENDPOINT_PAYLOAD = {
    "endpoint_id": "ep_1",
    "display_name": "My Endpoint",
    "status": "running",
    "job_id": "j1",
    "base_model_slug": "llama-3.1-8b",
    "inference_url": "https://infer.yachaymodels.com/v1/endpoints/ep_1",
    "total_output_tokens": 1000,
    "total_billed_usd": 0.02,
    "deployed_at": "2026-06-01T00:00:00Z",
}


class TestEndpointsStatusCmd:
    def test_status_shows_endpoint_id(self) -> None:
        with _patch_auth():
            with _patch_method("endpoints_get", STATUS_ENDPOINT_PAYLOAD):
                result = runner.invoke(app, ["endpoints", "status", "ep_1"])
        assert result.exit_code == 0
        assert "ep_1" in result.output

    def test_status_json_output(self) -> None:
        with _patch_auth():
            with _patch_method("endpoints_get", STATUS_ENDPOINT_PAYLOAD):
                result = runner.invoke(app, ["--json", "endpoints", "status", "ep_1"])
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert data["endpoint_id"] == "ep_1"

    def test_status_api_error_exit_1(self) -> None:
        with _patch_auth():
            with _patch_method(
                "endpoints_get",
                MagicMock(side_effect=APIError(404, "body", "not found")),
            ):
                result = runner.invoke(app, ["endpoints", "status", "ep_bad"])
        assert result.exit_code == 1


# ===========================================================================
# endpoints undeploy
# ===========================================================================

UNDEPLOY_PAYLOAD = {"endpoint_id": "ep_1", "status": "stopping"}


class TestEndpointsUndeployCmd:
    def test_undeploy_with_yes(self) -> None:
        with _patch_auth():
            with _patch_method("endpoints_undeploy", UNDEPLOY_PAYLOAD):
                result = runner.invoke(app, ["endpoints", "undeploy", "ep_1", "--yes"])
        assert result.exit_code == 0
        assert "ep_1" in result.output

    def test_undeploy_json_output(self) -> None:
        with _patch_auth():
            with _patch_method("endpoints_undeploy", UNDEPLOY_PAYLOAD):
                result = runner.invoke(
                    app, ["--json", "endpoints", "undeploy", "ep_1", "--yes"]
                )
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert data["status"] == "stopping"

    def test_undeploy_abort_on_no(self) -> None:
        from yachay.cli.api import CLIApiClient
        undeploy_called = []

        def _mock_undeploy(self, endpoint_id):
            undeploy_called.append(endpoint_id)
            return UNDEPLOY_PAYLOAD

        with _patch_auth():
            with patch.object(CLIApiClient, "endpoints_undeploy", _mock_undeploy):
                result = runner.invoke(app, ["endpoints", "undeploy", "ep_1"], input="n\n")
        assert len(undeploy_called) == 0
        assert result.exit_code == 0


# ===========================================================================
# endpoints api-keys
# ===========================================================================

API_KEY_PAYLOAD = {
    "api_key": "yek_live_abcdef1234567890",
    "last_four": "7890",
    "created_at": "2026-06-14T00:00:00Z",
}


class TestEndpointsApiKeysCmd:
    def test_api_keys_shows_raw_key(self) -> None:
        with _patch_auth():
            with _patch_method("endpoints_create_api_key", API_KEY_PAYLOAD):
                result = runner.invoke(app, ["endpoints", "api-keys", "ep_1"])
        assert result.exit_code == 0
        assert "yek_live_abcdef1234567890" in result.output

    def test_api_keys_json_output(self) -> None:
        with _patch_auth():
            with _patch_method("endpoints_create_api_key", API_KEY_PAYLOAD):
                result = runner.invoke(app, ["--json", "endpoints", "api-keys", "ep_1"])
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert data["api_key"] == "yek_live_abcdef1234567890"

    def test_api_keys_warns_store_immediately(self) -> None:
        with _patch_auth():
            with _patch_method("endpoints_create_api_key", API_KEY_PAYLOAD):
                result = runner.invoke(app, ["endpoints", "api-keys", "ep_1"])
        combined = result.output.lower()
        assert "store" in combined or "shown again" in combined or "not be shown" in combined

    def test_api_keys_api_error_exit_1(self) -> None:
        with _patch_auth():
            with _patch_method(
                "endpoints_create_api_key",
                MagicMock(side_effect=APIError(429, "body", "rate limit")),
            ):
                result = runner.invoke(app, ["endpoints", "api-keys", "ep_1"])
        assert result.exit_code == 1


# ===========================================================================
# account me
# ===========================================================================

ME_PAYLOAD = {
    "uid": "user_abc",
    "email": "albert@example.com",
    "display_name": "Albert",
    "tier": "pro",
    "per_job_cap_usd": 100,
    "payment_method_on_file": True,
    "payment_method_brand": "visa",
    "payment_method_last4": "4242",
    "payment_method_exp_month": 12,
    "payment_method_exp_year": 2028,
    "free_credit_remaining_usd": 5.00,
    "high_cap_approved": False,
    "notification_prefs": {
        "job_completion_email": True,
        "weekly_billing_email": False,
        "product_updates_email": True,
    },
    "account_portal_url": "https://billing.stripe.com/xyz",
}


class TestAccountMeCmd:
    def test_me_shows_email(self) -> None:
        with _patch_auth():
            with _patch_method("account_me", ME_PAYLOAD):
                result = runner.invoke(app, ["account", "me"])
        assert result.exit_code == 0
        assert "albert@example.com" in result.output

    def test_me_shows_tier(self) -> None:
        with _patch_auth():
            with _patch_method("account_me", ME_PAYLOAD):
                result = runner.invoke(app, ["account", "me"])
        assert "pro" in result.output

    def test_me_shows_card_brand(self) -> None:
        with _patch_auth():
            with _patch_method("account_me", ME_PAYLOAD):
                result = runner.invoke(app, ["account", "me"])
        assert "Visa" in result.output or "visa" in result.output.lower()

    def test_me_json_output(self) -> None:
        with _patch_auth():
            with _patch_method("account_me", ME_PAYLOAD):
                result = runner.invoke(app, ["--json", "account", "me"])
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert data["uid"] == "user_abc"

    def test_me_no_card_shows_hint(self) -> None:
        payload = {**ME_PAYLOAD, "payment_method_on_file": False, "payment_method_brand": None}
        with _patch_auth():
            with _patch_method("account_me", payload):
                result = runner.invoke(app, ["account", "me"])
        combined = result.output.lower()
        assert "setup-card" in combined or "none" in combined

    def test_me_api_error_exit_1(self) -> None:
        with _patch_auth():
            with _patch_method(
                "account_me",
                MagicMock(side_effect=APIError(401, "body", "unauthorized")),
            ):
                result = runner.invoke(app, ["account", "me"])
        assert result.exit_code == 1


# ===========================================================================
# account prefs
# ===========================================================================

PREFS_PAYLOAD = {
    "notification_prefs": {
        "job_completion_email": True,
        "weekly_billing_email": False,
        "product_updates_email": True,
    }
}


class TestAccountPrefsCmd:
    def test_prefs_read_only_shows_table(self) -> None:
        with _patch_auth():
            with _patch_method("account_me", ME_PAYLOAD):
                result = runner.invoke(app, ["account", "prefs"])
        assert result.exit_code == 0
        assert "on" in result.output.lower() or "off" in result.output.lower()

    def test_prefs_update_calls_patch(self) -> None:
        from yachay.cli.api import CLIApiClient
        captured = {}

        def _mock_update_prefs(self, prefs):
            captured.update(prefs)
            return PREFS_PAYLOAD

        with _patch_auth():
            with patch.object(CLIApiClient, "account_update_prefs", _mock_update_prefs):
                result = runner.invoke(
                    app,
                    ["account", "prefs", "--job-completion-email"],
                )
        assert result.exit_code == 0
        assert captured.get("job_completion_email") is True

    def test_prefs_json_output_read(self) -> None:
        with _patch_auth():
            with _patch_method("account_me", ME_PAYLOAD):
                result = runner.invoke(app, ["--json", "account", "prefs"])
        assert result.exit_code == 0
        # Should be parseable JSON
        data = json.loads(result.output.strip())
        assert isinstance(data, dict)

    def test_prefs_api_error_exit_1(self) -> None:
        with _patch_auth():
            with _patch_method(
                "account_me",
                MagicMock(side_effect=APIError(500, "body", "server error")),
            ):
                result = runner.invoke(app, ["account", "prefs"])
        assert result.exit_code == 1


# ===========================================================================
# account export
# ===========================================================================

EXPORT_PAYLOAD = {
    "uid": "user_abc",
    "exported_at": "2026-06-14T12:00:00Z",
    "jobs": [
        {"job_id": "j1", "status": "completed"},
    ],
    "truncated": False,
    "umbrella_export_url": "https://condorbox.ai/export/token",
}


class TestAccountExportCmd:
    def test_export_shows_summary(self) -> None:
        with _patch_auth():
            with _patch_method("account_export", EXPORT_PAYLOAD):
                result = runner.invoke(app, ["account", "export"])
        assert result.exit_code == 0
        assert "user_abc" in result.output

    def test_export_saves_to_file(self, tmp_path) -> None:
        out_file = tmp_path / "export.json"
        with _patch_auth():
            with _patch_method("account_export", EXPORT_PAYLOAD):
                result = runner.invoke(
                    app, ["account", "export", "--output", str(out_file)]
                )
        assert result.exit_code == 0
        assert out_file.exists()
        saved = json.loads(out_file.read_text(encoding="utf-8"))
        assert saved["uid"] == "user_abc"

    def test_export_json_output(self) -> None:
        with _patch_auth():
            with _patch_method("account_export", EXPORT_PAYLOAD):
                result = runner.invoke(app, ["--json", "account", "export"])
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert data["uid"] == "user_abc"

    def test_export_truncated_warning(self, tmp_path) -> None:
        out_file = tmp_path / "export.json"
        truncated_payload = {**EXPORT_PAYLOAD, "truncated": True}
        with _patch_auth():
            with _patch_method("account_export", truncated_payload):
                result = runner.invoke(
                    app, ["account", "export", "--output", str(out_file)]
                )
        assert result.exit_code == 0
        combined = result.output.lower()
        assert "truncated" in combined or "10,000" in combined

    def test_export_api_error_exit_1(self) -> None:
        with _patch_auth():
            with _patch_method(
                "account_export",
                MagicMock(side_effect=APIError(401, "body", "unauthorized")),
            ):
                result = runner.invoke(app, ["account", "export"])
        assert result.exit_code == 1


# ===========================================================================
# setup-card (top-level)
# ===========================================================================

SETUP_CARD_PAYLOAD = {
    "url": "https://checkout.stripe.com/c/pay/cs_test_abc123",
}


class TestSetupCardCmd:
    def test_setup_card_opens_browser(self) -> None:
        with _patch_auth():
            with _patch_method("setup_card", SETUP_CARD_PAYLOAD):
                with patch("webbrowser.open", return_value=True) as mock_open:
                    result = runner.invoke(app, ["setup-card"])
        assert result.exit_code == 0
        mock_open.assert_called_once_with("https://checkout.stripe.com/c/pay/cs_test_abc123")

    def test_setup_card_prints_url(self) -> None:
        with _patch_auth():
            with _patch_method("setup_card", SETUP_CARD_PAYLOAD):
                with patch("webbrowser.open", return_value=True):
                    result = runner.invoke(app, ["setup-card"])
        assert "checkout.stripe.com" in result.output

    def test_setup_card_fallback_when_browser_fails(self) -> None:
        with _patch_auth():
            with _patch_method("setup_card", SETUP_CARD_PAYLOAD):
                with patch("webbrowser.open", return_value=False):
                    result = runner.invoke(app, ["setup-card"])
        assert result.exit_code == 0
        combined = result.output.lower()
        assert "copy" in combined or "browser" in combined or "url" in combined

    def test_setup_card_api_error_exit_1(self) -> None:
        with _patch_auth():
            with _patch_method(
                "setup_card",
                MagicMock(side_effect=APIError(401, "body", "not logged in")),
            ):
                result = runner.invoke(app, ["setup-card"])
        assert result.exit_code == 1

    def test_setup_card_no_url_in_response_exit_1(self) -> None:
        with _patch_auth():
            with _patch_method("setup_card", {"url": ""}):
                with patch("webbrowser.open", return_value=True):
                    result = runner.invoke(app, ["setup-card"])
        assert result.exit_code == 1


# ===========================================================================
# BUG 5 — login hint for API-key users on 401
# ===========================================================================

class TestApiKey401LoginHint:
    def test_auth_error_with_api_key_shows_login_hint(self) -> None:
        """When using an API key and a Firebase-only endpoint returns 401,
        the error message should suggest running `yachay login`."""
        with patch(
            "yachay.cli.__main__.resolve_auth",
            return_value=("Bearer yck_test_abc", "api-key"),
        ):
            with _patch_method(
                "cancel_job",
                MagicMock(side_effect=AuthError("requires firebase auth")),
            ):
                result = runner.invoke(app, ["jobs", "cancel", "j1", "--yes"])
        assert result.exit_code == 1
        combined = (result.output + (result.stderr or "")).lower()
        assert "login" in combined, (
            "Expected 'login' hint in error output for API-key 401, "
            f"but got: {result.output!r}"
        )

    def test_auth_error_without_api_key_no_extra_hint(self) -> None:
        """For non-API-key auth (Firebase session), a 401 shows the error
        without the login hint (session already established)."""
        with patch(
            "yachay.cli.__main__.resolve_auth",
            return_value=("Bearer firebase_id_token_xyz", "firebase"),
        ):
            with _patch_method(
                "cancel_job",
                MagicMock(side_effect=AuthError("token expired")),
            ):
                result = runner.invoke(app, ["jobs", "cancel", "j1", "--yes"])
        assert result.exit_code == 1
        # Should still show authentication error
        combined = (result.output + (result.stderr or "")).lower()
        assert "authentication" in combined or "error" in combined


# ===========================================================================
# Help smoke tests for new sub-apps
# ===========================================================================

class TestNewSubAppHelp:
    def test_datasets_help(self) -> None:
        result = runner.invoke(app, ["datasets", "--help"])
        assert result.exit_code == 0

    def test_infer_help(self) -> None:
        result = runner.invoke(app, ["infer", "--help"])
        assert result.exit_code == 0

    def test_endpoints_help(self) -> None:
        result = runner.invoke(app, ["endpoints", "--help"])
        assert result.exit_code == 0

    def test_account_help(self) -> None:
        result = runner.invoke(app, ["account", "--help"])
        assert result.exit_code == 0

    def test_jobs_help_shows_new_commands(self) -> None:
        result = runner.invoke(app, ["jobs", "--help"])
        assert result.exit_code == 0
        combined = result.output.lower()
        assert "estimate" in combined
        assert "cancel" in combined
        assert "metrics" in combined


# ===========================================================================
# B1 — jobs submit cost-estimate confirm gate
# ===========================================================================

class TestJobsSubmitEstimateConfirm:
    """B1: submit must show estimate and require confirmation (bypassable with --yes)."""

    _DATASET = None  # set in each test via tmp_path

    def _invoke_submit(self, dataset_path, extra_args=()):
        from yachay.cli.api import CLIApiClient
        ESTIMATE_RESP = {"estimated_price_usd": 3.50, "max_charge_usd": 5.0}
        SUBMIT_RESP = {
            "job_id": "job_b1_test",
            "upload_url": "https://storage.googleapis.com/b/o?sig=x",
            "upload_expires_at": "2026-07-01T00:00:00Z",
        }
        with _patch_auth():
            with patch.object(CLIApiClient, "estimate_job", return_value=ESTIMATE_RESP):
                with patch.object(CLIApiClient, "submit_job", return_value=SUBMIT_RESP):
                    with patch.object(CLIApiClient, "upload_dataset", return_value=None):
                        return runner.invoke(
                            app,
                            [
                                "jobs", "submit",
                                "--model", "llama-3.1-8b",
                                "--model-name", "test",
                                "--dataset", str(dataset_path),
                                "--agreed-max-usd", "5.0",
                            ] + list(extra_args),
                        )

    def test_yes_flag_skips_confirm_and_succeeds(self, tmp_path) -> None:
        ds = tmp_path / "d.jsonl"
        ds.write_text('{"prompt":"a","completion":"b"}\n', encoding="utf-8")
        result = self._invoke_submit(ds, ["--yes"])
        assert result.exit_code == 0, result.output
        assert "job_b1_test" in result.output

    def test_shows_estimate_price(self, tmp_path) -> None:
        ds = tmp_path / "d.jsonl"
        ds.write_text('{"prompt":"a","completion":"b"}\n', encoding="utf-8")
        result = self._invoke_submit(ds, ["--yes"])
        # Should print the estimated price
        assert "3.50" in result.output

    def test_shows_max_charge(self, tmp_path) -> None:
        ds = tmp_path / "d.jsonl"
        ds.write_text('{"prompt":"a","completion":"b"}\n', encoding="utf-8")
        result = self._invoke_submit(ds, ["--yes"])
        assert "5.00" in result.output

    def test_abort_when_user_declines(self, tmp_path) -> None:
        """Without --yes, answering 'n' must abort without submitting."""
        from yachay.cli.api import CLIApiClient
        ESTIMATE_RESP = {"estimated_price_usd": 3.50, "max_charge_usd": 5.0}
        submitted = []

        def _mock_submit(self, payload, idempotency_key=None):
            submitted.append(True)
            return {"job_id": "should_not_happen", "upload_url": "", "upload_expires_at": ""}

        ds = tmp_path / "d.jsonl"
        ds.write_text('{"prompt":"a","completion":"b"}\n', encoding="utf-8")

        with _patch_auth():
            with patch.object(CLIApiClient, "estimate_job", return_value=ESTIMATE_RESP):
                with patch.object(CLIApiClient, "submit_job", _mock_submit):
                    result = runner.invoke(
                        app,
                        [
                            "jobs", "submit",
                            "--model", "llama-3.1-8b",
                            "--model-name", "test",
                            "--dataset", str(ds),
                            "--agreed-max-usd", "5.0",
                        ],
                        input="n\n",
                    )
        assert len(submitted) == 0, "submit_job must NOT be called when user declines"
        assert result.exit_code == 0  # abort is not an error

    def test_estimate_failure_still_allows_submit(self, tmp_path) -> None:
        """If estimate fails, command shows warning and falls through to confirm."""
        from yachay.cli.api import CLIApiClient
        SUBMIT_RESP = {
            "job_id": "job_fallback",
            "upload_url": "https://storage.googleapis.com/b/o?sig=x",
            "upload_expires_at": "2026-07-01T00:00:00Z",
        }

        def _fail_estimate(self, payload):
            raise APIError(503, "body", "estimate unavailable")

        ds = tmp_path / "d.jsonl"
        ds.write_text('{"prompt":"a","completion":"b"}\n', encoding="utf-8")

        with _patch_auth():
            with patch.object(CLIApiClient, "estimate_job", _fail_estimate):
                with patch.object(CLIApiClient, "submit_job", return_value=SUBMIT_RESP):
                    with patch.object(CLIApiClient, "upload_dataset", return_value=None):
                        result = runner.invoke(
                            app,
                            [
                                "jobs", "submit",
                                "--model", "llama-3.1-8b",
                                "--model-name", "test",
                                "--dataset", str(ds),
                                "--agreed-max-usd", "5.0",
                                "--yes",
                            ],
                        )
        assert result.exit_code == 0
        assert "job_fallback" in result.output


# ===========================================================================
# B2 — jobs extend-storage confirm gate
# ===========================================================================

class TestJobsExtendStorageConfirm:
    """B2: extend-storage must confirm before charging (bypassable with --yes)."""

    def test_without_yes_aborts_on_n(self) -> None:
        from yachay.cli.api import CLIApiClient
        charged = []

        def _mock_extend(self, job_id, additional_months):
            charged.append(True)
            return EXTEND_PAYLOAD

        with _patch_auth():
            with patch.object(CLIApiClient, "extend_job_storage", _mock_extend):
                result = runner.invoke(app, ["jobs", "extend-storage", "j1"], input="n\n")
        assert len(charged) == 0, "extend must not charge when user declines"
        assert result.exit_code == 0

    def test_with_yes_skips_confirm_and_charges(self) -> None:
        with _patch_auth():
            with _patch_method("extend_job_storage", EXTEND_PAYLOAD):
                result = runner.invoke(app, ["jobs", "extend-storage", "j1", "--yes"])
        assert result.exit_code == 0
        assert "2027" in result.output


# ===========================================================================
# B4 — playground billing notice
# ===========================================================================

class TestPlaygroundBillingNotice:
    """B4: playground must print a billing notice before starting the session."""

    def test_billing_notice_shown(self) -> None:
        from yachay.cli.api import CLIApiClient
        SESSION_RESP = {"token_id": "tok_b4", "status": "queued", "estimated_warmup_seconds": 5}
        POLL_RESP = {
            "token_id": "tok_b4", "status": "completed",
            "response_tuned": "answer",
        }
        with _patch_auth():
            with patch.object(CLIApiClient, "playground_create", return_value=SESSION_RESP):
                with patch.object(CLIApiClient, "playground_poll", return_value=POLL_RESP):
                    result = runner.invoke(
                        app,
                        ["infer", "playground", "--prompt", "hi", "--model", "llama-3.1-8b"],
                    )
        assert result.exit_code == 0, result.output
        combined = result.output.lower()
        assert "billed" in combined or "billing" in combined or "gpu" in combined or "per-token" in combined

    def test_billing_notice_absent_in_json_mode(self) -> None:
        """In --json mode the billing notice must be suppressed."""
        from yachay.cli.api import CLIApiClient
        SESSION_RESP = {"token_id": "tok_b4j", "status": "queued", "estimated_warmup_seconds": 5}
        POLL_RESP = {"token_id": "tok_b4j", "status": "completed", "response_tuned": "a"}
        with _patch_auth():
            with patch.object(CLIApiClient, "playground_create", return_value=SESSION_RESP):
                with patch.object(CLIApiClient, "playground_poll", return_value=POLL_RESP):
                    result = runner.invoke(
                        app,
                        ["--json", "infer", "playground", "--prompt", "hi", "--model", "llama-3.1-8b"],
                    )
        # Output must be parseable JSON (notice must not corrupt it)
        data = json.loads(result.output.strip())
        assert data.get("status") == "completed"


# ===========================================================================
# B5 — endpoint deploy billing notice
# ===========================================================================

class TestEndpointsDeployBillingNotice:
    """B5: endpoints deploy must note that the endpoint accrues charges until undeploy."""

    DEPLOY_RESP = {
        "endpoint_id": "ep_b5_test",
        "status": "deploying",
        "inference_url": "https://infer.example.com/ep_b5",
    }

    def test_billing_note_shown(self) -> None:
        with _patch_auth():
            with _patch_method("endpoints_deploy", self.DEPLOY_RESP):
                result = runner.invoke(
                    app,
                    ["endpoints", "deploy",
                     "--job-id", "j1",
                     "--name", "test-ep",
                     "--yes"],
                )
        assert result.exit_code == 0, result.output
        combined = result.output.lower()
        assert "undeploy" in combined or "charges" in combined or "accrues" in combined or "per-token" in combined

    def test_billing_note_absent_in_json_mode(self) -> None:
        with _patch_auth():
            with _patch_method("endpoints_deploy", self.DEPLOY_RESP):
                result = runner.invoke(
                    app,
                    ["--json", "endpoints", "deploy",
                     "--job-id", "j1",
                     "--name", "test-ep"],
                )
        assert result.exit_code == 0, result.output
        data = json.loads(result.output.strip())
        assert data.get("endpoint_id") == "ep_b5_test"


# ===========================================================================
# B6 — STALE_ESTIMATE error code handling
# ===========================================================================

class TestStaleEstimateHandling:
    """B6: STALE_ESTIMATE error code triggers a targeted, actionable message."""

    def test_stale_estimate_shows_targeted_message(self, tmp_path) -> None:
        from yachay.cli.api import CLIApiClient
        STALE_BODY = json.dumps({
            "error": {"code": "STALE_ESTIMATE", "message": "Estimate expired."}
        })

        def _stale_submit(self, payload, idempotency_key=None):
            raise APIError(409, STALE_BODY, "Estimate expired.")

        ds = tmp_path / "d.jsonl"
        ds.write_text('{"prompt":"a","completion":"b"}\n', encoding="utf-8")
        ESTIMATE_RESP = {"estimated_price_usd": 3.50, "max_charge_usd": 5.0}

        with _patch_auth():
            with patch.object(CLIApiClient, "estimate_job", return_value=ESTIMATE_RESP):
                with patch.object(CLIApiClient, "submit_job", _stale_submit):
                    result = runner.invoke(
                        app,
                        [
                            "jobs", "submit",
                            "--model", "llama-3.1-8b",
                            "--model-name", "test",
                            "--dataset", str(ds),
                            "--agreed-max-usd", "5.0",
                            "--yes",
                        ],
                    )
        assert result.exit_code == 1
        combined = result.output.lower()
        # Must mention re-running estimate, not generic "api error"
        assert "estimate" in combined


# ===========================================================================
# F2 — playground 600s deadline
# ===========================================================================

class TestPlaygroundDeadline:
    """F2: playground poll must exit code=1 if 600s deadline is exceeded."""

    def test_deadline_exceeded_exits_1(self) -> None:
        """F2: When the deadline is exceeded, the CLI exits with code 1."""
        from yachay.cli.api import CLIApiClient

        # Fake client that always returns "running" (never terminal)
        mock_client = MagicMock(spec=CLIApiClient)
        mock_client.playground_poll.return_value = {"status": "running"}
        mock_client.close = MagicMock()

        call_count = [0]
        import time as _time
        _orig = _time.monotonic

        def _fast():
            call_count[0] += 1
            # Return a time far past the deadline after the 3rd call
            if call_count[0] > 3:
                return _orig() + 700  # > 600s deadline
            return _orig()

        with patch("yachay.cli.__main__._get_client", return_value=mock_client):
            with patch("yachay.cli.commands.infer_cmds.time.monotonic", _fast):
                with patch("yachay.cli.commands.infer_cmds.time.sleep"):
                    result = runner.invoke(
                        app,
                        ["infer", "playground",
                         "--prompt", "hi",
                         "--model", "llama-3.1-8b"],
                    )
        assert result.exit_code == 1, result.output

    def test_keyboard_interrupt_exits_130(self) -> None:
        """Item 11a: KeyboardInterrupt during polling must exit code=130 (signal interrupt), not 0."""
        from yachay.cli.api import CLIApiClient

        mock_client = MagicMock(spec=CLIApiClient)
        # playground_create succeeds; poll raises KeyboardInterrupt
        mock_client.playground_create.return_value = {
            "token_id": "tok_kb", "status": "queued", "estimated_warmup_seconds": 5
        }
        mock_client.playground_poll.side_effect = KeyboardInterrupt()
        mock_client.close = MagicMock()

        with patch("yachay.cli.__main__._get_client", return_value=mock_client):
            with patch("yachay.cli.commands.infer_cmds.time.sleep"):
                result = runner.invoke(
                    app,
                    ["infer", "playground",
                     "--prompt", "hi",
                     "--model", "llama-3.1-8b"],
                )
        assert result.exit_code == 130, (
            "Ctrl-C during playground poll should exit 130 (signal interrupt)"
        )


# ===========================================================================
# F4 — jobs list --cursor
# ===========================================================================

class TestJobsListCursor:
    """F4: jobs list must accept --cursor and pass it to the API call."""

    def test_cursor_is_passed_to_list_jobs(self) -> None:
        from yachay.cli.api import CLIApiClient
        captured = {}

        def _mock_list(self, status=None, limit=20, cursor=None):
            captured["cursor"] = cursor
            return {"jobs": [], "next_cursor": None}

        with _patch_auth():
            with patch.object(CLIApiClient, "list_jobs", _mock_list):
                result = runner.invoke(app, ["jobs", "list", "--cursor", "cursor_abc"])
        assert captured.get("cursor") == "cursor_abc"
        assert result.exit_code == 0

    def test_no_cursor_defaults_to_none(self) -> None:
        from yachay.cli.api import CLIApiClient
        captured = {}

        def _mock_list(self, status=None, limit=20, cursor=None):
            captured["cursor"] = cursor
            return {"jobs": [], "next_cursor": None}

        with _patch_auth():
            with patch.object(CLIApiClient, "list_jobs", _mock_list):
                runner.invoke(app, ["jobs", "list"])
        assert captured.get("cursor") is None


# ===========================================================================
# F5 — jobs status --timeout-minutes
# ===========================================================================

class TestJobsStatusTimeout:
    """F5: jobs status --watch must exit code=1 if --timeout-minutes exceeded."""

    JOB_STATUS_RUNNING = {
        "job_id": "j_tm",
        "status": "running",
        "model_slug": "llama-3.1-8b",
        "model_name": "test",
        "created_at": "2026-06-14T00:00:00Z",
        "queue_position": None,
    }

    def test_timeout_exceeded_exits_1(self) -> None:
        import time as _time
        from yachay.cli.api import CLIApiClient

        mock_client = MagicMock(spec=CLIApiClient)
        mock_client.get_job.return_value = self.JOB_STATUS_RUNNING
        mock_client.close = MagicMock()

        call_count = [0]
        _original = _time.monotonic

        def _fast(_count=call_count, _orig=_original):
            _count[0] += 1
            if _count[0] > 3:
                return _orig() + 999999  # way past deadline
            return _orig()

        with patch("yachay.cli.__main__._get_client", return_value=mock_client):
            with patch("yachay.cli.commands.job_cmds.time.monotonic", _fast):
                with patch("yachay.cli.commands.job_cmds.time.sleep"):
                    result = runner.invoke(
                        app,
                        ["jobs", "status", "j_tm", "--watch", "--timeout-minutes", "1"],
                    )
        assert result.exit_code == 1
        combined = result.output.lower()
        assert "timeout" in combined or "deadline" in combined or "minutes" in combined


# ===========================================================================
# N2 — transparent 401 refresh (firebase)
# ===========================================================================

class TestTransparent401Refresh:
    """N2: CLIApiClient._send retries once on 401 for firebase sessions."""

    def test_firebase_401_triggers_refresh_and_retry(self) -> None:
        from yachay.cli.api import CLIApiClient

        call_log = []

        class _FakeHttp:
            """Mimics httpx.Client enough for _send tests."""
            def __init__(self):
                self.headers = {"Authorization": "Bearer old_token"}

            def get(self, url, **kwargs):
                token = self.headers.get("Authorization", "")
                call_log.append(("get", token))
                if "old_token" in token:
                    resp = MagicMock()
                    resp.status_code = 401
                    resp.text = '{"error": "token expired"}'
                    resp.headers = {}
                    return resp
                resp = MagicMock()
                resp.status_code = 200
                resp.text = '{"ok": true}'
                resp.headers = {}
                return resp

        client = CLIApiClient.__new__(CLIApiClient)
        client._base = "https://api.yachaymodels.com/v1"
        client._auth = "Bearer old_token"
        client._auth_mode = "firebase"
        client._http = _FakeHttp()

        with patch("yachay.cli.api.get_stored_identity", return_value={
            "uid": "uid1", "email": "t@t.com"
        }):
            with patch("yachay.cli.api._get_refresh_token", return_value="rt_abc"):
                with patch("yachay.cli.api.refresh_and_retry_auth", return_value="new_token"):
                    resp = client._send(client._http.get, "https://api.yachaymodels.com/v1/me")

        # Should have been called twice — once with old token (401) and once with new
        assert len(call_log) == 2
        assert "old_token" in call_log[0][1]
        assert "new_token" in call_log[1][1]
        assert resp.status_code == 200

    def test_api_key_401_does_not_refresh(self) -> None:
        from yachay.cli.api import CLIApiClient

        call_log = []

        class _FakeHttp:
            def __init__(self):
                self.headers = {"Authorization": "Bearer yck_apikey"}

            def get(self, url, **kwargs):
                call_log.append("get")
                resp = MagicMock()
                resp.status_code = 401
                resp.text = '{"error": "unauthorized"}'
                resp.headers = {}
                return resp

        client = CLIApiClient.__new__(CLIApiClient)
        client._base = "https://api.yachaymodels.com/v1"
        client._auth = "Bearer yck_apikey"
        client._auth_mode = "api-key"  # NOT firebase — no refresh
        client._http = _FakeHttp()

        with patch("yachay.cli.api.refresh_and_retry_auth") as mock_refresh:
            resp = client._send(client._http.get, "https://api.yachaymodels.com/v1/me")

        mock_refresh.assert_not_called()
        assert len(call_log) == 1  # Only one attempt, no retry
        assert resp.status_code == 401


# ===========================================================================
# N4 — endpoints list --cursor
# ===========================================================================

class TestEndpointsListCursor:
    """N4: endpoints list must accept --cursor and show the next cursor value."""

    ENDPOINTS_WITH_CURSOR = {
        "endpoints": [
            {"endpoint_id": "ep_1", "display_name": "ep", "status": "running",
             "job_id": "j1", "total_output_tokens": 0, "total_billed_usd": 0.0}
        ],
        "next_cursor": "cursor_next_xyz",
    }

    def test_cursor_arg_is_passed_to_api(self) -> None:
        from yachay.cli.api import CLIApiClient
        captured = {}

        def _mock_list(self, limit=20, cursor=None):
            captured["cursor"] = cursor
            return {"endpoints": [], "next_cursor": None}

        with _patch_auth():
            with patch.object(CLIApiClient, "endpoints_list", _mock_list):
                result = runner.invoke(
                    app, ["endpoints", "list", "--cursor", "cur_abc"]
                )
        assert captured.get("cursor") == "cur_abc"
        assert result.exit_code == 0

    def test_next_cursor_shown_in_output(self) -> None:
        with _patch_auth():
            with _patch_method("endpoints_list", self.ENDPOINTS_WITH_CURSOR):
                result = runner.invoke(app, ["endpoints", "list"])
        assert "cursor_next_xyz" in result.output


# ===========================================================================
# N5 — 404 hint for feature-gated paths
# ===========================================================================

class TestNotFoundHint:
    """N5: 404 API errors must show a hint about feature-gated paths."""

    def test_404_shows_feature_gate_hint(self) -> None:
        with _patch_auth():
            with _patch_method(
                "dataset_generate",
                MagicMock(side_effect=APIError(404, '{"detail":"Not Found"}', "Not Found")),
            ):
                result = runner.invoke(
                    app,
                    [
                        "datasets", "generate",
                        "--task-type", "qa",
                        "--source", "some source material",
                    ],
                )
        assert result.exit_code == 1
        combined = result.output.lower()
        # Must mention feature or enable or support
        assert "feature" in combined or "enabled" in combined or "support" in combined

    def test_404_generic_api_error_no_extra_hint(self) -> None:
        """A 503 or other non-404 must NOT show the feature-gate hint."""
        with _patch_auth():
            with _patch_method(
                "dataset_generate",
                MagicMock(side_effect=APIError(503, '{"detail":"unavailable"}', "unavailable")),
            ):
                result = runner.invoke(
                    app,
                    [
                        "datasets", "generate",
                        "--task-type", "qa",
                        "--source", "source",
                    ],
                )
        assert result.exit_code == 1
        combined = result.output.lower()
        # Feature-gate hint must NOT appear for non-404 errors
        assert "not found" not in combined or "feature" not in combined


# ===========================================================================
# --json bypass: cancel and undeploy must not prompt when --json is set
# ===========================================================================

class TestJsonBypassConfirm:
    """--json mode must skip the interactive confirmation prompt."""

    def test_cancel_json_no_prompt(self) -> None:
        """yachay --json jobs cancel <id> must NOT call typer.confirm."""
        from yachay.cli.api import CLIApiClient

        confirm_called = []

        def _mock_cancel(self, job_id):
            return CANCEL_PAYLOAD

        with _patch_auth():
            with patch.object(CLIApiClient, "cancel_job", _mock_cancel):
                with patch("typer.confirm", side_effect=lambda *a, **kw: confirm_called.append(True) or True) as mock_confirm:
                    result = runner.invoke(
                        app,
                        ["--json", "jobs", "cancel", "j1"],
                        # No --yes, no stdin — if prompt fires the test will capture it
                    )
        assert result.exit_code == 0, result.output
        assert len(confirm_called) == 0, "typer.confirm must NOT be called in --json mode"
        data = json.loads(result.output.strip())
        assert data["status"] == "cancelled"

    def test_undeploy_json_no_prompt(self) -> None:
        """yachay --json endpoints undeploy <id> must NOT call typer.confirm."""
        from yachay.cli.api import CLIApiClient

        confirm_called = []

        def _mock_undeploy(self, endpoint_id):
            return UNDEPLOY_PAYLOAD

        with _patch_auth():
            with patch.object(CLIApiClient, "endpoints_undeploy", _mock_undeploy):
                with patch("typer.confirm", side_effect=lambda *a, **kw: confirm_called.append(True) or True) as mock_confirm:
                    result = runner.invoke(
                        app,
                        ["--json", "endpoints", "undeploy", "ep_1"],
                        # No --yes, no stdin
                    )
        assert result.exit_code == 0, result.output
        assert len(confirm_called) == 0, "typer.confirm must NOT be called in --json mode"
        data = json.loads(result.output.strip())
        assert data["status"] == "stopping"
