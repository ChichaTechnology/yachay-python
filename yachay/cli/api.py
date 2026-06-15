"""
CLI API client for Yachay.

Wraps all API-key-reachable endpoints used by the CLI commands.
Reuses the same base URL, User-Agent, and error patterns as _client.py.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import httpx

from .._exceptions import APIError, AuthError, RateLimitError, raise_for_status
from .auth import refresh_and_retry_auth, get_stored_identity, SessionExpiredError
from .credentials import get_refresh_token as _get_refresh_token

import yachay as _yachay_pkg
_USER_AGENT = f"yachay-python/{_yachay_pkg.__version__} (cli)"


def _parse_error_envelope(body: str) -> tuple[Optional[str], Optional[str]]:
    """Parse {"error":{"code","message","request_id"}} from body.

    Returns (message, request_id).  Falls back to (None, None) on failure.
    """
    try:
        data = json.loads(body)
    except (ValueError, TypeError):
        return None, None

    err = data.get("error")
    if isinstance(err, dict):
        return err.get("message"), err.get("request_id")
    # Also accept {"detail": ...} envelope used by the backend
    detail = data.get("detail")
    if isinstance(detail, dict):
        return detail.get("message"), detail.get("request_id")
    if isinstance(detail, str):
        return detail, None
    return None, None


def _raise_for_response(response: httpx.Response) -> None:
    """Raise the appropriate exception for a non-2xx response.

    Parses both {"error":{"code","message","request_id"}} and
    {"detail":...} envelopes. Surfaces request_id in the exception message.
    """
    if response.status_code < 400:
        return

    body = response.text
    message, request_id = _parse_error_envelope(body)

    req_id_suffix = f" [request_id={request_id}]" if request_id else ""

    if response.status_code == 401:
        raise AuthError(
            f"Authentication failed (HTTP 401){req_id_suffix}: "
            f"{message or body}"
        )
    if response.status_code == 429:
        retry_after = response.headers.get("Retry-After")
        raise RateLimitError(
            f"Rate limit exceeded (HTTP 429){req_id_suffix}. "
            + (f"Retry after {retry_after}s. " if retry_after else "")
            + (message or body)
        )
    raise APIError(
        status=response.status_code,
        body=body,
        message=f"HTTP {response.status_code}{req_id_suffix}: {message or body}",
    )


class CLIApiClient:
    """HTTP client for the Yachay API, used by CLI commands.

    Args:
        auth_header: Full Authorization header value (e.g. "Bearer yck_...").
        api_url: Base API URL. Defaults to https://api.yachaymodels.com/v1.
        timeout: Request timeout in seconds.
        auth_mode: One of "firebase", "api-key", or "" for anonymous.
    """

    def __init__(
        self,
        auth_header: str,
        api_url: str = "https://api.yachaymodels.com/v1",
        timeout: float = 60.0,
        auth_mode: str = "",
    ) -> None:
        self._base = api_url.rstrip("/")
        self._auth = auth_header
        self._auth_mode = auth_mode
        base_headers: dict = {
            "User-Agent": _USER_AGENT,
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
        # Only send Authorization when there is a non-empty value.
        # An anonymous client (auth_header="") must NOT send a bare
        # "Authorization: " header — omit the key entirely.
        if auth_header:
            base_headers["Authorization"] = auth_header
        # Use an explicit Timeout so a hung backend cannot block forever.
        # 30s connect + the caller-supplied read timeout (default 60s).
        _timeout = httpx.Timeout(connect=30.0, read=timeout, write=timeout, pool=30.0)
        self._http = httpx.Client(
            headers=base_headers,
            timeout=_timeout,
        )

    def _send(self, request_fn, *args, **kwargs) -> httpx.Response:
        """Execute a request function, transparently refreshing on 401.

        N2: Only Firebase sessions get the retry path. API-key 401s are
        surfaced immediately (the key is wrong/revoked, not stale).

        Args:
            request_fn: Callable that takes *args/**kwargs and returns a Response.
        """
        response = request_fn(*args, **kwargs)
        if response.status_code != 401 or self._auth_mode != "firebase":
            return response

        # Attempt a one-time refresh and retry
        identity = get_stored_identity()
        if identity is None:
            return response  # Nothing to refresh; caller will raise AuthError

        try:
            stored_rt = _get_refresh_token(identity["uid"])
            if not stored_rt:
                return response  # No refresh token; surface original 401
            new_id_token = refresh_and_retry_auth(
                uid=identity["uid"],
                email=identity["email"],
                refresh_token=stored_rt,
            )
        except SessionExpiredError:
            return response  # Session truly expired — surface original 401
        except Exception:
            # Unexpected infra error during refresh; log and surface original
            import logging as _logging
            _logging.getLogger(__name__).debug(
                "Unexpected error during token refresh", exc_info=True
            )
            return response

        new_auth = f"Bearer {new_id_token}"
        self._auth = new_auth
        self._http.headers["Authorization"] = new_auth
        # Inject the updated header into kwargs if it's a dict merge
        return request_fn(*args, **kwargs)

    def _get(self, url: str, **kwargs) -> httpx.Response:
        """GET with transparent 401-refresh for firebase sessions (N2)."""
        return self._send(self._http.get, url, **kwargs)

    def _post(self, url: str, **kwargs) -> httpx.Response:
        """POST with transparent 401-refresh for firebase sessions (N2)."""
        return self._send(self._http.post, url, **kwargs)

    def _delete(self, url: str, **kwargs) -> httpx.Response:
        """DELETE with transparent 401-refresh for firebase sessions (N2)."""
        return self._send(self._http.delete, url, **kwargs)

    def _patch(self, url: str, **kwargs) -> httpx.Response:
        """PATCH with transparent 401-refresh for firebase sessions (N2)."""
        return self._send(self._http.patch, url, **kwargs)

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "CLIApiClient":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Models
    # ------------------------------------------------------------------

    def models_list(self) -> List[Dict[str, Any]]:
        """GET /models — public model catalog."""
        r = self._get(f"{self._base}/models")
        _raise_for_response(r)
        payload = r.json()
        if isinstance(payload, list):
            return payload
        return payload.get("data", payload.get("models", []))

    def infer_models(self) -> List[Dict[str, Any]]:
        """GET /infer/playground/models — models available for playground inference."""
        r = self._get(f"{self._base}/infer/playground/models")
        _raise_for_response(r)
        payload = r.json()
        if isinstance(payload, list):
            return payload
        return payload.get("data", payload.get("models", []))

    # ------------------------------------------------------------------
    # Jobs
    # ------------------------------------------------------------------

    def submit_job(
        self,
        payload: Dict[str, Any],
        idempotency_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """POST /jobs — submit a fine-tuning job.

        Returns the server response which includes job_id, upload_url, and
        upload_expires_at.
        """
        headers = {}
        if idempotency_key:
            headers["Idempotency-Key"] = idempotency_key
        r = self._post(
            f"{self._base}/jobs",
            json=payload,
            headers=headers,
        )
        _raise_for_response(r)
        return r.json()

    def list_jobs(
        self,
        status: Optional[str] = None,
        limit: int = 20,
        cursor: Optional[str] = None,
    ) -> Dict[str, Any]:
        """GET /jobs — list fine-tuning jobs (paginated).

        Returns {"jobs": [...], "next_cursor": ...}.
        """
        params: Dict[str, Any] = {"limit": limit}
        if status:
            params["status"] = status
        if cursor:
            params["cursor"] = cursor
        r = self._get(f"{self._base}/jobs", params=params)
        _raise_for_response(r)
        return r.json()

    def get_job(self, job_id: str) -> Dict[str, Any]:
        """GET /jobs/{id} — get a single job by ID."""
        r = self._get(f"{self._base}/jobs/{job_id}")
        _raise_for_response(r)
        return r.json()

    def download_job(self, job_id: str) -> Dict[str, Any]:
        """GET /jobs/{id}/download — get signed download URLs.

        Returns {"adapter_url": ..., "license_url": ..., "readme_url": ...}.
        """
        r = self._get(f"{self._base}/jobs/{job_id}/download")
        _raise_for_response(r)
        return r.json()

    # ------------------------------------------------------------------
    # Dataset upload (direct GCS PUT — no auth header)
    # ------------------------------------------------------------------

    def upload_dataset(self, upload_url: str, file_path: Path) -> None:
        """PUT the JSONL file bytes directly to the signed GCS URL.

        No Authorization header is sent on the GCS PUT request (it uses
        the signed-URL credentials embedded in the URL itself).
        Streams the file to avoid loading large datasets into memory.
        """
        # Use a plain httpx client without auth for the GCS PUT.
        # write=None: large datasets can exceed a flat 300s on slow uplinks;
        # keep connect/read bounded but let the streaming write run to completion.
        with httpx.Client(
            timeout=httpx.Timeout(connect=30.0, read=60.0, write=None, pool=10.0)
        ) as gcs_client:
            with file_path.open("rb") as fh:
                r = gcs_client.put(
                    upload_url,
                    content=fh,
                    headers={
                        "Content-Type": "application/x-ndjson",
                        "User-Agent": _USER_AGENT,
                    },
                )
        if r.status_code not in (200, 201):
            raise APIError(
                status=r.status_code,
                body=r.text,
                message=f"Dataset upload to GCS failed (HTTP {r.status_code}): {r.text[:500]}",
            )

    # ------------------------------------------------------------------
    # Billing
    # ------------------------------------------------------------------

    def billing_summary(self) -> Dict[str, Any]:
        """GET /billing/summary."""
        r = self._get(f"{self._base}/billing/summary")
        _raise_for_response(r)
        return r.json()

    # ------------------------------------------------------------------
    # Chat completions
    # ------------------------------------------------------------------

    def chat_completion(
        self,
        model: str,
        messages: List[Dict[str, str]],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> Dict[str, Any]:
        """POST /chat/completions (stream=False)."""
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if temperature is not None:
            payload["temperature"] = temperature

        r = self._post(f"{self._base}/chat/completions", json=payload)
        _raise_for_response(r)
        return r.json()

    # ------------------------------------------------------------------
    # Jobs — estimate, cancel, metrics, extend-storage
    # ------------------------------------------------------------------

    def estimate_job(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """POST /jobs/estimate — get cost/ETA estimate for a potential job."""
        r = self._post(f"{self._base}/jobs/estimate", json=payload)
        _raise_for_response(r)
        return r.json()

    def cancel_job(self, job_id: str) -> Dict[str, Any]:
        """POST /jobs/{id}/cancel — cancel a running or queued job.

        Returns CancelResponse with consumed_cost_usd, final_invoice_usd, etc.
        Requires Firebase session (require_customer).
        """
        r = self._post(f"{self._base}/jobs/{job_id}/cancel")
        _raise_for_response(r)
        return r.json()

    def get_job_metrics(self, job_id: str) -> Dict[str, Any]:
        """GET /jobs/{id}/metrics — training metrics (loss curve, perplexity).

        Returns {available, loss_curve, final_val_loss, ...}.
        Requires Firebase session (require_customer).
        """
        r = self._get(f"{self._base}/jobs/{job_id}/metrics")
        _raise_for_response(r)
        return r.json()

    def extend_job_storage(self, job_id: str, additional_months: int) -> Dict[str, Any]:
        """POST /jobs/{id}/extend-storage — extend adapter retention.

        Returns {new_expires_at, charge_usd, stripe_invoice_id}.
        Requires Firebase session (require_customer).
        """
        r = self._post(
            f"{self._base}/jobs/{job_id}/extend-storage",
            json={"additional_months": additional_months},
        )
        _raise_for_response(r)
        return r.json()

    # ------------------------------------------------------------------
    # Setup card
    # ------------------------------------------------------------------

    def setup_card(self) -> Dict[str, Any]:
        """POST /jobs/setup-card — get Stripe Checkout URL to save card on file.

        Returns {url} pointing to a Stripe Checkout session in setup mode.
        Requires Firebase session (require_customer).
        """
        r = self._post(f"{self._base}/jobs/setup-card")
        _raise_for_response(r)
        return r.json()

    # ------------------------------------------------------------------
    # Dataset generation (Easy Mode)
    # ------------------------------------------------------------------

    def dataset_generate(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """POST /dataset/generate — AI-assisted dataset generation.

        Returns {sample, total, generation_id, input_tokens, output_tokens, daily_remaining}.
        Requires Firebase session (require_customer).
        """
        r = self._post(f"{self._base}/dataset/generate", json=payload)
        _raise_for_response(r)
        return r.json()

    def dataset_commit(self, generation_id: str) -> Dict[str, Any]:
        """POST /dataset/{generation_id}/commit — release full generated dataset.

        Returns {examples, task_type, total}.
        Requires Firebase session (require_customer).
        """
        r = self._post(f"{self._base}/dataset/{generation_id}/commit")
        _raise_for_response(r)
        return r.json()

    def dataset_upload_request(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """POST /jobs — request a signed upload URL for a BYO dataset.

        Submits a job in 'uploading' state and returns the signed GCS upload URL.
        This is the same as submit_job; callers use it to get the upload_url
        for a manual PUT without proceeding through the full job flow.
        Returns {job_id, upload_url, upload_method, upload_expires_at}.
        """
        r = self._post(f"{self._base}/jobs", json=payload)
        _raise_for_response(r)
        return r.json()

    def upload_dataset_signed(self, upload_url: str, file_path: Path) -> None:
        """PUT file bytes to a signed GCS URL with NO Authorization header.

        The signed URL embeds GCS credentials — do NOT forward the Bearer token.
        Streams the file to avoid loading large datasets into memory.
        Content-Type must match what the backend signed: application/x-ndjson.
        """
        # write=None: large datasets can exceed a flat 300s on slow uplinks.
        with httpx.Client(
            timeout=httpx.Timeout(connect=30.0, read=60.0, write=None, pool=10.0)
        ) as gcs_client:
            with file_path.open("rb") as fh:
                r = gcs_client.put(
                    upload_url,
                    content=fh,
                    headers={
                        "Content-Type": "application/x-ndjson",
                        "User-Agent": _USER_AGENT,
                    },
                )
        if r.status_code not in (200, 201):
            raise APIError(
                status=r.status_code,
                body=r.text,
                message=f"Dataset upload to GCS failed (HTTP {r.status_code}): {r.text[:500]}",
            )

    # ------------------------------------------------------------------
    # Inference — Playground (Tier 1)
    # ------------------------------------------------------------------

    def playground_create(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """POST /infer/playground — create a playground session.

        Returns {token_id, status, estimated_warmup_seconds}.
        Requires Firebase session (require_customer).
        """
        r = self._post(f"{self._base}/infer/playground", json=payload)
        _raise_for_response(r)
        return r.json()

    def playground_poll(self, token_id: str) -> Dict[str, Any]:
        """GET /infer/playground/{token_id} — poll playground session status.

        Returns PlaygroundTokenResponse shape.
        Requires Firebase session (require_customer).
        """
        r = self._get(f"{self._base}/infer/playground/{token_id}")
        _raise_for_response(r)
        return r.json()

    # ------------------------------------------------------------------
    # Inference — Endpoints (Tier 2)
    # ------------------------------------------------------------------

    def endpoints_deploy(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """POST /infer/endpoints — deploy an adapter to hosted inference.

        Returns {endpoint_id, job_id, status, display_name, inference_url, ...}.
        Requires Firebase session (require_customer).
        """
        r = self._post(f"{self._base}/infer/endpoints", json=payload)
        _raise_for_response(r)
        return r.json()

    def endpoints_list(self, limit: int = 20, cursor: Optional[str] = None) -> Dict[str, Any]:
        """GET /infer/endpoints — list deployed endpoints.

        Returns {endpoints: [...], next_cursor}.
        Requires Firebase session (require_customer).
        """
        params: Dict[str, Any] = {"limit": limit}
        if cursor:
            params["cursor"] = cursor
        r = self._get(f"{self._base}/infer/endpoints", params=params)
        _raise_for_response(r)
        return r.json()

    def endpoints_get(self, endpoint_id: str) -> Dict[str, Any]:
        """GET /infer/endpoints/{id} — endpoint status.

        Requires Firebase session (require_customer).
        """
        r = self._get(f"{self._base}/infer/endpoints/{endpoint_id}")
        _raise_for_response(r)
        return r.json()

    def endpoints_undeploy(self, endpoint_id: str) -> Dict[str, Any]:
        """POST /infer/endpoints/{id}/undeploy — stop a running endpoint.

        Returns {endpoint_id, status}.
        Requires Firebase session (require_customer).
        """
        r = self._post(f"{self._base}/infer/endpoints/{endpoint_id}/undeploy")
        _raise_for_response(r)
        return r.json()

    def endpoints_create_api_key(self, endpoint_id: str) -> Dict[str, Any]:
        """POST /infer/endpoints/{id}/api-keys — generate an endpoint API key.

        Returns {api_key, last_four, created_at}. The raw key is returned once.
        Requires Firebase session (require_customer).
        """
        r = self._post(f"{self._base}/infer/endpoints/{endpoint_id}/api-keys")
        _raise_for_response(r)
        return r.json()

    # ------------------------------------------------------------------
    # Account — me, preferences, export
    # ------------------------------------------------------------------

    def account_me(self) -> Dict[str, Any]:
        """GET /me — account summary.

        Returns MeResponse shape.
        Requires Firebase session (require_customer).
        """
        r = self._get(f"{self._base}/me")
        _raise_for_response(r)
        return r.json()

    def account_update_prefs(self, prefs: Dict[str, Any]) -> Dict[str, Any]:
        """PATCH /me/preferences — update notification preferences.

        prefs: dict with any subset of {job_completion_email, weekly_billing_email, product_updates_email}.
        Returns updated MeResponse.
        Requires Firebase session (require_customer).
        """
        r = self._patch(
            f"{self._base}/me/preferences",
            json={"notification_prefs": prefs},
        )
        _raise_for_response(r)
        return r.json()

    def account_export(self) -> Dict[str, Any]:
        """GET /me/export — GDPR data export.

        Returns JSON containing jobs, bonds_consumed, customer doc, prefs.
        Requires Firebase session (require_customer).

        N3: Uses a 120-second timeout (export compiles potentially large datasets).
        """
        r = self._get(f"{self._base}/me/export", timeout=120.0)
        _raise_for_response(r)
        return r.json()
