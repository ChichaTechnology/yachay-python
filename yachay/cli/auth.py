"""
Auth resolution and token-refresh logic for the Yachay CLI.

Precedence (highest to lowest):
  1. Explicit --api-key flag (passed as explicit_api_key)
  2. YACHAY_API_KEY environment variable
  3. Stored Firebase session (keychain refresh token + cached id_token)

resolve_auth() returns the value to use as the Authorization header
(i.e. "Bearer <token>").

Firebase token refresh:
  Uses POST https://securetoken.googleapis.com/v1/token to exchange the
  stored refresh token for a fresh id_token when the cached one is expired
  or within 5 minutes of expiry.
"""

from __future__ import annotations

import os
import time
from typing import Optional, Tuple

import httpx

from .config import clear_identity, load_identity, save_identity
from .credentials import delete_refresh_token, get_refresh_token, store_refresh_token

# Public condorbox Firebase web API key — this is the client-side key
# embedded in every Firebase JS app; safe to embed in source.
CONDORBOX_WEB_API_KEY = "AIzaSyBWoLMGZk7Zf39TILPYG1nB69xJxiXBX3s"

_SECURETOKEN_URL = "https://securetoken.googleapis.com/v1/token"

# Refresh if the token expires within 5 minutes
_REFRESH_BUFFER_SECONDS = 5 * 60


class SessionExpiredError(Exception):
    """Raised when the stored Firebase session cannot be refreshed."""


def resolve_auth(
    explicit_api_key: Optional[str] = None,
    *,
    http_client: Optional[httpx.Client] = None,
) -> Tuple[str, str]:
    """Return (auth_header_value, auth_mode).

    auth_header_value: the full Authorization header value, e.g. "Bearer yck_..."
    auth_mode: one of "api-key", "firebase"

    Raises:
        SessionExpiredError: if the stored Firebase session is expired and
            cannot be refreshed (user must run `yachay login`).
        RuntimeError: if no auth is available at all.
    """
    # 1. Explicit flag takes priority
    if explicit_api_key:
        return f"Bearer {explicit_api_key}", "api-key"

    # 2. Environment variable
    env_key = os.environ.get("YACHAY_API_KEY")
    if env_key:
        return f"Bearer {env_key}", "api-key"

    # 3. Stored Firebase session
    identity = load_identity()
    if identity is None:
        raise RuntimeError(
            "Not authenticated. Run `yachay login` or set YACHAY_API_KEY."
        )

    uid = identity["uid"]
    refresh_token = get_refresh_token(uid)
    if not refresh_token:
        raise RuntimeError(
            "Stored session is incomplete (no refresh token). Run `yachay login`."
        )

    id_token = identity["id_token"]
    id_token_expiry = identity["id_token_expiry"]

    # Refresh if expired or within buffer window
    if time.time() >= id_token_expiry - _REFRESH_BUFFER_SECONDS:
        id_token, refresh_token = _refresh_id_token(
            uid=uid,
            refresh_token=refresh_token,
            http_client=http_client,
        )
        # Persist refreshed token (expiry = now + 3600s)
        save_identity(
            uid=uid,
            email=identity["email"],
            id_token=id_token,
            id_token_expiry=time.time() + 3600,
        )
        store_refresh_token(uid, refresh_token)

    return f"Bearer {id_token}", "firebase"


def refresh_and_retry_auth(
    uid: str,
    email: str,
    refresh_token: str,
    http_client: Optional[httpx.Client] = None,
) -> str:
    """Attempt a token refresh after a 401; return new id_token.

    On success, persists the new tokens. On failure raises SessionExpiredError.
    """
    new_id_token, new_refresh_token = _refresh_id_token(
        uid=uid,
        refresh_token=refresh_token,
        http_client=http_client,
    )
    save_identity(
        uid=uid,
        email=email,
        id_token=new_id_token,
        id_token_expiry=time.time() + 3600,
    )
    store_refresh_token(uid, new_refresh_token)
    return new_id_token


def _refresh_id_token(
    uid: str,
    refresh_token: str,
    http_client: Optional[httpx.Client] = None,
) -> Tuple[str, str]:
    """POST to securetoken endpoint; return (id_token, refresh_token).

    Raises SessionExpiredError on failure.
    """
    payload = {
        "grant_type": "refresh_token",
        "refresh_token": refresh_token,
    }

    close_after = False
    if http_client is None:
        http_client = httpx.Client(timeout=15.0)
        close_after = True

    try:
        response = http_client.post(
            _SECURETOKEN_URL,
            data=payload,
            headers={"X-Goog-Api-Key": CONDORBOX_WEB_API_KEY},
        )
    except httpx.RequestError as exc:
        raise SessionExpiredError(
            f"Network error refreshing session: {exc}. "
            "Check your internet connection or run `yachay login`."
        ) from exc
    finally:
        if close_after:
            http_client.close()

    if response.status_code != 200:
        raise SessionExpiredError(
            "Your session has expired or been revoked. Run `yachay login` to sign in again."
        )

    data = response.json()
    new_id_token = data.get("id_token")
    new_refresh_token = data.get("refresh_token", refresh_token)

    if not new_id_token:
        raise SessionExpiredError(
            "Token refresh returned no id_token. Run `yachay login`."
        )

    return new_id_token, new_refresh_token


def clear_session() -> None:
    """Remove all stored session data (called on logout)."""
    identity = load_identity()
    if identity:
        delete_refresh_token(identity["uid"])
    clear_identity()


def get_stored_identity():
    """Return the stored identity dict or None."""
    return load_identity()
