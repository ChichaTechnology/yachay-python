"""
Config directory and settings management for the Yachay CLI.

Non-secret settings live in ~/.config/yachay/config.json (mode 0600).
Secret credentials (refresh token) live in the OS keychain via keyring.

identity.json (mode 0600) caches a short-lived (<=1h) id_token bearer token
plus uid/email/expiry, deliberately disk-cached for the token lifetime.
The long-lived refresh token never touches this file — it lives in the keychain
only (see credentials.py).
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from typing import Any, Dict, Optional


def _atomic_write_secret(path: Path, content: str) -> None:
    """Write *content* to *path* so it is NEVER world-readable.

    Creates the tmp file with O_CREAT|O_WRONLY|O_TRUNC mode=0o600 (never
    world-readable even for an instant), then atomically replaces *path*.
    """
    tmp = path.with_suffix(path.suffix + ".tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    fd = os.open(str(tmp), flags, 0o600)
    try:
        os.write(fd, content.encode("utf-8"))
    finally:
        os.close(fd)
    tmp.replace(path)


# Default API URL — must match _client.py's _DEFAULT_BASE_URL
DEFAULT_API_URL = "https://api.yachaymodels.com/v1"
DEFAULT_OUTPUT_FORMAT = "table"


def _config_dir() -> Path:
    """Return the Yachay config directory, honouring XDG_CONFIG_HOME."""
    xdg = os.environ.get("XDG_CONFIG_HOME")
    if xdg:
        base = Path(xdg)
    else:
        base = Path.home() / ".config"
    return base / "yachay"


def get_config_dir() -> Path:
    """Return the config directory, creating it (mode 0700) if needed."""
    d = _config_dir()
    d.mkdir(parents=True, exist_ok=True)
    # Ensure the directory itself is private
    d.chmod(0o700)
    return d


def _config_path() -> Path:
    return get_config_dir() / "config.json"


def _write_config(data: Dict[str, Any]) -> None:
    """Write *data* to config.json with mode 0600, never world-readable."""
    path = _config_path()
    _atomic_write_secret(path, json.dumps(data, indent=2))


def _read_config() -> Dict[str, Any]:
    """Read config.json; return empty dict if missing or malformed."""
    path = _config_path()
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------


def get_setting(key: str, default: Any = None) -> Any:
    """Return a single setting value by key."""
    return _read_config().get(key, default)


def set_setting(key: str, value: Any) -> None:
    """Persist a single setting; merges with existing config."""
    data = _read_config()
    data[key] = value
    _write_config(data)


def get_api_url() -> str:
    """Return the configured API URL.

    Precedence:
      1. YACHAY_API_BASE environment variable
      2. api_url in ~/.config/yachay/config.json
      3. Built-in default (https://api.yachaymodels.com/v1)

    The value is expected to include the /v1 path component, matching the
    production default, so a staging override would be e.g.
    https://staging-api.yachaymodels.com/v1.
    """
    env_base = os.environ.get("YACHAY_API_BASE")
    if env_base:
        return env_base.rstrip("/")
    return get_setting("api_url", DEFAULT_API_URL)


def get_output_format() -> str:
    """Return the configured default output format (table|json)."""
    return get_setting("output_format", DEFAULT_OUTPUT_FORMAT)


# --------------------------------------------------------------------------
# Cached identity (non-secret: uid, email, id_token, id_token_expiry)
# NEVER write the refresh token here — that goes to keyring.
# --------------------------------------------------------------------------

_IDENTITY_FILE = "identity.json"


def _identity_path() -> Path:
    return get_config_dir() / _IDENTITY_FILE


def save_identity(
    uid: str,
    email: str,
    id_token: str,
    id_token_expiry: float,  # Unix timestamp
) -> None:
    """Persist non-secret identity fields at mode 0600, never world-readable."""
    path = _identity_path()
    data = {
        "uid": uid,
        "email": email,
        "id_token": id_token,
        "id_token_expiry": id_token_expiry,
    }
    _atomic_write_secret(path, json.dumps(data, indent=2))


def load_identity() -> Optional[Dict[str, Any]]:
    """Return saved identity dict, or None if missing/malformed."""
    path = _identity_path()
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        # Require all keys to be present
        if all(k in data for k in ("uid", "email", "id_token", "id_token_expiry")):
            return data
        return None
    except (json.JSONDecodeError, OSError):
        return None


def clear_identity() -> None:
    """Remove the cached identity file."""
    path = _identity_path()
    try:
        path.unlink()
    except FileNotFoundError:
        pass
