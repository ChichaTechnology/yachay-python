"""
Credential storage for the Yachay CLI.

The Firebase refresh token is stored exclusively in the OS keychain via
``keyring`` (service "yachay-cli").  The non-secret bits (uid, email,
id_token, expiry) live in the config-dir identity file managed by config.py.

keyring supports macOS Keychain, SecretService (Linux), Windows Credential
Locker, and falls back to a plaintext file in ~/ when no backend is
available (with a loud warning).  We emit that warning so the user knows
their refresh token is in plaintext, but we still proceed — CI environments
may need this.
"""

from __future__ import annotations

import os
import sys
from typing import Optional

import keyring
import keyring.errors

_SERVICE = "yachay-cli"
_REFRESH_TOKEN_KEY = "refresh_token:{uid}"


def _username(uid: str) -> str:
    return f"refresh_token:{uid}"


def store_refresh_token(uid: str, refresh_token: str) -> None:
    """Store *refresh_token* in the OS keychain under *uid*."""
    try:
        keyring.set_password(_SERVICE, _username(uid), refresh_token)
    except keyring.errors.KeyringError:
        # Catches NoKeyringError, InitError, and any other KeyringError subclass.
        # On headless Linux, InitError can cause a 120s hang without this guard.
        _warn_no_keyring()
        # Fall back: write to a restricted file in config dir
        _fallback_write(uid, refresh_token)


def get_refresh_token(uid: str) -> Optional[str]:
    """Retrieve the refresh token for *uid*, or None if not found."""
    try:
        return keyring.get_password(_SERVICE, _username(uid))
    except keyring.errors.KeyringError:
        _warn_no_keyring()
        return _fallback_read(uid)


def delete_refresh_token(uid: str) -> None:
    """Remove the refresh token for *uid* from the keychain."""
    try:
        keyring.delete_password(_SERVICE, _username(uid))
    except keyring.errors.KeyringError:
        pass
    _fallback_delete(uid)


# --------------------------------------------------------------------------
# Fallback for environments without a keychain backend
# --------------------------------------------------------------------------

def _warn_no_keyring() -> None:
    print(
        "Warning: no OS keychain backend found. "
        "Refresh token will be stored in a restricted file in ~/.config/yachay/. "
        "Install 'keyrings.alt' or configure a keychain backend for better security.",
        file=sys.stderr,
    )


def _fallback_path(uid: str):  # type: ignore[return]
    from .config import get_config_dir
    import stat
    p = get_config_dir() / f".rt_{uid}"
    return p


def _atomic_write_secret(path, content: str) -> None:
    """Write *content* to *path* so it is NEVER world-readable.

    Creates the tmp file with O_CREAT|O_WRONLY|O_TRUNC mode=0o600 (never
    world-readable even for an instant), then atomically replaces *path*.
    """
    tmp = path.with_suffix(".tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    fd = os.open(str(tmp), flags, 0o600)
    try:
        os.write(fd, content.encode("utf-8"))
    finally:
        os.close(fd)
    tmp.replace(path)


def _fallback_write(uid: str, token: str) -> None:
    p = _fallback_path(uid)
    _atomic_write_secret(p, token)


def _fallback_read(uid: str) -> Optional[str]:
    p = _fallback_path(uid)
    if p.exists():
        return p.read_text(encoding="utf-8").strip() or None
    return None


def _fallback_delete(uid: str) -> None:
    p = _fallback_path(uid)
    try:
        p.unlink()
    except FileNotFoundError:
        pass
