"""
yachay login / logout / auth status / whoami commands.
"""

from __future__ import annotations

import base64
import hmac
import json
import secrets
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Dict, Optional
from urllib.parse import parse_qs, urlparse

import httpx
import typer
from rich.console import Console
from rich.table import Table

from ..auth import (
    CONDORBOX_WEB_API_KEY,
    SessionExpiredError,
    clear_session,
    get_stored_identity,
    resolve_auth,
)
from ..config import get_api_url, save_identity
from ..credentials import store_refresh_token

console = Console()
err_console = Console(stderr=True)

# Public condorbox Firebase config (client-side values, safe to embed)
_FIREBASE_CONFIG = {
    "apiKey": CONDORBOX_WEB_API_KEY,
    "authDomain": "condorbox.ai",
    "projectId": "condorbox",
    "storageBucket": "condorbox.firebasestorage.app",
    "messagingSenderId": "605286074002",
    "appId": "1:605286074002:web:74004087797aaa49a6c84b",
}

_CONDORBOX_AUTH_URL = "https://condorbox.ai/cli-auth"
_GLOBAL_LOGOUT_URL = (
    "https://us-central1-condorbox.cloudfunctions.net/condorbox-api-globalLogout"
)

# HTML served to the browser at GET /callback — state is injected server-side
_CALLBACK_HTML_TEMPLATE = """\
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Yachay CLI — Sign In</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      display: flex; align-items: center; justify-content: center;
      min-height: 100vh; margin: 0; background: #0f172a; color: #f1f5f9;
    }}
    .card {{
      text-align: center; max-width: 420px; padding: 2rem;
      background: #1e293b; border-radius: 12px;
      box-shadow: 0 4px 32px rgba(0,0,0,0.4);
    }}
    h1 {{ font-size: 1.5rem; margin-bottom: 0.5rem; color: #7c3aed; }}
    p {{ color: #94a3b8; line-height: 1.6; }}
    .status {{ font-size: 1.25rem; margin: 1.5rem 0; }}
    .ok {{ color: #10b981; }}
    .err {{ color: #f43f5e; }}
  </style>
</head>
<body>
  <div class="card">
    <h1>Yachay CLI</h1>
    <div class="status" id="status">Signing you in&hellip;</div>
    <p id="msg">Please wait while we complete authentication.</p>
  </div>
  <script type="module">
    // Firebase public config (client-side, non-secret)
    const firebaseConfig = {firebase_config};
    const EXPECTED_STATE = {expected_state_json};
    const TOKEN_ENDPOINT = {token_endpoint_json};
    const CANCEL_ENDPOINT = {cancel_endpoint_json};

    import {{ initializeApp }} from "https://www.gstatic.com/firebasejs/10.12.0/firebase-app.js";
    import {{ getAuth, signInWithCustomToken }}
      from "https://www.gstatic.com/firebasejs/10.12.0/firebase-auth.js";

    const app = initializeApp(firebaseConfig);
    const auth = getAuth(app);

    // A3: helper to signal failure back to the CLI via the /cancel endpoint.
    // Item 18b: include EXPECTED_STATE so the server can verify the cancel
    // request comes from the page that opened with this state token.
    async function signalFailure(reason) {{
      try {{
        await fetch(CANCEL_ENDPOINT, {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ reason, state: EXPECTED_STATE }}),
        }});
      }} catch (_) {{
        // best-effort — if the fetch fails the CLI will time out
      }}
    }}

    async function run() {{
      const statusEl = document.getElementById("status");
      const msgEl = document.getElementById("msg");

      // Parse URL params + hash
      const params = new URLSearchParams(location.search);
      const hashParams = new URLSearchParams(location.hash.slice(1));

      // Scrub hash immediately (state already validated server-side via expected_state)
      history.replaceState(null, "", location.pathname + location.search);

      const state = params.get("state");
      const customToken = hashParams.get("ct");
      const exp = hashParams.get("exp");

      if (!state || state !== EXPECTED_STATE) {{
        statusEl.className = "status err";
        statusEl.textContent = "State mismatch — possible CSRF attempt.";
        msgEl.textContent = "Please close this tab and try `yachay login` again.";
        await signalFailure("state_mismatch");
        return;
      }}

      // A2: enforce the expiry embedded in the fragment — a 5-minute window.
      // Without this check a stolen/reused link could be replayed indefinitely.
      // Fail SAFE: treat missing or non-numeric exp as expired.
      const expNum = exp ? parseInt(exp, 10) : NaN;
      if (isNaN(expNum) || (Date.now() / 1000) > expNum) {{
        statusEl.className = "status err";
        statusEl.textContent = "Authorization link expired";
        msgEl.textContent = "This link is more than 5 minutes old. "
          + "Close this tab and run `yachay login` again.";
        await signalFailure("expired");
        return;
      }}

      if (!customToken) {{
        statusEl.className = "status err";
        statusEl.textContent = "No token received.";
        msgEl.textContent = "The sign-in page did not return a token. "
          + "Please close this tab and try again.";
        await signalFailure("no_token");
        return;
      }}

      try {{
        const credential = await signInWithCustomToken(auth, customToken);
        const user = credential.user;
        const idToken = await user.getIdToken();
        const userJson = user.toJSON();
        const refreshToken = user.refreshToken
          || (userJson.stsTokenManager && userJson.stsTokenManager.refreshToken);

        const body = {{
          idToken,
          refreshToken,
          uid: user.uid,
          email: user.email || userJson.email || "",
          state,
        }};

        const response = await fetch(TOKEN_ENDPOINT, {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify(body),
        }});

        if (!response.ok) {{
          throw new Error("Token POST failed: " + response.status);
        }}

        statusEl.className = "status ok";
        statusEl.textContent = "✓ You’re signed in to the Yachay CLI";
        msgEl.textContent = "You can close this tab and return to your terminal.";
      }} catch (err) {{
        statusEl.className = "status err";
        statusEl.textContent = "Sign-in failed";
        msgEl.textContent = String(err);
        await signalFailure("sign_in_error");
      }}
    }}

    run();
  </script>
</body>
</html>
"""

# Success + error pages served after the token POST
_SUCCESS_RESPONSE = (
    b'{"ok": true}'
)
_ERROR_RESPONSE = (
    b'{"ok": false}'
)

# Timeout for waiting for the browser callback
_CALLBACK_TIMEOUT_SECONDS = 120


def _build_callback_html(
    expected_state: str,
    token_endpoint: str,
    cancel_endpoint: str,
) -> str:
    return _CALLBACK_HTML_TEMPLATE.format(
        firebase_config=json.dumps(_FIREBASE_CONFIG),
        expected_state_json=json.dumps(expected_state),
        token_endpoint_json=json.dumps(token_endpoint),
        cancel_endpoint_json=json.dumps(cancel_endpoint),
    )


class _CallbackData:
    """Shared state between the HTTP handler and the main thread."""

    def __init__(self, expected_state: str, callback_html: str) -> None:
        self.expected_state = expected_state
        self.callback_html = callback_html
        self.received_tokens: Optional[Dict[str, Any]] = None
        # A3: error_reason is set by /cancel to signal browser-side failure to
        # the CLI so the serve loop can exit promptly instead of timing out.
        self.error_reason: Optional[str] = None
        self.done_event = threading.Event()


class _CallbackHandler(BaseHTTPRequestHandler):
    """One-shot HTTP handler for the CLI auth loopback server."""

    callback_data: _CallbackData  # set by the factory

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Suppress default access logs
        pass

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path != "/callback":
            self._send(404, b"Not found")
            return
        html = self.callback_data.callback_html.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html)))
        # A1: widen connect-src to allow Firebase Auth HTTPS calls
        # (identitytoolkit.googleapis.com for signInWithCustomToken,
        #  securetoken.googleapis.com for token refresh) — without these
        # Firefox and strict-CSP browsers block the fetch() and login fails.
        # Include the ephemeral port so the browser permits fetch() to the
        # loopback /token and /cancel endpoints (P0 bug fix).
        bound_port = self.server.server_address[1]
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none';"
            " script-src 'self' 'unsafe-inline' https://www.gstatic.com;"
            f" connect-src http://127.0.0.1:{bound_port}"
            " https://identitytoolkit.googleapis.com"
            " https://securetoken.googleapis.com;"
            " style-src 'unsafe-inline'",
        )
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(html)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)

        # A3: /cancel — browser signals that sign-in failed (expired link,
        # signInWithCustomToken error, state mismatch).  Verify state to
        # prevent a local process from aborting the login flow; we persist
        # nothing and set the done_event with an error so the CLI can exit
        # promptly.
        if parsed.path == "/cancel":
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length)
            try:
                data = json.loads(body)
                reason = data.get("reason", "browser_error")
                cancel_state = data.get("state") or ""
            except (ValueError, TypeError):
                reason = "browser_error"
                cancel_state = ""
            # Item 18b: verify state on /cancel to prevent a local process from
            # aborting the login by guessing the cancel endpoint.
            if not hmac.compare_digest(cancel_state, self.callback_data.expected_state):
                self._send(403, b'{"error": "state mismatch"}')
                return
            self.callback_data.error_reason = reason
            self._send(200, b'{"ok": true}')
            self.wfile.flush()
            # Signal main thread; server_close() is called only from the serve loop
            self.callback_data.done_event.set()
            return

        if parsed.path != "/token":
            self._send(404, b"Not found")
            return

        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)
        try:
            data = json.loads(body)
        except (ValueError, TypeError):
            self._send(400, b'{"error": "invalid json"}')
            return

        required = {"idToken", "refreshToken", "uid", "email", "state"}
        if not required.issubset(data.keys()):
            self._send(400, b'{"error": "missing fields"}')
            return

        # Server-side state verification (CSRF guard — do NOT skip even though
        # the JS also checks it client-side; the server is the trust boundary).
        # Use hmac.compare_digest to prevent timing-based CSRF oracle attacks.
        incoming_state = data.get("state") or ""
        if not hmac.compare_digest(incoming_state, self.callback_data.expected_state):
            self._send(403, b'{"error": "state mismatch"}')
            return

        # Persist credentials — store refresh_token BEFORE id_token so a
        # keychain failure doesn't leave a usable id_token on disk with no
        # way to refresh it (item 14 fix).
        uid = data["uid"]
        email = data["email"]
        id_token = data["idToken"]
        refresh_token = data["refreshToken"]

        # Item 18e: lightweight defence-in-depth — decode JWT payload (no
        # signature check; Firebase SDK already verified signature) and reject
        # tokens that are not audience "condorbox" or that are already expired.
        try:
            _parts = id_token.split(".")
            if len(_parts) >= 2:
                _padded = _parts[1] + "=" * (-len(_parts[1]) % 4)
                _claims = json.loads(base64.urlsafe_b64decode(_padded))
                _aud = _claims.get("aud")
                _exp_ts = _claims.get("exp")
                if _aud != "condorbox":
                    self._send(403, b'{"error": "wrong audience"}')
                    return
                if isinstance(_exp_ts, (int, float)) and time.time() > _exp_ts:
                    self._send(403, b'{"error": "token expired"}')
                    return
        except Exception:
            # If we can't decode, allow through (Firebase SDK already checked)
            pass

        store_refresh_token(uid, refresh_token)
        save_identity(
            uid=uid,
            email=email,
            id_token=id_token,
            id_token_expiry=time.time() + 3600,
        )

        self.callback_data.received_tokens = data
        self._send(200, _SUCCESS_RESPONSE)
        self.wfile.flush()
        # Signal the main thread; server_close() is called only from the serve loop
        self.callback_data.done_event.set()

    def _send(self, status: int, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _make_handler_class(data: _CallbackData) -> type:
    """Return a _CallbackHandler subclass with callback_data injected."""

    class Handler(_CallbackHandler):
        callback_data = data

    return Handler


def _build_authorize_url(state: str, callback_url: str) -> str:
    """Build the URL to open in the browser."""
    from urllib.parse import urlencode
    params = urlencode({"state": state, "callback": callback_url})
    return f"{_CONDORBOX_AUTH_URL}?{params}"


# --------------------------------------------------------------------------
# Login command
# --------------------------------------------------------------------------

def cmd_login() -> None:
    """Authenticate with Yachay via condorbox.ai."""
    state = secrets.token_urlsafe(32)

    # Build a temporary placeholder so _CallbackData can be constructed before
    # the real port is known.  The actual HTML (with the real port) is
    # assembled after the server binds.
    shared_placeholder = _CallbackData(expected_state=state, callback_html="")
    handler_class = _make_handler_class(shared_placeholder)

    # Bind directly on port 0 — the OS assigns a free port atomically,
    # eliminating the TOCTOU race of a probe socket (C1 fix).
    server = HTTPServer(("127.0.0.1", 0), handler_class)
    port = server.server_address[1]

    callback_url = f"http://127.0.0.1:{port}/callback"
    token_endpoint = f"http://127.0.0.1:{port}/token"
    cancel_endpoint = f"http://127.0.0.1:{port}/cancel"
    authorize_url = _build_authorize_url(state, callback_url)
    callback_html = _build_callback_html(state, token_endpoint, cancel_endpoint)

    # Inject the real callback HTML now that the port is known
    shared_placeholder.callback_html = callback_html
    shared = shared_placeholder
    server.timeout = 2.0  # check done_event every 2 s

    console.print(
        f"\n[bold]Opening your browser to sign in...[/bold]\n"
        f"If it doesn't open automatically, visit:\n  [cyan]{authorize_url}[/cyan]\n"
    )

    webbrowser.open(authorize_url)

    deadline = time.monotonic() + _CALLBACK_TIMEOUT_SECONDS

    def serve_until_done() -> None:
        try:
            while not shared.done_event.is_set() and time.monotonic() < deadline:
                try:
                    server.handle_request()
                except OSError:
                    # Socket closed (e.g. after done_event was set and the
                    # next handle_request() call finds a closed fd).
                    break
        finally:
            server.server_close()

    t = threading.Thread(target=serve_until_done, daemon=True)
    t.start()

    # Wait in the main thread
    completed = shared.done_event.wait(timeout=_CALLBACK_TIMEOUT_SECONDS + 1)
    t.join(timeout=5)

    # A3: distinguish browser-signalled error, timeout, and success.
    # Check received_tokens FIRST — a populated token state with a coincident
    # error_reason should be treated as success (creds already persisted).
    if not completed or shared.received_tokens is None:
        # Only show browser error if there were no tokens
        if completed and shared.error_reason is not None:
            reason = shared.error_reason
            if reason == "expired":
                err_console.print(
                    "[red]Error:[/red] Authorization link expired. "
                    "Run `yachay login` again to get a fresh link."
                )
            else:
                err_console.print(
                    f"[red]Error:[/red] Sign-in failed in browser (reason: {reason}). "
                    "Please run `yachay login` again."
                )
        else:
            err_console.print(
                "[red]Error:[/red] Login timed out after "
                f"{_CALLBACK_TIMEOUT_SECONDS}s. Please try `yachay login` again."
            )
        raise typer.Exit(code=1)

    email = shared.received_tokens.get("email", "")
    console.print(f"[green]Logged in as[/green] [bold]{email}[/bold]")


# --------------------------------------------------------------------------
# Logout command
# --------------------------------------------------------------------------

def cmd_logout() -> None:
    """Sign out and revoke the stored session."""
    identity = get_stored_identity()
    if identity is None:
        console.print("You are not currently logged in.")
        return

    id_token = identity.get("id_token")
    if id_token:
        # Best-effort server-side revocation
        try:
            with httpx.Client(timeout=10.0) as http:
                resp = http.post(
                    _GLOBAL_LOGOUT_URL,
                    headers={
                        "Authorization": f"Bearer {id_token}",
                        "Content-Type": "application/json",
                    },
                    json={},
                )
            if resp.status_code != 200:
                err_console.print(
                    f"[yellow]Warning:[/yellow] Server-side revocation returned HTTP "
                    f"{resp.status_code} — session may still be active on the server. "
                    "Local credentials will still be cleared."
                )
        except Exception:
            err_console.print(
                "[yellow]Warning:[/yellow] Could not reach the server to revoke the session "
                "(continuing with local logout)."
            )

    clear_session()
    console.print("[green]Logged out.[/green]")


# --------------------------------------------------------------------------
# Auth status / whoami command
# --------------------------------------------------------------------------

def cmd_auth_status(
    json_output: bool = False,
    explicit_api_key: Optional[str] = None,
) -> None:
    """Show current authentication status."""
    env_key = __import__("os").environ.get("YACHAY_API_KEY")

    try:
        auth_header, mode = resolve_auth(explicit_api_key=explicit_api_key)
        authenticated = True
    except (RuntimeError, SessionExpiredError):
        auth_header = None
        mode = "not-logged-in"
        authenticated = False

    identity = get_stored_identity()
    email = None
    uid = None
    if identity:
        email = identity.get("email")
        uid = identity.get("uid")

    # When using api-key, surface email/uid from env/flag context if available
    if mode == "api-key" and explicit_api_key:
        email = email or "(API key — email not available)"
    elif mode == "api-key" and env_key:
        email = email or "(API key — email not available)"

    api_url = get_api_url()

    if json_output:
        data = {
            "authenticated": authenticated,
            "mode": mode,
            "email": email,
            "uid": uid,
            "api_url": api_url,
        }
        console.print_json(json.dumps(data))
        return

    table = Table(title="Yachay CLI Auth Status", show_header=False)
    table.add_column("Key", style="dim")
    table.add_column("Value")

    status_str = (
        "[green]authenticated[/green]"
        if authenticated
        else "[red]not logged in[/red]"
    )
    table.add_row("Status", status_str)
    table.add_row("Mode", mode)
    table.add_row("Email", email or "[dim]—[/dim]")
    table.add_row("UID", uid or "[dim]—[/dim]")
    table.add_row("API URL", api_url)

    console.print(table)

    if not authenticated:
        console.print(
            "\nRun [bold]yachay login[/bold] to authenticate, or set [bold]YACHAY_API_KEY[/bold]."
        )
        import typer as _typer
        raise _typer.Exit(code=1)
