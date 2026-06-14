"""
Tests for the login loopback server logic.

We test:
- _build_authorize_url: URL construction (state + callback in params)
- _CallbackData: shared state container
- _CallbackHandler POST /token: state validation + credential storage
- Browser-open + full E2E is deferred (can't run a browser in tests)
"""

from __future__ import annotations

import json
import time
from io import BytesIO
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from yachay.cli.commands.auth_cmds import (
    _CallbackData,
    _build_authorize_url,
    _build_callback_html,
    _CONDORBOX_AUTH_URL,
    _make_handler_class,
)


# ---------------------------------------------------------------------------
# _build_authorize_url
# ---------------------------------------------------------------------------

class TestBuildAuthorizeUrl:
    def test_contains_condorbox_base(self) -> None:
        url = _build_authorize_url("my-state", "http://127.0.0.1:12345/callback")
        assert _CONDORBOX_AUTH_URL in url or "condorbox.ai/cli-auth" in url

    def test_contains_state_param(self) -> None:
        url = _build_authorize_url("test_state_xyz", "http://127.0.0.1:12345/callback")
        assert "state=test_state_xyz" in url

    def test_contains_callback_param(self) -> None:
        url = _build_authorize_url("s", "http://127.0.0.1:9999/callback")
        assert "callback=" in url
        # URL-encoded form
        assert "127.0.0.1" in url
        assert "9999" in url

    def test_callback_is_loopback(self) -> None:
        url = _build_authorize_url("s", "http://127.0.0.1:0/callback")
        assert "127.0.0.1" in url

    def test_state_is_in_url(self) -> None:
        state = "super_secret_state_42"
        url = _build_authorize_url(state, "http://127.0.0.1:8000/callback")
        assert state in url


# ---------------------------------------------------------------------------
# _build_callback_html
# ---------------------------------------------------------------------------

class TestBuildCallbackHtml:
    _CANCEL = "http://127.0.0.1:9000/cancel"

    def test_contains_expected_state(self) -> None:
        html = _build_callback_html("my_state", "http://127.0.0.1:9000/token", self._CANCEL)
        assert "my_state" in html

    def test_contains_token_endpoint(self) -> None:
        html = _build_callback_html("s", "http://127.0.0.1:9000/token", self._CANCEL)
        assert "http://127.0.0.1:9000/token" in html

    def test_contains_firebase_config(self) -> None:
        html = _build_callback_html("s", "http://127.0.0.1:9000/token", self._CANCEL)
        assert "condorbox" in html
        assert "firebase" in html.lower()

    def test_scrubs_hash(self) -> None:
        html = _build_callback_html("s", "http://127.0.0.1:9000/token", self._CANCEL)
        assert "history.replaceState" in html

    def test_state_mismatch_shown(self) -> None:
        html = _build_callback_html("s", "http://127.0.0.1:9000/token", self._CANCEL)
        assert "State mismatch" in html or "mismatch" in html.lower()

    def test_contains_cancel_endpoint(self) -> None:
        """A3: cancel endpoint URL must appear in the HTML so the browser can POST to it."""
        html = _build_callback_html("s", "http://127.0.0.1:9000/token", self._CANCEL)
        assert self._CANCEL in html


# ---------------------------------------------------------------------------
# _CallbackData
# ---------------------------------------------------------------------------

class TestCallbackData:
    def test_initial_state(self) -> None:
        data = _CallbackData("my-state", "<html/>")
        assert data.expected_state == "my-state"
        assert data.received_tokens is None
        # A3: field renamed from 'error' to 'error_reason' to distinguish cancel vs timeout
        assert data.error_reason is None
        assert not data.done_event.is_set()

    def test_done_event_can_be_set(self) -> None:
        data = _CallbackData("s", "<html/>")
        data.done_event.set()
        assert data.done_event.is_set()


# ---------------------------------------------------------------------------
# _CallbackHandler POST /token
# ---------------------------------------------------------------------------

class _FakeSocket:
    """Minimal socket stub for BaseHTTPRequestHandler."""

    def __init__(self, request_bytes: bytes):
        self._buf = BytesIO(request_bytes)
        self._sent = BytesIO()

    def makefile(self, mode: str, *args, **kwargs):
        if "r" in mode:
            return BytesIO(self._buf.read())
        return self._sent

    def sendall(self, data: bytes) -> None:
        self._sent.write(data)


def _make_post_request(path: str, body: dict) -> bytes:
    body_bytes = json.dumps(body).encode()
    request = (
        f"POST {path} HTTP/1.1\r\n"
        f"Host: 127.0.0.1\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(body_bytes)}\r\n"
        f"\r\n"
    ).encode() + body_bytes
    return request


def _invoke_handler(path: str, body: dict, shared: _CallbackData):
    """Invoke the POST handler with a fake request and return the shared state."""
    Handler = _make_handler_class(shared)

    request_bytes = _make_post_request(path, body)

    class _FakeConnection:
        def __init__(self):
            self._buf = BytesIO(request_bytes)
            self._out = BytesIO()

        def makefile(self, mode: str, *args, **kwargs):
            if "r" in mode:
                return BytesIO(request_bytes)
            return self._out

        def sendall(self, data: bytes) -> None:
            self._out.write(data)

        def getpeername(self):
            return ("127.0.0.1", 12345)

    conn = _FakeConnection()
    server = MagicMock()
    handler = Handler.__new__(Handler)
    handler.connection = conn
    handler.rfile = BytesIO(request_bytes)
    handler.request = conn
    handler.client_address = ("127.0.0.1", 12345)
    handler.server = server
    handler.headers = MagicMock()
    handler.headers.get = lambda k, d=None: {
        "Content-Length": str(len(json.dumps(body).encode())),
        "Content-Type": "application/json",
    }.get(k, d)
    handler.path = path
    handler.rfile = BytesIO(json.dumps(body).encode())

    # Capture response
    response_bytes = BytesIO()
    handler.wfile = response_bytes
    handler.wfile.write = response_bytes.write

    def mock_send_response(code):
        handler._response_code = code

    def mock_send_header(k, v):
        pass

    def mock_end_headers():
        pass

    handler.send_response = mock_send_response
    handler.send_header = mock_send_header
    handler.end_headers = mock_end_headers

    return handler


class TestCallbackHandlerToken:
    def test_valid_token_post_stores_credentials(self) -> None:
        shared = _CallbackData("state-abc", "<html/>")
        # C2 fix: state is now required in the POST body
        body = {
            "idToken": "id-tok",
            "refreshToken": "rt-tok",
            "uid": "uid-1",
            "email": "test@example.com",
            "state": "state-abc",
        }

        handler = _invoke_handler("/token", body, shared)

        with patch("yachay.cli.commands.auth_cmds.save_identity") as mock_save:
            with patch("yachay.cli.commands.auth_cmds.store_refresh_token") as mock_store:
                handler.do_POST()

        mock_save.assert_called_once_with(
            uid="uid-1",
            email="test@example.com",
            id_token="id-tok",
            id_token_expiry=pytest.approx(time.time() + 3600, abs=5),
        )
        mock_store.assert_called_once_with("uid-1", "rt-tok")

    def test_valid_token_post_sets_done_event(self) -> None:
        shared = _CallbackData("state-abc", "<html/>")
        body = {
            "idToken": "id-tok",
            "refreshToken": "rt-tok",
            "uid": "uid-1",
            "email": "test@example.com",
            "state": "state-abc",
        }
        handler = _invoke_handler("/token", body, shared)
        with patch("yachay.cli.commands.auth_cmds.save_identity"):
            with patch("yachay.cli.commands.auth_cmds.store_refresh_token"):
                handler.do_POST()
        assert shared.done_event.is_set()

    def test_valid_token_post_stores_received_tokens(self) -> None:
        shared = _CallbackData("state-abc", "<html/>")
        body = {
            "idToken": "id-tok",
            "refreshToken": "rt-tok",
            "uid": "uid-1",
            "email": "test@example.com",
            "state": "state-abc",
        }
        handler = _invoke_handler("/token", body, shared)
        with patch("yachay.cli.commands.auth_cmds.save_identity"):
            with patch("yachay.cli.commands.auth_cmds.store_refresh_token"):
                handler.do_POST()
        assert shared.received_tokens is not None
        assert shared.received_tokens["uid"] == "uid-1"

    def test_valid_token_post_closes_server(self) -> None:
        """C3 fix: after a successful POST the server socket is closed (single-use).

        Item 13 (loopback server race): server_close() was moved from the handler
        to serve_until_done()'s finally block to prevent double-close races.
        The handler signals completion via shared.received_tokens; the caller
        is responsible for cleanup. So server_close must NOT be called by the handler.
        """
        shared = _CallbackData("state-abc", "<html/>")
        body = {
            "idToken": "id-tok",
            "refreshToken": "rt-tok",
            "uid": "uid-1",
            "email": "test@example.com",
            "state": "state-abc",
        }
        handler = _invoke_handler("/token", body, shared)
        with patch("yachay.cli.commands.auth_cmds.save_identity"):
            with patch("yachay.cli.commands.auth_cmds.store_refresh_token"):
                handler.do_POST()
        # After item 13: server_close is called by serve_until_done() finally block,
        # NOT by the handler itself (prevents double-close race).
        handler.server.server_close.assert_not_called()
        # The shared state signals completion so serve_until_done() can exit.
        assert shared.received_tokens is not None

    def test_state_mismatch_returns_403_and_no_persist(self) -> None:
        """C2 fix: server rejects POSTs whose state field doesn't match expected_state."""
        shared = _CallbackData("state-abc", "<html/>")
        body = {
            "idToken": "id-tok",
            "refreshToken": "rt-tok",
            "uid": "uid-1",
            "email": "test@example.com",
            "state": "WRONG-STATE",
        }
        handler = _invoke_handler("/token", body, shared)

        with patch("yachay.cli.commands.auth_cmds.save_identity") as mock_save:
            with patch("yachay.cli.commands.auth_cmds.store_refresh_token") as mock_store:
                handler.do_POST()

        assert handler._response_code == 403
        mock_save.assert_not_called()
        mock_store.assert_not_called()
        assert not shared.done_event.is_set()

    def test_missing_state_field_returns_400(self) -> None:
        """C2 fix: state is a required field; omitting it returns 400."""
        shared = _CallbackData("state-abc", "<html/>")
        # No "state" key — should fail the required-fields check
        body = {
            "idToken": "id-tok",
            "refreshToken": "rt-tok",
            "uid": "uid-1",
            "email": "test@example.com",
        }
        handler = _invoke_handler("/token", body, shared)

        with patch("yachay.cli.commands.auth_cmds.save_identity") as mock_save:
            with patch("yachay.cli.commands.auth_cmds.store_refresh_token") as mock_store:
                handler.do_POST()

        assert handler._response_code == 400
        mock_save.assert_not_called()
        mock_store.assert_not_called()

    def test_missing_fields_returns_400(self) -> None:
        shared = _CallbackData("state-abc", "<html/>")
        body = {"idToken": "x"}  # missing required fields including state
        handler = _invoke_handler("/token", body, shared)

        with patch("yachay.cli.commands.auth_cmds.save_identity") as mock_save:
            with patch("yachay.cli.commands.auth_cmds.store_refresh_token") as mock_store:
                handler.do_POST()

        mock_save.assert_not_called()
        mock_store.assert_not_called()
        assert handler._response_code == 400

    def test_wrong_path_returns_404(self) -> None:
        shared = _CallbackData("state-abc", "<html/>")
        body = {}
        handler = _invoke_handler("/wrong", body, shared)
        handler.do_POST()
        assert handler._response_code == 404


class TestCallbackHandlerGet:
    def test_callback_path_returns_200(self) -> None:
        shared = _CallbackData("state-abc", "<html><body>test</body></html>")
        body = {}
        handler = _invoke_handler("/callback?state=state-abc", body, shared)

        # Override path explicitly for GET
        handler.path = "/callback?state=state-abc"

        written = BytesIO()
        handler.wfile = written

        def mock_send_response(code):
            handler._response_code = code

        def noop(*a, **k):
            pass

        handler.send_response = mock_send_response
        handler.send_header = noop
        handler.end_headers = noop
        handler.wfile.write = written.write

        handler.do_GET()
        assert handler._response_code == 200


# ---------------------------------------------------------------------------
# C1 — port 0 binding (no probe socket TOCTOU race)
# ---------------------------------------------------------------------------

class TestPortZeroBinding:
    def test_http_server_binds_port_zero(self) -> None:
        """HTTPServer must bind on port 0 so the OS assigns an ephemeral port atomically."""
        from http.server import HTTPServer, BaseHTTPRequestHandler

        class _NullHandler(BaseHTTPRequestHandler):
            def log_message(self, *a): pass  # noqa: ANN001

        server = HTTPServer(("127.0.0.1", 0), _NullHandler)
        try:
            port = server.server_address[1]
            assert port > 0, "OS must assign a non-zero port when binding to port 0"
        finally:
            server.server_close()

    def test_cmd_login_uses_port_zero_internally(self) -> None:
        """cmd_login must create HTTPServer with port 0 and read back the assigned port.

        We patch HTTPServer to capture the constructor arguments.
        """
        from http.server import HTTPServer
        from unittest.mock import patch, MagicMock

        captured_args = {}

        real_init = HTTPServer.__init__

        def fake_init(self, server_address, RequestHandlerClass, *a, **kw):
            captured_args["server_address"] = server_address
            # Call real init so server_address is populated, but immediately close
            real_init(self, server_address, RequestHandlerClass, *a, **kw)

        with patch.object(HTTPServer, "__init__", fake_init):
            with patch("yachay.cli.commands.auth_cmds.webbrowser.open"):
                with patch("yachay.cli.commands.auth_cmds.threading.Thread") as mock_thread:
                    mock_thread.return_value = MagicMock()
                    mock_thread.return_value.start = MagicMock()
                    # done_event.wait returns False immediately (simulate timeout path)
                    with patch("yachay.cli.commands.auth_cmds._CallbackData") as mock_data_cls:
                        mock_shared = MagicMock()
                        mock_shared.done_event.wait.return_value = False
                        mock_shared.received_tokens = None
                        mock_data_cls.return_value = mock_shared
                        import typer
                        with pytest.raises((typer.Exit, SystemExit)):
                            from yachay.cli.commands.auth_cmds import cmd_login
                            cmd_login()

        assert "server_address" in captured_args, "HTTPServer.__init__ was not called"
        host, port = captured_args["server_address"]
        assert host == "127.0.0.1"
        assert port == 0, f"Expected port 0 (let OS pick), got {port}"


# ---------------------------------------------------------------------------
# H1 — _fallback_write uses atomic tmp+replace (no world-readable window)
# ---------------------------------------------------------------------------

class TestFallbackWriteAtomic:
    def test_fallback_write_creates_file_with_correct_content(self, tmp_path) -> None:
        """_fallback_write must produce a file readable by _fallback_read."""
        import yachay.cli.credentials as creds_module
        with patch.object(creds_module, "_fallback_path", return_value=tmp_path / ".rt_uid1"):
            creds_module._fallback_write("uid1", "my-refresh-token")
            result = creds_module._fallback_read("uid1")
        assert result == "my-refresh-token"

    def test_fallback_write_no_leftover_tmp(self, tmp_path) -> None:
        """After _fallback_write, the .tmp sibling must not exist (was replaced)."""
        import yachay.cli.credentials as creds_module
        target = tmp_path / ".rt_uid2"
        with patch.object(creds_module, "_fallback_path", return_value=target):
            creds_module._fallback_write("uid2", "token-val")
        tmp_sibling = target.with_suffix(".tmp")
        assert not tmp_sibling.exists(), "Temporary file must be removed after replace()"

    def test_fallback_write_file_mode_600(self, tmp_path) -> None:
        """The resulting file must be mode 0o600."""
        import stat
        import yachay.cli.credentials as creds_module
        target = tmp_path / ".rt_uid3"
        with patch.object(creds_module, "_fallback_path", return_value=target):
            creds_module._fallback_write("uid3", "tok")
        mode = stat.S_IMODE(target.stat().st_mode)
        assert mode == 0o600, f"Expected 0o600, got {oct(mode)}"
