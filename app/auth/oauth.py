"""
AniList OAuth2 login flow.

This mirrors the standard "Authorization Code" browser flow:

    1. Start a tiny local HTTP server on OAUTH_CALLBACK_PORT.
    2. Open the AniList authorization URL in the user's browser.
    3. The user logs in / approves the app on AniList's site.
    4. AniList redirects back to http://localhost:<port>/callback?code=...
    5. The local server captures ``code`` and shuts down.
    6. The code is exchanged for an access token via the token endpoint.

The resulting token is handed off to `session_manager` for persistence,
so this flow only needs to run once until the token expires or is
revoked.
"""

from __future__ import annotations

import http.server
import json
import socketserver
import time
import urllib.parse
import urllib.request
import webbrowser
from typing import Optional

from app.config.settings import Config
from app.config.constants import (
    ANILIST_AUTHORIZE_URL,
    ANILIST_TOKEN_URL,
    DEFAULT_HEADERS,
    OAUTH_CALLBACK_PATH,
    OAUTH_CALLBACK_PORT,
    OAUTH_TIMEOUT_SECONDS,
)


class _ReusableTCPServer(socketserver.TCPServer):
    """TCPServer that allows immediate rebinding to the callback port.

    Without this, the socket is left in TIME_WAIT after the browser's
    callback connection closes, and a retried login (e.g. after a
    timeout, cancel, or quick restart) fails with
    'OSError: [Errno 98] Address already in use' for up to ~60s.
    """

    allow_reuse_address = True


class _OAuthCallbackHandler(http.server.BaseHTTPRequestHandler):
    """Minimal handler that captures the ?code= param and stops listening."""

    authorization_code: Optional[str] = None

    def do_GET(self) -> None:  # noqa: N802 (stdlib method name)
        if OAUTH_CALLBACK_PATH in self.path:
            query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            code = query.get("code", [""])[0]

            if code:
                _OAuthCallbackHandler.authorization_code = code
                self._respond(200, "Authorization successful. You can close this window.")
            else:
                error = query.get("error_description", ["Unknown error"])[0]
                self._respond(400, f"Authorization failed: {error}")
        else:
            self._respond(200, "twin-pt OAuth server is running.")

    def _respond(self, status: int, message: str) -> None:
        self.send_response(status)
        self.send_header("Content-type", "text/html")
        self.end_headers()
        self.wfile.write(message.encode("utf-8"))

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        # Silence default request logging to keep CLI output clean.
        pass


class AnilistLogin:
    """Runs the AniList OAuth2 authorization-code flow."""

    def __init__(self, config: Config):
        self.config = config

    def _request_authorization_code(self) -> str:
        """Open the browser for login and wait for AniList's redirect."""
        _OAuthCallbackHandler.authorization_code = None

        with _ReusableTCPServer(("", OAUTH_CALLBACK_PORT), _OAuthCallbackHandler) as httpd:
            print(f"[AUTH] Waiting for AniList login on port {OAUTH_CALLBACK_PORT} ...")

            auth_url = (
                f"{ANILIST_AUTHORIZE_URL}"
                f"?client_id={self.config.client_id}"
                f"&redirect_uri={self.config.redirect_url}"
                f"&response_type=code"
            )
            self._open_browser(auth_url)

            httpd.timeout = 1  # poll interval
            start = time.time()
            while _OAuthCallbackHandler.authorization_code is None:
                httpd.handle_request()
                if time.time() - start > OAUTH_TIMEOUT_SECONDS:
                    raise TimeoutError(
                        "Timed out waiting for AniList authorization. "
                        "Please try again."
                    )

        return _OAuthCallbackHandler.authorization_code

    def _open_browser(self, url: str) -> None:
        if self.config.browser:
            try:
                webbrowser.get(self.config.browser.lower()).open(url)
                return
            except webbrowser.Error as exc:
                print(f"[AUTH] Could not open '{self.config.browser}' ({exc}); "
                      "falling back to default browser.")
        webbrowser.open(url)

    def login(self, proxies: dict = None) -> dict:
        """
        Run the full login flow and return the raw token response, e.g.:

            {
                "token_type": "Bearer",
                "expires_in": 31536000,
                "access_token": "...",
                "refresh_token": None,
            }
        """
        code = self._request_authorization_code()

        body = {
            "grant_type": "authorization_code",
            "client_id": self.config.client_id,
            "client_secret": self.config.client_secret,
            "redirect_uri": self.config.redirect_url,
            "code": code,
        }
        request = urllib.request.Request(
            ANILIST_TOKEN_URL,
            data=json.dumps(body).encode("utf-8"),
            headers={
                **DEFAULT_HEADERS,
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )
        if proxies:
            for protocol, proxy_url in proxies.items():
                request.set_proxy(proxy_url, protocol)

        try:
            with urllib.request.urlopen(request, timeout=15) as response:
                token_data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            details = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"AniList token exchange failed ({exc.code}): {details}") from exc

        if "access_token" not in token_data:
            raise RuntimeError(f"AniList token exchange returned no access_token: {token_data}")

        print("[AUTH] Login successful.")
        return token_data