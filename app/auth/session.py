"""
Persists the authenticated AniList session to disk (``session.pickle``)
so the user only has to log in through the browser once. On subsequent
runs the saved token is loaded, validated, and reused automatically.

``session.pickle`` contains an OAuth access token and is listed in
.gitignore - it must never be committed or shared, since it grants
API access to the account that created it.
"""

from __future__ import annotations

import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from app.auth.oauth import AnilistLogin
from app.api.client import RequestSession
from app.config.settings import Config
from app.config.constants import BASE_URL, SESSION_PATH, VIEWER_QUERY


@dataclass
class SessionData:
    """Small, safely-picklable record of an AniList OAuth token."""

    access_token: str
    token_type: str
    obtained_at: float
    expires_in: Optional[int] = None  # seconds; AniList tokens commonly last ~1 year
    user_id: Optional[int] = None
    user_name: Optional[str] = None

    @property
    def is_expired(self) -> bool:
        if not self.expires_in:
            return False
        # Refresh a little early (1 day of margin) to avoid edge-of-expiry failures.
        return time.time() > (self.obtained_at + self.expires_in - 86_400)

    def auth_header(self) -> dict:
        return {"Authorization": f"{self.token_type} {self.access_token}"}


def save_session(session_data: SessionData, path: str = SESSION_PATH) -> None:
    with open(path, "wb") as f:
        pickle.dump(session_data, f)
    print(f"[AUTH] Session saved to '{path}'.")


def load_session(path: str = SESSION_PATH) -> Optional[SessionData]:
    if not Path(path).exists():
        return None
    try:
        with open(path, "rb") as f:
            session_data: SessionData = pickle.load(f)
    except (pickle.UnpicklingError, EOFError, AttributeError, ValueError) as exc:
        print(f"[AUTH] Could not read '{path}' ({exc}); ignoring and re-authenticating.")
        return None
    return session_data


def _build_authenticated_client(session_data: SessionData, proxies: dict = None) -> RequestSession:
    client = RequestSession()
    client.proxies = proxies
    client.headers.update(session_data.auth_header())
    return client


def _fetch_viewer(client: RequestSession) -> Optional[dict]:
    """Confirm the token works by asking AniList who it belongs to."""
    try:
        resp = client.force_post(BASE_URL, {"query": VIEWER_QUERY}, client.headers, max_retries=1)
        if resp is None:
            return None
        return resp.json().get("data", {}).get("Viewer")
    except Exception:
        return None


def get_authenticated_client(config: Config, path: str = SESSION_PATH, proxies: dict = None) -> RequestSession:
    """
    Return a ready-to-use, authenticated RequestSession.

    - If a valid, non-expired session.pickle exists, reuse it.
    - Otherwise (missing, expired, or invalid), run the browser OAuth
      login flow, then persist the new token to session.pickle.
    """
    session_data = load_session(path)

    if session_data and not session_data.is_expired:
        client = _build_authenticated_client(session_data, proxies)
        viewer = _fetch_viewer(client)
        if viewer:
            print(f"[AUTH] Reusing saved session for '{viewer.get('name')}'.")
            return client
        print("[AUTH] Saved session is no longer valid; logging in again.")

    token_data = AnilistLogin(config).login(proxies)
    session_data = SessionData(
        access_token=token_data["access_token"],
        token_type=token_data.get("token_type", "Bearer"),
        obtained_at=time.time(),
        expires_in=token_data.get("expires_in"),
    )

    client = _build_authenticated_client(session_data, proxies)
    viewer = _fetch_viewer(client)
    if viewer:
        session_data.user_id = viewer.get("id")
        session_data.user_name = viewer.get("name")
        print(f"[AUTH] Logged in as '{session_data.user_name}'.")

    save_session(session_data, path)
    return client
