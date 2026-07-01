"""
Configuration loader.

All secrets (client id/secret, redirect uri) are read from environment
variables so nothing sensitive is ever committed to source control.

Copy `.env.example` to `.env` and fill in your own AniList API client
credentials (create one at https://anilist.co/settings/developer).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

try:
    # Optional dependency - loads .env into os.environ if present.
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


@dataclass(frozen=True)
class Config:
    client_id: str
    client_secret: str
    redirect_url: str
    browser: Optional[str] = None
    proxy: Optional[str] = None

    @property
    def proxies(self) -> Optional[dict]:
        if not self.proxy:
            return None
        return {"http": self.proxy, "https": self.proxy}


def load_config() -> Config:
    """
    Build a Config object from environment variables.

    Required:
        ANILIST_CLIENT_ID
        ANILIST_CLIENT_SECRET
        ANILIST_REDIRECT_URL   (must match the redirect URL registered
                                 on your AniList API client, e.g.
                                 http://localhost:8000/callback)

    Optional:
        ANILIST_BROWSER  - name of a specific browser to launch
                            (e.g. "chrome", "firefox"). Falls back to
                            the OS default browser if unset.
        ANILIST_PROXY    - "host:port" proxy to route requests through.
    """
    client_id = os.environ.get("ANILIST_CLIENT_ID")
    client_secret = os.environ.get("ANILIST_CLIENT_SECRET")
    redirect_url = os.environ.get(
        "ANILIST_REDIRECT_URL", "http://localhost:8000/callback"
    )

    missing = [
        name
        for name, value in (
            ("ANILIST_CLIENT_ID", client_id),
            ("ANILIST_CLIENT_SECRET", client_secret),
        )
        if not value
    ]
    if missing:
        raise EnvironmentError(
            "Missing required environment variable(s): "
            f"{', '.join(missing)}.\n"
            "Copy .env.example to .env and fill in your AniList API "
            "client credentials, or export them in your shell."
        )

    return Config(
        client_id=client_id,
        client_secret=client_secret,
        redirect_url=redirect_url,
        browser=os.environ.get("ANILIST_BROWSER") or None,
        proxy=os.environ.get("ANILIST_PROXY") or None,
    )
