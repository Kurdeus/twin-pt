"""
A requests.Session subclass with built-in retry and rate-limit handling
for the AniList GraphQL API.
"""

from __future__ import annotations

import time

import requests

from app.config.constants import DEFAULT_HEADERS


class RequestSession(requests.Session):
    """
    requests.Session with:
      - default headers pre-applied
      - automatic retry with backoff on network errors
      - automatic wait + retry on HTTP 429 (rate limit), honoring
        the `Retry-After` header when present
    """

    def __init__(self):
        super().__init__()
        self.headers.update(DEFAULT_HEADERS)

    def force_post(
        self,
        url: str,
        json_data: dict,
        headers: dict | None = None,
        max_retries: int = 5,
        delay: int = 2,
    ):
        """
        POST with retries. Returns the Response, or raises RuntimeError
        after exhausting all retries.
        """
        request_headers = {**self.headers, **(headers or {})}

        for attempt in range(max_retries):
            try:
                resp = self.post(url, json=json_data, headers=request_headers, timeout=15)
                if resp.status_code == 429:
                    wait = int(resp.headers.get("Retry-After", 60))
                    print(f"  [Rate Limit] waiting {wait}s ...")
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                return resp
            except requests.RequestException as e:
                if attempt == max_retries - 1:
                    raise RuntimeError(f"Failed after {max_retries} attempts: {e}") from e
                wait = delay * (attempt + 1)
                print(f"  [Attempt {attempt + 1}] error, waiting {wait}s ... ({e})")
                time.sleep(wait)
        return None
