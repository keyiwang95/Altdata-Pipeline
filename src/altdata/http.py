"""A polite HTTP client: identified, throttled, and retried with backoff."""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable
from typing import Any

import requests

log = logging.getLogger(__name__)

RETRY_STATUS = frozenset({429, 500, 502, 503, 504})


class HttpError(RuntimeError):
    def __init__(self, status: int, url: str) -> None:
        super().__init__(f"HTTP {status} for {url}")
        self.status = status
        self.url = url


class PoliteSession:
    """Wraps ``requests.Session`` with a client-side rate limit and retries.

    * ``max_per_second`` spaces requests so we stay under the host's published
      limit (SEC: 10 req/s) instead of discovering it through 429s.
    * 429/5xx and connection errors are retried with exponential backoff and
      jitter; a ``Retry-After`` header takes precedence when present.
    * 404 is returned to the caller: for both APIs it is a meaningful answer
      ("no data for this article/company"), not a transient failure.
    """

    def __init__(
        self,
        user_agent: str,
        max_per_second: float = 5.0,
        max_retries: int = 5,
        backoff_base: float = 1.0,
        timeout: float = 30.0,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._session = session or requests.Session()
        self._session.headers.update({"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"})
        self._min_interval = 1.0 / max_per_second
        self._max_retries = max_retries
        self._backoff_base = backoff_base
        self._timeout = timeout
        self._sleep = sleep
        self._clock = clock
        self._last_request = float("-inf")

    def _throttle(self) -> None:
        wait = self._min_interval - (self._clock() - self._last_request)
        if wait > 0:
            self._sleep(wait)
        self._last_request = self._clock()

    def _backoff(self, attempt: int, retry_after: str | None) -> float:
        if retry_after and retry_after.isdigit():
            return float(retry_after)
        return self._backoff_base * (2**attempt) + random.uniform(0, self._backoff_base)

    def get_json(self, url: str, params: dict[str, Any] | None = None) -> Any | None:
        """GET ``url`` and decode JSON. Returns ``None`` on 404."""
        last_error: Exception | None = None
        for attempt in range(self._max_retries + 1):
            self._throttle()
            try:
                resp = self._session.get(url, params=params, timeout=self._timeout)
            except (requests.ConnectionError, requests.Timeout) as exc:
                last_error = exc
                delay = self._backoff(attempt, None)
            else:
                if resp.status_code == 404:
                    return None
                if resp.status_code not in RETRY_STATUS:
                    if resp.status_code >= 400:
                        raise HttpError(resp.status_code, url)
                    return resp.json()
                last_error = HttpError(resp.status_code, url)
                delay = self._backoff(attempt, resp.headers.get("Retry-After"))
            if attempt < self._max_retries:
                log.warning("retrying %s in %.1fs (%s)", url, delay, last_error)
                self._sleep(delay)
        assert last_error is not None
        raise last_error
