from __future__ import annotations

import pytest
import requests
import responses

from altdata.http import HttpError, PoliteSession

URL = "https://example.test/data"


def make(**kw) -> tuple[PoliteSession, list[float]]:
    """A session whose recorded sleeps are backoffs only (throttle waits are ~1 ms)."""
    sleeps: list[float] = []

    def sleep(seconds: float) -> None:
        if seconds >= 0.5:
            sleeps.append(seconds)

    return PoliteSession("ua (a@b.c)", max_per_second=1000, sleep=sleep, **kw), sleeps


@responses.activate
def test_sends_user_agent_and_returns_json():
    responses.get(URL, json={"ok": 1})
    session, _ = make()
    assert session.get_json(URL) == {"ok": 1}
    assert responses.calls[0].request.headers["User-Agent"] == "ua (a@b.c)"


@responses.activate
def test_404_is_none_not_an_error():
    responses.get(URL, status=404)
    session, sleeps = make()
    assert session.get_json(URL) is None
    assert len(responses.calls) == 1 and not sleeps


@responses.activate
def test_retries_on_429_and_honours_retry_after():
    responses.get(URL, status=429, headers={"Retry-After": "7"})
    responses.get(URL, status=503)
    responses.get(URL, json={"ok": 1})
    session, sleeps = make()
    assert session.get_json(URL) == {"ok": 1}
    assert len(responses.calls) == 3
    assert sleeps[0] == 7.0  # server-specified wait wins over our backoff
    assert 2.0 <= sleeps[1] <= 3.0  # base * 2**1 plus jitter in [0, base]


@responses.activate
def test_gives_up_after_max_retries():
    responses.get(URL, status=500)
    session, sleeps = make(max_retries=2)
    with pytest.raises(HttpError) as err:
        session.get_json(URL)
    assert err.value.status == 500
    assert len(responses.calls) == 3 and len(sleeps) == 2


@responses.activate
def test_client_errors_are_not_retried():
    responses.get(URL, status=403)
    session, sleeps = make()
    with pytest.raises(HttpError):
        session.get_json(URL)
    assert len(responses.calls) == 1 and not sleeps


@responses.activate
def test_connection_errors_are_retried():
    responses.get(URL, body=requests.ConnectionError("reset"))
    responses.get(URL, json={"ok": 1})
    session, _ = make()
    assert session.get_json(URL) == {"ok": 1}


def test_throttle_spaces_requests():
    now = [0.0]
    sleeps: list[float] = []

    def sleep(s: float) -> None:
        sleeps.append(s)
        now[0] += s

    session = PoliteSession("ua", max_per_second=4, sleep=sleep, clock=lambda: now[0])
    session._throttle()
    session._throttle()
    assert sleeps == [0.25]
