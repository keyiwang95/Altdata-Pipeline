from __future__ import annotations

import json
import re
from datetime import UTC, date, datetime

import responses

from altdata.config import Settings, Universe
from altdata.http import PoliteSession
from altdata.ingest import wikimedia as wm

UNIVERSE = Universe.model_validate(
    {
        "companies": [
            {
                "ticker": "TSLA",
                "name": "Tesla",
                "cik": 1318605,
                "sector": "Autos",
                "articles": [{"title": "Tesla, Inc."}, {"title": "No_Such_Page"}],
            }
        ]
    }
)
ANY_PAGEVIEWS = re.compile(r"https://wikimedia\.org/api/rest_v1/metrics/pageviews/.*")
NOW = datetime(2026, 1, 11, 6, tzinfo=UTC)


def session() -> PoliteSession:
    return PoliteSession("ua", max_per_second=1000, sleep=lambda s: None)


def items(article: str, days: list[str]) -> dict:
    return {"items": [{"article": article, "timestamp": d + "00", "views": 10} for d in days]}


def test_url_encodes_title_and_formats_dates():
    url = wm.pageviews_url("Tesla,_Inc.", date(2026, 1, 1), date(2026, 1, 31))
    assert url.endswith("/en.wikipedia/all-access/user/Tesla%2C_Inc./daily/20260101/20260131")


def test_title_spaces_are_normalised():
    assert UNIVERSE.companies[0].articles[0].title == "Tesla,_Inc."


@responses.activate
def test_first_run_writes_bronze_and_watermarks(settings: Settings):
    settings = Settings(data_dir=settings.data_dir, start_date=date(2026, 1, 1))
    responses.get(
        re.compile(r".*Tesla%2C_Inc\..*"), json=items("Tesla,_Inc.", ["20260109", "20260110"])
    )
    responses.get(re.compile(r".*No_Such_Page.*"), status=404)

    res = wm.ingest_pageviews(UNIVERSE, settings, session(), now=NOW)

    assert res.rows == 2 and res.missing_articles == ["No_Such_Page"]
    # Yesterday is the last complete day.
    assert responses.calls[0].request.url.endswith("/20260101/20260110")
    lines = [json.loads(line) for line in res.output.read_text().splitlines()]
    assert {row["_ingested_at"] for row in lines} == {NOW.isoformat()}
    assert wm.load_watermarks(settings.watermarks) == {"Tesla,_Inc.": date(2026, 1, 10)}


@responses.activate
def test_second_run_is_incremental_with_overlap(settings: Settings):
    wm.save_watermarks(
        settings.watermarks, {"Tesla,_Inc.": date(2026, 1, 8), "No_Such_Page": date(2026, 1, 8)}
    )
    responses.get(ANY_PAGEVIEWS, json=items("Tesla,_Inc.", ["20260110"]))

    wm.ingest_pageviews(UNIVERSE, settings, session(), now=NOW)

    # Re-reads the last OVERLAP_DAYS days ending at the watermark, then new days.
    assert "/20260106/20260110" in responses.calls[0].request.url


@responses.activate
def test_nothing_to_do_when_watermark_is_current(settings: Settings):
    wm.save_watermarks(
        settings.watermarks, {"Tesla,_Inc.": date(2026, 1, 10), "No_Such_Page": date(2026, 1, 10)}
    )
    responses.get(ANY_PAGEVIEWS, json=items("Tesla,_Inc.", ["20260110"]))
    res = wm.ingest_pageviews(UNIVERSE, settings, session(), end=date(2026, 1, 7), now=NOW)
    assert res.rows == 0 and res.output is None and len(responses.calls) == 0


@responses.activate
def test_resolve_titles_follows_redirects_and_flags_missing():
    responses.get(
        wm.MEDIAWIKI_API,
        json={
            "query": {
                "normalized": [
                    {"from": "Zoom_Video_Communications", "to": "Zoom Video Communications"}
                ],
                "redirects": [{"from": "Zoom Video Communications", "to": "Zoom Communications"}],
                "pages": [
                    {"title": "Zoom Communications"},
                    {"title": "Netflix"},
                    {"title": "No Such Page", "missing": True},
                ],
            }
        },
    )
    out = wm.resolve_titles(session(), ["Zoom_Video_Communications", "Netflix", "No Such Page"])
    assert out == {
        "Zoom_Video_Communications": "Zoom_Communications",
        "Netflix": "Netflix",
        "No Such Page": None,
    }
