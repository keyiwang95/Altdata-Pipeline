"""Incremental ingestion of Wikipedia pageviews (Wikimedia Analytics API).

Raw API items are appended to the bronze layer as JSON lines, untouched apart
from an ``_ingested_at`` stamp. Bronze is append-only: every run writes a new
file, and de-duplication happens in the silver Spark job. That keeps ingestion
idempotent and replayable.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from urllib.parse import quote

from altdata.config import Settings, Universe
from altdata.http import PoliteSession

log = logging.getLogger(__name__)

PAGEVIEWS_URL = (
    "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
    "{project}/{access}/{agent}/{article}/daily/{start}/{end}"
)
MEDIAWIKI_API = "https://en.wikipedia.org/w/api.php"
PROJECT = "en.wikipedia"
# agent=user excludes self-identified bots and spiders: we want human attention.
ACCESS, AGENT = "all-access", "user"
# The API can revise the most recent days, so each run re-reads a short overlap.
OVERLAP_DAYS = 3
EARLIEST = date(2015, 7, 1)  # first day the pageviews API covers


@dataclass(frozen=True)
class IngestResult:
    rows: int
    articles_with_data: int
    missing_articles: list[str]
    output: Path | None


def pageviews_url(article: str, start: date, end: date) -> str:
    return PAGEVIEWS_URL.format(
        project=PROJECT,
        access=ACCESS,
        agent=AGENT,
        article=quote(article, safe=""),
        start=start.strftime("%Y%m%d"),
        end=end.strftime("%Y%m%d"),
    )


def fetch_article(session: PoliteSession, article: str, start: date, end: date) -> list[dict]:
    """Daily views for one article. Empty list if the API has no data (404)."""
    payload = session.get_json(pageviews_url(article, start, end))
    if payload is None:
        return []
    return list(payload.get("items", []))


def load_watermarks(path: Path) -> dict[str, date]:
    if not path.exists():
        return {}
    return {k: date.fromisoformat(v) for k, v in json.loads(path.read_text()).items()}


def save_watermarks(path: Path, marks: dict[str, date]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({k: v.isoformat() for k, v in sorted(marks.items())}, indent=2))
    tmp.replace(path)  # atomic: a crash never leaves a half-written state file


def ingest_pageviews(
    universe: Universe,
    settings: Settings,
    session: PoliteSession,
    end: date | None = None,
    now: datetime | None = None,
) -> IngestResult:
    """Fetch every article from its watermark to ``end`` and append to bronze."""
    now = now or datetime.now(UTC)
    end = end or (now.date() - timedelta(days=1))  # today is still incomplete
    marks = load_watermarks(settings.watermarks)
    first = max(settings.start_date, EARLIEST)

    rows: list[dict] = []
    missing: list[str] = []
    with_data = 0
    for company in universe.companies:
        for art in company.articles:
            mark = marks.get(art.title)
            start = max(first, mark - timedelta(days=OVERLAP_DAYS - 1)) if mark else first
            if start > end:
                continue
            items = fetch_article(session, art.title, start, end)
            if not items:
                if mark is None:
                    missing.append(art.title)
                    log.warning("no pageviews for %r: check the title", art.title)
                continue
            with_data += 1
            for item in items:
                item["_ingested_at"] = now.isoformat()
            rows.extend(items)
            marks[art.title] = max(_item_date(i) for i in items)

    output: Path | None = None
    if rows:
        out_dir = settings.bronze_pageviews
        out_dir.mkdir(parents=True, exist_ok=True)
        output = out_dir / f"run={now.strftime('%Y%m%dT%H%M%SZ')}.jsonl"
        with output.open("w") as fh:
            for row in rows:
                fh.write(json.dumps(row, separators=(",", ":")) + "\n")
    # Watermarks are advanced only after the data is safely on disk.
    save_watermarks(settings.watermarks, marks)
    return IngestResult(len(rows), with_data, missing, output)


def _item_date(item: dict) -> date:
    return datetime.strptime(item["timestamp"][:8], "%Y%m%d").date()


def resolve_titles(session: PoliteSession, titles: list[str]) -> dict[str, str | None]:
    """Map each title to its canonical Wikipedia title (``None`` if absent).

    The pageviews API counts views per exact title and does not follow
    redirects, so a renamed article silently loses its traffic. This check
    catches stale mappings before they corrupt the signal.
    """
    resolved: dict[str, str | None] = {}
    for i in range(0, len(titles), 50):  # API limit: 50 titles per query
        batch = titles[i : i + 50]
        payload = session.get_json(
            MEDIAWIKI_API,
            params={
                "action": "query",
                "format": "json",
                "formatversion": "2",
                "redirects": "1",
                "titles": "|".join(batch),
            },
        )
        query = (payload or {}).get("query", {})
        # Follow the chain: input -> normalized (underscores) -> redirect target.
        hop: dict[str, str] = {}
        for key in ("normalized", "redirects"):
            for m in query.get(key, []):
                hop[m["from"]] = m["to"]
        missing = {p["title"] for p in query.get("pages", []) if p.get("missing")}
        for title in batch:
            cur = title
            for _ in range(5):
                if cur not in hop:
                    break
                cur = hop[cur]
            resolved[title] = None if cur in missing else cur.replace(" ", "_")
    return resolved
