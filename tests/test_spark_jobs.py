from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from altdata.transform import spark_jobs as sj

pytestmark = pytest.mark.spark


def row(article: str, day: str, views: int, ingested: str = "2026-01-10T00:00:00+00:00") -> dict:
    return {
        "project": "en.wikipedia",
        "article": article,
        "granularity": "daily",
        "timestamp": day + "00",
        "access": "all-access",
        "agent": "user",
        "views": views,
        "_ingested_at": ingested,
    }


def write_bronze(path: Path, name: str, rows: list[dict | str]) -> None:
    path.mkdir(parents=True, exist_ok=True)
    lines = [r if isinstance(r, str) else json.dumps(r) for r in rows]
    (path / name).write_text("\n".join(lines) + "\n")


def test_silver_dedupes_keeping_latest_and_drops_bad_rows(spark, tmp_path: Path):
    bronze = tmp_path / "bronze"
    write_bronze(bronze, "run=1.jsonl", [row("A", "20260101", 10), row("A", "20260102", 20)])
    write_bronze(
        bronze,
        "run=2.jsonl",
        [
            row("A", "20260102", 25, "2026-01-11T00:00:00+00:00"),  # revision: wins
            row("A", "20260103", -5),  # negative: dropped
            row("A", "notadate", 7),  # unparseable date: dropped
            "{this is not json",  # corrupt line: dropped, not fatal
        ],
    )
    (bronze / "notes.txt").write_text("ignored: not a .jsonl file")

    raw = sj.read_bronze_pageviews(spark, bronze)
    out = sj.to_silver_pageviews(raw).toPandas().sort_values("date")

    assert list(out["views"]) == [10, 25]
    assert list(out["date"]) == [date(2026, 1, 1), date(2026, 1, 2)]
    assert list(out["year"]) == [2026, 2026]


def test_gold_rolls_up_articles_and_uses_calendar_windows(spark):
    silver = spark.createDataFrame(
        pd.DataFrame(
            {
                "article": ["A", "B", "A", "A", "Unmapped"],
                "date": [
                    date(2026, 1, 1),
                    date(2026, 1, 1),
                    date(2026, 1, 2),
                    date(2026, 1, 20),
                    date(2026, 1, 1),
                ],
                "views": [10, 30, 20, 100, 999],
            }
        )
    )
    mapping = spark.createDataFrame(pd.DataFrame({"article": ["A", "B"], "ticker": ["X", "X"]}))

    out = sj.to_gold_company_daily(silver, mapping).toPandas().sort_values("date")

    assert list(out["ticker"].unique()) == ["X"]  # unmapped article excluded
    assert list(out["views"]) == [40, 20, 100]
    assert list(out["n_articles"]) == [2, 1, 1]
    assert list(out["views_7d_avg"]) == [40.0, 30.0, 100.0]  # Jan 20 does not reach back to Jan 2
    assert out["views_28d_avg"].iloc[-1] == pytest.approx((40 + 20 + 100) / 3)


def test_jobs_are_idempotent(spark, tmp_path: Path):
    bronze, silver, gold = tmp_path / "b", tmp_path / "s", tmp_path / "g"
    write_bronze(bronze, "run=1.jsonl", [row("A", "20251231", 5), row("A", "20260101", 10)])
    mapping = pd.DataFrame({"article": ["A"], "ticker": ["X"]})

    first = sj.run_spark_jobs(spark, bronze, silver, gold, mapping)
    second = sj.run_spark_jobs(spark, bronze, silver, gold, mapping)

    assert (
        first == second == {"bronze_rows": 2, "corrupt_rows": 0, "silver_rows": 2, "gold_rows": 2}
    )
    assert sorted(p.name for p in silver.iterdir() if p.is_dir()) == ["year=2025", "year=2026"]
