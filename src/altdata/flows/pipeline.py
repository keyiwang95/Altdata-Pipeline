"""Pipeline steps as plain functions, and a runner that chains them.

The steps know nothing about the orchestrator. ``prefect_flow.py`` wraps the
same functions as Prefect tasks; tests and the CLI call them directly.
"""

from __future__ import annotations

import logging
from datetime import date
from typing import Literal

from altdata.config import Settings, Universe
from altdata.graph.build import article_mapping, build_graph
from altdata.http import PoliteSession
from altdata.ingest import edgar, sample, wikimedia
from altdata.quality.checks import CheckResult, has_errors, run_checks
from altdata.research.adjust import build_adjusted
from altdata.research.report import write_report
from altdata.transform.warehouse import build_warehouse

log = logging.getLogger(__name__)
Source = Literal["live", "sample"]


class QualityError(RuntimeError):
    """Raised when an error-severity data-quality check fails."""


def step_ingest(universe: Universe, settings: Settings, source: Source) -> dict:
    if source == "sample":
        sample.write_sample(universe, settings)
        return {"source": "sample"}
    if settings.is_synthetic:
        raise RuntimeError(
            f"{settings.data_dir} holds synthetic sample data; use a clean data "
            "directory for live ingestion so the two are never mixed."
        )
    # Wikimedia asks for <= 200 req/s and the SEC enforces 10 req/s; both get
    # far less than that from us.
    wiki = PoliteSession(settings.user_agent, max_per_second=10)
    sec = PoliteSession(settings.user_agent, max_per_second=5)
    res = wikimedia.ingest_pageviews(universe, settings, wiki)
    no_facts = edgar.ingest_companyfacts(universe, settings, sec)
    return {
        "source": "live",
        "pageview_rows": res.rows,
        "missing_articles": res.missing_articles,
        "missing_companyfacts": no_facts,
    }


def step_transform(universe: Universe, settings: Settings) -> dict:
    from altdata.transform.spark_jobs import build_spark, run_spark_jobs

    mapping = article_mapping(build_graph(universe))
    spark = build_spark()
    try:
        counts = run_spark_jobs(
            spark,
            settings.bronze_pageviews,
            settings.silver_pageviews,
            settings.gold_company_daily,
            mapping,
        )
    finally:
        spark.stop()
    revenue = edgar.build_silver_revenue(universe, settings)
    return {**counts, "revenue_rows": len(revenue)}


def step_quality(
    universe: Universe, settings: Settings, as_of: date | None = None
) -> list[CheckResult]:
    results = run_checks(universe, settings, as_of)
    for r in results:
        level = logging.INFO if r.passed else logging.WARNING
        log.log(level, "%s %s: %s", "PASS" if r.passed else "FAIL", r.name, r.detail)
    if has_errors(results):
        raise QualityError("; ".join(r.detail for r in results if not r.passed))
    return results


def step_research(universe: Universe, settings: Settings) -> dict:
    adjusted = build_adjusted(settings)
    counts = build_warehouse(universe, settings)
    write_report(settings)
    return {**counts, "anomaly_days": int(adjusted["is_anomaly"].sum())}


def run_pipeline(universe: Universe, settings: Settings, source: Source = "live") -> dict:
    summary: dict = {"ingest": step_ingest(universe, settings, source)}
    summary["transform"] = step_transform(universe, settings)
    # Live data is expected to be current; sample data is as fresh as it will get.
    as_of = date.today() if source == "live" else None
    checks = step_quality(universe, settings, as_of)
    summary["quality"] = {"passed": sum(r.passed for r in checks), "total": len(checks)}
    summary["research"] = step_research(universe, settings)
    return summary
