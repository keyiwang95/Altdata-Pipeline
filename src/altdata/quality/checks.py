"""Data-quality checks run between the transform and research steps.

Each check returns a :class:`CheckResult`. ``error`` failures stop the
pipeline (the data is wrong); ``warn`` failures are reported and the run
continues (the data is incomplete but usable).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import date
from typing import Literal

import pandas as pd

from altdata.config import Settings, Universe

Severity = Literal["error", "warn"]


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    severity: Severity
    detail: str


def check_unique(df: pd.DataFrame, keys: list[str], name: str) -> CheckResult:
    dups = int(df.duplicated(keys).sum())
    return CheckResult(name, dups == 0, "error", f"{dups} duplicate rows on {keys}")


def check_non_negative(df: pd.DataFrame, column: str, name: str) -> CheckResult:
    bad = int((df[column] < 0).sum() + df[column].isna().sum())
    return CheckResult(name, bad == 0, "error", f"{bad} negative or null values in {column}")


def check_articles_present(silver: pd.DataFrame, universe: Universe) -> CheckResult:
    expected = {a.title for c in universe.companies for a in c.articles}
    missing = sorted(expected - set(silver["article"].unique()))
    return CheckResult(
        "articles_present",
        not missing,
        "warn",
        f"missing: {missing}" if missing else f"all {len(expected)} articles have data",
    )


def check_freshness(silver: pd.DataFrame, as_of: date, max_lag_days: int = 4) -> CheckResult:
    latest = pd.to_datetime(silver.groupby("article")["date"].max()).dt.date
    stale = sorted(a for a, d in latest.items() if (as_of - d).days > max_lag_days)
    return CheckResult(
        "pageviews_fresh",
        not stale,
        "warn",
        f"stale (> {max_lag_days}d behind {as_of}): {stale}" if stale else "all articles fresh",
    )


def check_completeness(silver: pd.DataFrame, min_ratio: float = 0.98) -> CheckResult:
    """Share of calendar days present between each article's first and last day."""
    d = pd.to_datetime(silver["date"])
    g = d.groupby(silver["article"])
    ratio = g.count() / ((g.max() - g.min()).dt.days + 1)
    gappy = {a: round(float(r), 3) for a, r in ratio.items() if r < min_ratio}
    return CheckResult(
        "pageviews_complete",
        not gappy,
        "warn",
        f"below {min_ratio:.0%} coverage: {gappy}" if gappy else "no material gaps",
    )


def check_revenue_coverage(revenue: pd.DataFrame, universe: Universe) -> CheckResult:
    missing = sorted(set(universe.tickers) - set(revenue["ticker"].unique()))
    return CheckResult(
        "revenue_present",
        not missing,
        "warn",
        f"no revenue for: {missing}" if missing else "every company has revenue",
    )


def check_revenue_contiguous(revenue: pd.DataFrame) -> CheckResult:
    """Consecutive quarters should end roughly three months apart."""
    gaps: dict[str, int] = {}
    for ticker, grp in revenue.groupby("ticker"):
        ends = pd.to_datetime(grp["period_end"]).sort_values()
        n = int((~ends.diff().dt.days.dropna().between(80, 100)).sum())
        if n:
            gaps[str(ticker)] = n
    return CheckResult(
        "revenue_contiguous",
        not gaps,
        "warn",
        f"quarter gaps per ticker: {gaps}" if gaps else "no missing quarters",
    )


def run_checks(
    universe: Universe, settings: Settings, as_of: date | None = None
) -> list[CheckResult]:
    silver = pd.read_parquet(settings.silver_pageviews, columns=["article", "date", "views"])
    revenue = pd.read_parquet(settings.silver_revenue)
    as_of = as_of or pd.to_datetime(silver["date"]).max().date()
    results = [
        check_unique(silver, ["article", "date"], "pageviews_unique"),
        check_non_negative(silver, "views", "pageviews_non_negative"),
        check_articles_present(silver, universe),
        check_freshness(silver, as_of),
        check_completeness(silver),
        check_unique(revenue, ["ticker", "period_end"], "revenue_unique"),
        check_non_negative(revenue, "revenue", "revenue_non_negative"),
        check_revenue_coverage(revenue, universe),
        check_revenue_contiguous(revenue),
    ]
    settings.reports.mkdir(parents=True, exist_ok=True)
    (settings.reports / "quality_report.json").write_text(
        json.dumps([asdict(r) for r in results], indent=2)
    )
    return results


def has_errors(results: list[CheckResult]) -> bool:
    return any(r.severity == "error" and not r.passed for r in results)
