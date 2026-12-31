"""Synthetic bronze data, shaped exactly like the two live APIs.

This exists for two reasons:

* the whole pipeline can run offline (tests, CI, a first look at the dashboard);
* the generator plants a **known** relationship -- attention growth equals
  ``PLANTED_BETA`` times revenue growth plus noise -- so the research code can
  be checked against a ground truth it is supposed to recover.

It is not evidence of anything. Every output built from it is labelled
synthetic (see ``Settings.is_synthetic``).
"""

from __future__ import annotations

import json
import zlib
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd

from altdata.config import Settings, Universe
from altdata.ingest.edgar import REVENUE_TAGS

PLANTED_BETA = 0.6
SAMPLE_START = date(2018, 1, 1)
REPORTED_THROUGH = date(2026, 9, 30)  # last quarter end with published revenue
PAGEVIEWS_END = date(2026, 12, 10)  # attention runs on into the unreported quarter
# Some filers have non-calendar fiscal years; give the sample one too so the
# fiscal-quarter alignment is exercised.
FISCAL_YEAR_END_MONTH = {"ZM": 1}
WEEKDAY_FACTOR = np.array([1.08, 1.06, 1.05, 1.03, 0.98, 0.88, 0.92])


def _rng(ticker: str, seed: int) -> np.random.Generator:
    return np.random.default_rng([seed, zlib.crc32(ticker.encode())])


def fiscal_quarters(fy_end_month: int) -> pd.DataFrame:
    """Fiscal quarters (start, end, fq, fy_end) from SAMPLE_START past PAGEVIEWS_END."""
    month_ends = pd.date_range(
        pd.Timestamp(SAMPLE_START) - pd.DateOffset(months=4),
        pd.Timestamp(PAGEVIEWS_END) + pd.DateOffset(months=4),
        freq="ME",
    )
    ends = month_ends[(month_ends.month - fy_end_month) % 3 == 0]
    q = pd.DataFrame({"start": ends[:-1] + pd.Timedelta(days=1), "end": ends[1:]})
    q = q[(q.start >= pd.Timestamp(SAMPLE_START)) & (q.start <= pd.Timestamp(PAGEVIEWS_END))]
    q = q.reset_index(drop=True)
    months_past_fye = (q.end.dt.month - fy_end_month) % 12
    q["fq"] = np.where(months_past_fye == 0, 4, months_past_fye // 3)
    q["fy_end"] = [
        e + pd.DateOffset(months=3 * (4 - int(fq))) + pd.offsets.MonthEnd(0)
        for e, fq in zip(q.end, q.fq, strict=True)
    ]
    return q


def _company(ticker: str, seed: int) -> tuple[pd.DataFrame, pd.Series]:
    """Reported quarterly revenue and a daily attention series for one company."""
    rng = _rng(ticker, seed)
    q = fiscal_quarters(FISCAL_YEAR_END_MONTH.get(ticker, 12))
    n = len(q)

    # Latent year-over-year revenue growth: AR(1) around a company mean.
    mean_g = rng.uniform(0.05, 0.35)
    g = np.empty(n)
    g[0] = mean_g
    for t in range(1, n):
        g[t] = mean_g + 0.7 * (g[t - 1] - mean_g) + rng.normal(0, 0.06)

    revenue = np.empty(n)
    revenue[:4] = rng.uniform(2e8, 3e9) * (1 + rng.normal(0, 0.03, 4))
    attention = np.empty(n)
    attention[:4] = rng.uniform(4e3, 6e4) * (1 + rng.normal(0, 0.05, 4))
    for t in range(4, n):
        revenue[t] = revenue[t - 4] * (1 + g[t])
        # The planted relationship, in logs so it matches what the mart measures.
        attention[t] = attention[t - 4] * np.exp(
            PLANTED_BETA * np.log1p(g[t]) + rng.normal(0, 0.04)
        )
    q["revenue"] = np.round(revenue, -3)

    # Daily level: log-linear between quarter midpoints, so there are no steps
    # at quarter boundaries for the anomaly filter to trip over.
    days = pd.date_range(SAMPLE_START, PAGEVIEWS_END, freq="D")
    origin = pd.Timestamp(SAMPLE_START)
    mids = ((q.start - origin).dt.days + (q.end - q.start).dt.days / 2).to_numpy()
    level = np.exp(np.interp((days - origin).days.to_numpy(), mids, np.log(attention)))
    daily = level * WEEKDAY_FACTOR[days.dayofweek] * rng.lognormal(0, 0.08, len(days))
    # News spikes: rare, large, and unrelated to demand.
    spikes = rng.random(len(days)) < 0.006
    daily[spikes] *= rng.uniform(4, 12, spikes.sum())

    reported = q[q.end <= pd.Timestamp(REPORTED_THROUGH)].reset_index(drop=True)
    return reported, pd.Series(daily, index=days)


def _companyfacts(name: str, cik: int, q: pd.DataFrame) -> dict:
    """An EDGAR-shaped document: 10-Qs for Q1-Q3, a 10-K with the year only."""
    usd: list[dict] = []

    def fact(start: pd.Timestamp, end: pd.Timestamp, val: float, form: str, lag: int) -> dict:
        return {
            "start": start.date().isoformat(),
            "end": end.date().isoformat(),
            "val": int(val),
            "form": form,
            "filed": (end + timedelta(days=lag)).date().isoformat(),
            "accn": f"{cik:010d}-{end:%y}-{end:%m%d}",
        }

    for fy_end, year in q.groupby("fy_end"):
        year = year.sort_values("end")
        for i, row in enumerate(year.itertuples()):
            if row.fq != 4:
                usd.append(fact(row.start, row.end, row.revenue, "10-Q", 35))
                if i > 0:  # year-to-date figure, as real 10-Qs also report
                    ytd = year.revenue.iloc[: i + 1].sum()
                    usd.append(fact(year.start.iloc[0], row.end, ytd, "10-Q", 35))
        if len(year) == 4:
            usd.append(fact(year.start.iloc[0], fy_end, year.revenue.sum(), "10-K", 50))
    # A restated comparative: the same quarter filed again a year later with a
    # different value. Point-in-time logic must ignore it.
    first = next(f for f in usd if f["form"] == "10-Q")
    usd.append({**first, "val": int(first["val"] * 1.05), "filed": _plus_year(first["filed"])})
    return {
        "cik": cik,
        "entityName": name,
        "facts": {"us-gaap": {REVENUE_TAGS[0]: {"units": {"USD": usd}}}},
    }


def _plus_year(iso: str) -> str:
    return (date.fromisoformat(iso) + timedelta(days=365)).isoformat()


def write_sample(universe: Universe, settings: Settings, seed: int = 7) -> None:
    """Fill the bronze layer with synthetic data and mark the directory."""
    settings.bronze_pageviews.mkdir(parents=True, exist_ok=True)
    settings.bronze_edgar.mkdir(parents=True, exist_ok=True)
    stamp = datetime(2026, 12, 11, tzinfo=UTC).isoformat()

    with (settings.bronze_pageviews / "run=sample.jsonl").open("w") as fh:
        for company in universe.companies:
            q, daily = _company(company.ticker, seed)
            facts = _companyfacts(company.name, company.cik, q)
            (settings.bronze_edgar / f"CIK{company.cik10}.json").write_text(json.dumps(facts))

            rng = _rng(company.ticker + "/articles", seed)
            shares = rng.dirichlet(np.full(len(company.articles), 4.0))
            for art, share in zip(company.articles, shares, strict=True):
                for day, views in daily.items():
                    item = {
                        "project": "en.wikipedia",
                        "article": art.title,
                        "granularity": "daily",
                        "timestamp": f"{day:%Y%m%d}00",
                        "access": "all-access",
                        "agent": "user",
                        "views": int(views * share),
                        "_ingested_at": stamp,
                    }
                    fh.write(json.dumps(item, separators=(",", ":")) + "\n")
    settings.synthetic_marker.write_text(
        "This directory holds synthetic sample data with a planted relationship.\n"
    )
