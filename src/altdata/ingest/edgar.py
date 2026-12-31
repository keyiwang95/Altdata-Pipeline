"""SEC EDGAR ingestion: XBRL company facts -> point-in-time quarterly revenue.

Three things make "quarterly revenue" harder than it sounds:

1. **Tags change.** Filers moved from ``Revenues``/``SalesRevenueNet`` to
   ``RevenueFromContractWithCustomerExcludingAssessedTax`` with ASC 606. We
   read every candidate tag and take the highest-priority one per period.
2. **Q4 is not reported.** 10-Ks carry the full year only. Q4 is derived as
   the annual figure minus the three reported quarters.
3. **Numbers get restated.** The same period reappears in later filings as a
   comparative, sometimes with a different value. For a backtest we must use
   what was known at the time, so we keep the *first-filed* value and its
   filing date (``filed``) for each period.
"""

from __future__ import annotations

import json
import logging
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from altdata.config import Settings, Universe
from altdata.http import PoliteSession

log = logging.getLogger(__name__)

COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik10}.json"

# Highest priority first.
REVENUE_TAGS = (
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "Revenues",
    "SalesRevenueNet",
)
QUARTER_DAYS = (80, 100)
ANNUAL_DAYS = (350, 380)

COLUMNS = ["period_start", "period_end", "revenue", "filed", "form", "tag", "derived"]


def fetch_companyfacts(session: PoliteSession, cik10: str) -> dict | None:
    return session.get_json(COMPANYFACTS_URL.format(cik10=cik10))


def ingest_companyfacts(
    universe: Universe, settings: Settings, session: PoliteSession
) -> list[str]:
    """Download raw company facts to bronze. Returns tickers with no data."""
    settings.bronze_edgar.mkdir(parents=True, exist_ok=True)
    missing: list[str] = []
    for company in universe.companies:
        facts = fetch_companyfacts(session, company.cik10)
        if facts is None:
            missing.append(company.ticker)
            log.warning("no company facts for %s (CIK %s)", company.ticker, company.cik10)
            continue
        (settings.bronze_edgar / f"CIK{company.cik10}.json").write_text(json.dumps(facts))
    return missing


def _revenue_facts(facts: dict) -> pd.DataFrame:
    """Flatten the USD duration facts of every revenue tag."""
    rows = []
    gaap = facts.get("facts", {}).get("us-gaap", {})
    for priority, tag in enumerate(REVENUE_TAGS):
        for f in gaap.get(tag, {}).get("units", {}).get("USD", []):
            if "start" not in f or "end" not in f or "filed" not in f:
                continue
            rows.append(
                {
                    "period_start": date.fromisoformat(f["start"]),
                    "period_end": date.fromisoformat(f["end"]),
                    "revenue": float(f["val"]),
                    "filed": date.fromisoformat(f["filed"]),
                    "form": f.get("form", ""),
                    "tag": tag,
                    "priority": priority,
                }
            )
    return pd.DataFrame(rows)


def quarterly_revenue(facts: dict) -> pd.DataFrame:
    """Point-in-time quarterly revenue from one company-facts document."""
    raw = _revenue_facts(facts)
    if raw.empty:
        return pd.DataFrame(columns=COLUMNS)

    # First-filed value per (tag, period), then the best tag per period.
    raw = raw.sort_values(["priority", "filed"])
    first_filed = raw.drop_duplicates(["tag", "period_start", "period_end"], keep="first")
    best = first_filed.drop_duplicates(["period_start", "period_end"], keep="first").copy()
    best["days"] = [
        (e - s).days + 1 for s, e in zip(best.period_start, best.period_end, strict=True)
    ]

    quarters = best[best.days.between(*QUARTER_DAYS)].copy()
    quarters["derived"] = False
    annuals = best[best.days.between(*ANNUAL_DAYS)]

    derived = []
    known_ends = set(quarters.period_end)
    for a in annuals.itertuples():
        if a.period_end in known_ends:
            continue  # the filer reported Q4 explicitly
        inside = quarters[
            (quarters.period_start >= a.period_start) & (quarters.period_end < a.period_end)
        ].sort_values("period_start")
        if len(inside) != 3 or not _contiguous(inside, a.period_start):
            continue  # cannot derive Q4 without exactly Q1-Q3
        derived.append(
            {
                "period_start": inside.period_end.iloc[-1] + timedelta(days=1),
                "period_end": a.period_end,
                "revenue": a.revenue - inside.revenue.sum(),
                "filed": a.filed,
                "form": a.form,
                "tag": a.tag,
                "derived": True,
            }
        )

    out = pd.concat([quarters[COLUMNS], pd.DataFrame(derived, columns=COLUMNS)])
    out = out[out.revenue > 0].sort_values("period_end").reset_index(drop=True)
    out["derived"] = out["derived"].astype(bool)
    return out


def _contiguous(quarters: pd.DataFrame, year_start: date) -> bool:
    expected = year_start
    for q in quarters.itertuples():
        if abs((q.period_start - expected).days) > 7:  # 52/53-week calendars drift
            return False
        expected = q.period_end + timedelta(days=1)
    return True


def build_silver_revenue(universe: Universe, settings: Settings) -> pd.DataFrame:
    """Parse every bronze company-facts file into one silver revenue table."""
    frames = []
    for company in universe.companies:
        path: Path = settings.bronze_edgar / f"CIK{company.cik10}.json"
        if not path.exists():
            continue
        df = quarterly_revenue(json.loads(path.read_text()))
        df.insert(0, "ticker", company.ticker)
        frames.append(df)
    out = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=["ticker", *COLUMNS])
    )
    for col in ("period_start", "period_end", "filed"):
        out[col] = pd.to_datetime(out[col]).dt.date
    settings.silver_revenue.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(settings.silver_revenue, index=False)
    return out
