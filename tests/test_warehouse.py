from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from altdata.config import Settings, Universe
from altdata.transform.warehouse import build_warehouse, read_table, sql_models

UNIVERSE = Universe.model_validate(
    {
        "companies": [
            {"ticker": "X", "name": "X Corp", "cik": 1, "sector": "S", "articles": [{"title": "X"}]}
        ]
    }
)
# Fiscal year ends in January: quarters end Apr/Jul/Oct/Jan.
QUARTERS = [
    (date(2023, 2, 1), date(2023, 4, 30)),
    (date(2023, 5, 1), date(2023, 7, 31)),
    (date(2023, 8, 1), date(2023, 10, 31)),
    (date(2023, 11, 1), date(2024, 1, 31)),
    (date(2024, 2, 1), date(2024, 4, 30)),
    (date(2024, 5, 1), date(2024, 7, 31)),
]


@pytest.fixture
def built(settings: Settings) -> Settings:
    revenue = pd.DataFrame(
        {
            "ticker": "X",
            "period_start": [s for s, _ in QUARTERS],
            "period_end": [e for _, e in QUARTERS],
            "revenue": [100.0, 100.0, 100.0, 100.0, 120.0, 150.0],
            "filed": [e + timedelta(days=40) for _, e in QUARTERS],
            "form": "10-Q",
            "tag": "Revenues",
            "derived": False,
        }
    )
    days = pd.date_range("2023-02-01", "2024-09-15", freq="D")
    views = np.where(days < pd.Timestamp("2024-02-01"), 1000.0, 2000.0)  # doubles year over year
    daily = pd.DataFrame(
        {"ticker": "X", "date": days.date, "views": views, "views_adj": views, "is_anomaly": False}
    )
    # A gap: most of the quarter ending 2024-07-31 is unobserved.
    daily = daily[~((daily.date > date(2024, 5, 10)) & (daily.date <= date(2024, 7, 31)))]

    settings.silver_revenue.parent.mkdir(parents=True)
    settings.gold_company_daily_adjusted.parent.mkdir(parents=True)
    revenue.to_parquet(settings.silver_revenue, index=False)
    daily.to_parquet(settings.gold_company_daily_adjusted, index=False)
    build_warehouse(UNIVERSE, settings)
    return settings


def test_models_run_in_numbered_order():
    names = [n for n, _ in sql_models()]
    assert names == sorted(names) and len(names) == 4


def test_fiscal_quarters_include_one_projected_quarter(built: Settings):
    q = read_table(built, "dim_fiscal_quarter").sort_values("period_end")
    projected = q[~q.is_reported]
    assert len(q) == 7 and len(projected) == 1
    assert projected.period_start.item().date() == date(2024, 8, 1)
    assert projected.period_end.item().date() == date(2024, 10, 31)


def test_revenue_yoy_needs_a_true_year_ago_quarter(built: Settings):
    r = read_table(built, "fct_revenue_quarterly").sort_values("period_end")
    assert r.revenue_yoy.iloc[:4].isna().all()
    assert r.revenue_yoy.iloc[4] == pytest.approx(np.log(1.2))
    assert r.revenue_yoy.iloc[5] == pytest.approx(np.log(1.5))


def test_attention_is_aligned_to_fiscal_quarters(built: Settings):
    m = read_table(built, "mart_signal").sort_values("period_end").reset_index(drop=True)
    q_apr = m[m.period_end == pd.Timestamp("2024-04-30")].iloc[0]
    assert q_apr.attention_yoy == pytest.approx(np.log(2.0))
    assert q_apr.attention_yoy_60d == pytest.approx(np.log(2.0))
    assert q_apr.coverage == pytest.approx(1.0)
    assert q_apr.lead_days == 40
    assert q_apr.calendar_quarter == "2024Q2"
    # No year-ago window exists for the first year of data.
    assert m.attention_yoy.iloc[:4].isna().all()


def test_sparse_windows_are_rejected(built: Settings):
    m = read_table(built, "mart_signal")
    q_jul = m[m.period_end == pd.Timestamp("2024-07-31")].iloc[0]
    assert q_jul.coverage < 0.2 and pd.isna(q_jul.attention_yoy)


def test_projected_quarter_gets_an_early_signal_only(built: Settings):
    m = read_table(built, "mart_signal")
    proj = m[~m.is_reported].iloc[0]
    assert pd.isna(proj.revenue) and pd.isna(proj.attention_yoy)  # quarter is half over
    assert pd.isna(proj.attention_yoy_60d)  # only 46 of the first 60 days observed
    assert proj.prev_revenue_yoy == pytest.approx(np.log(1.5))


def test_read_table_rejects_unknown_names(built: Settings):
    with pytest.raises(ValueError):
        read_table(built, "mart_signal; DROP TABLE x")
