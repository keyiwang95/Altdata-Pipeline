from __future__ import annotations

from datetime import date

from altdata.ingest.edgar import REVENUE_TAGS, quarterly_revenue

NEW_TAG, OLD_TAG = REVENUE_TAGS[0], "Revenues"


def fact(start: str, end: str, val: float, filed: str, form: str = "10-Q") -> dict:
    return {"start": start, "end": end, "val": val, "filed": filed, "form": form}


def doc(**tags: list[dict]) -> dict:
    return {"facts": {"us-gaap": {t: {"units": {"USD": f}} for t, f in tags.items()}}}


FY2024 = [
    fact("2024-01-01", "2024-03-31", 100, "2024-05-01"),
    fact("2024-04-01", "2024-06-30", 110, "2024-08-01"),
    fact("2024-01-01", "2024-06-30", 210, "2024-08-01"),  # year-to-date: not a quarter
    fact("2024-07-01", "2024-09-30", 120, "2024-11-01"),
    fact("2024-01-01", "2024-12-31", 460, "2025-02-15", "10-K"),
]


def test_q4_is_derived_from_the_annual_figure():
    df = quarterly_revenue(doc(**{NEW_TAG: FY2024}))
    assert list(df.revenue) == [100, 110, 120, 130]
    q4 = df.iloc[-1]
    assert (
        q4.derived and q4.period_start == date(2024, 10, 1) and q4.period_end == date(2024, 12, 31)
    )
    assert q4.filed == date(2025, 2, 15) and q4.form == "10-K"
    assert not df.derived.iloc[:3].any()


def test_q4_not_derived_when_a_quarter_is_missing():
    df = quarterly_revenue(doc(**{NEW_TAG: [f for f in FY2024 if f["end"] != "2024-06-30"]}))
    assert list(df.revenue) == [100, 120]


def test_reported_q4_is_not_overwritten():
    facts = [*FY2024, fact("2024-10-01", "2024-12-31", 131, "2025-02-15", "10-K")]
    df = quarterly_revenue(doc(**{NEW_TAG: facts}))
    assert list(df.revenue) == [100, 110, 120, 131] and not df.derived.any()


def test_point_in_time_keeps_the_first_filed_value():
    restated = fact("2024-01-01", "2024-03-31", 95, "2025-05-01")  # comparative, a year later
    df = quarterly_revenue(doc(**{NEW_TAG: [restated, *FY2024]}))
    q1 = df.iloc[0]
    assert q1.revenue == 100 and q1.filed == date(2024, 5, 1)


def test_tags_are_unioned_with_priority():
    old = [
        fact("2017-01-01", "2017-03-31", 50, "2017-05-01"),
        fact("2024-01-01", "2024-03-31", 999, "2024-05-01"),  # loses to the newer tag
    ]
    df = quarterly_revenue(doc(**{OLD_TAG: old, NEW_TAG: FY2024}))
    assert df.iloc[0].revenue == 50 and df.iloc[0].tag == OLD_TAG
    assert df[df.period_end == date(2024, 3, 31)].revenue.item() == 100


def test_52_week_fiscal_calendars_are_accepted():
    facts = [
        fact("2023-12-31", "2024-03-30", 100, "2024-05-01"),
        fact("2024-03-31", "2024-06-29", 110, "2024-08-01"),
        fact("2024-06-30", "2024-09-28", 120, "2024-11-01"),
        fact("2023-12-31", "2024-12-28", 460, "2025-02-15", "10-K"),
    ]
    df = quarterly_revenue(doc(**{NEW_TAG: facts}))
    assert list(df.revenue) == [100, 110, 120, 130]


def test_empty_document():
    df = quarterly_revenue({"facts": {}})
    assert df.empty and "revenue" in df.columns
