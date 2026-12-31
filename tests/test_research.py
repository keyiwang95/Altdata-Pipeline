from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from altdata.research import signal as sig
from altdata.research.adjust import adjust_daily, adjust_series, robust_z

WEEKDAY = np.array([1.08, 1.06, 1.05, 1.03, 0.98, 0.88, 0.92])


def daily_series(n: int = 900, seed: int = 1) -> tuple[pd.Series, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-01", periods=n, freq="D")
    base = (
        20_000 * np.exp(np.linspace(0, 0.4, n)) * WEEKDAY[idx.dayofweek] * rng.lognormal(0, 0.08, n)
    )
    spikes = np.zeros(n, dtype=bool)
    spikes[rng.choice(np.arange(30, n - 30), size=9, replace=False)] = True
    values = base.copy()
    values[spikes] *= 6
    return pd.Series(values, index=idx), spikes, base


def test_robust_z_is_not_masked_by_the_outlier():
    x = np.array([1.0, 1.1, 0.9, 1.05, 0.95, 50.0])
    assert robust_z(x)[-1] > 50  # an ordinary z-score would give about 2
    assert (robust_z(np.ones(5)) == 0).all()


def test_planted_spikes_are_found_and_replaced():
    series, spikes, base = daily_series()
    out = adjust_series(series)
    assert (out.is_anomaly.to_numpy() == spikes).all()
    # Replaced days land near the spike-free value; other days are untouched.
    assert np.abs(np.log(out.views_adj.to_numpy()[spikes] / base[spikes])).max() < 0.25
    assert (out.views_adj[~spikes] == out.views[~spikes]).all()


def test_weekly_cycle_is_not_flagged_and_dips_are_kept():
    series, _, _ = daily_series()
    series.iloc[400] *= 0.2  # an outage-like dip
    clean = series.copy()
    assert not adjust_series(clean).is_anomaly.iloc[400]


def test_gaps_are_bridged_but_not_reported_as_observations():
    series, _, _ = daily_series()
    gappy = series.drop(series.index[200:205])
    df = gappy.rename("views").rename_axis("date").reset_index().assign(ticker="X")
    out = adjust_daily(df)
    assert len(out) == len(gappy) and not out.views.isna().any()


def test_short_series_pass_through_unadjusted():
    series, _, _ = daily_series(n=120)
    out = adjust_series(series)
    assert not out.is_anomaly.any() and (out.views_adj == out.views).all()


# --------------------------------------------------------------------------
def panel(
    beta: float, n_companies: int = 12, n_quarters: int = 28, seed: int = 0, filing_lag: int = 35
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ends = pd.date_range("2019-03-31", periods=n_quarters, freq="QE")
    rows = []
    for i in range(n_companies):
        mean, prev = rng.uniform(0.05, 0.3), np.nan
        g = mean
        for end in ends:
            g = mean + 0.6 * (g - mean) + rng.normal(0, 0.05)
            rows.append(
                {
                    "ticker": f"C{i:02d}",
                    "period_end": end,
                    "filed": end + pd.Timedelta(days=filing_lag),
                    "is_reported": True,
                    "calendar_quarter": f"{end.year}Q{end.quarter}",
                    "revenue_yoy": g,
                    "attention_yoy": beta * g + rng.normal(0, 0.03),
                    "prev_revenue_yoy": prev,
                }
            )
            prev = g
    df = pd.DataFrame(rows)
    df["attention_yoy_60d"] = df["attention_yoy"]
    return df


def test_informative_signal_is_detected_by_all_three_tests():
    df = sig.research_frame(panel(beta=0.8))
    ic, reg, wf = sig.rank_ic(df), sig.panel_regression(df), sig.walk_forward(df)
    assert ic.mean_ic > 0.5 and ic.ci_low > 0 and ic.hit_rate > 0.9
    assert reg.t_stat > 5 and reg.n_companies == 12 and 0 < reg.r2_within < 1
    assert wf.rmse_reduction > 0.1 and wf.dm_p_value < 0.01


def test_uninformative_signal_is_not_given_credit():
    df = sig.research_frame(panel(beta=0.0))
    ic, reg, wf = sig.rank_ic(df), sig.panel_regression(df), sig.walk_forward(df)
    assert ic.ci_low < 0 < ic.ci_high
    assert abs(reg.t_stat) < 2.5
    assert wf.rmse_reduction < 0.02 and wf.dm_p_value > 0.05


def test_walk_forward_never_trains_on_unfiled_results():
    # A slow filer: results arrive 100 days after quarter end, i.e. after the
    # next quarter has already closed. Poison every result that was not yet
    # public when the last quarter ended; if the final forecast trained on
    # any of them it would blow up.
    df = sig.research_frame(panel(beta=0.8, filing_lag=100))
    last = df.period_end.max()
    poisoned = df.copy()
    late = (pd.to_datetime(poisoned.filed) >= last) & (poisoned.period_end < last)
    assert late.any()
    poisoned.loc[late, "revenue_yoy"] = 1e6
    a = sig.walk_forward_predictions(df)
    b = sig.walk_forward_predictions(poisoned)
    final = a.period_end == last
    assert np.allclose(a.loc[final, "pred_signal"], b.loc[final, "pred_signal"])


def test_nowcast_prefers_full_window_then_falls_back():
    df = panel(beta=0.8)
    last = df.period_end.max()
    df.loc[df.period_end == last, ["is_reported", "revenue_yoy"]] = [False, np.nan]
    df.loc[(df.period_end == last) & (df.ticker != "C00"), "attention_yoy"] = np.nan
    out = sig.nowcast(df).set_index("ticker")
    assert len(out) == 12
    assert out.loc["C00", "window"] == "full" and (out.drop("C00").window == "first_60d").all()
    assert out.nowcast.between(-0.5, 1.0).all()


def test_too_little_history_returns_nan_not_an_error():
    df = sig.research_frame(panel(beta=0.8, n_quarters=5))
    wf = sig.walk_forward(df)
    assert wf.n_predictions == 0 and np.isnan(wf.rmse_reduction)
    assert sig.nowcast(pd.DataFrame(columns=df.columns).astype({"is_reported": bool})).empty


def test_evaluate_shape():
    res = sig.evaluate(panel(beta=0.8))
    assert set(res) == {"signal", "n_obs", "rank_ic", "panel", "walk_forward"}
    assert res["n_obs"] == pytest.approx(12 * 27)
