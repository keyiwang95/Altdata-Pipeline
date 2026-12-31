"""Seasonal decomposition and anomaly handling for daily attention.

Wikipedia traffic has a strong weekly cycle and occasional news spikes (a
scandal, a death, a viral clip) that are attention without demand. Left in,
one spike day can outweigh a month of ordinary traffic in a quarterly total.

For each company we fit a robust STL on log views (weekly period), score the
residual with a MAD-based z-score, and replace flagged days with the fitted
trend + seasonal value. The raw series is kept alongside.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL

from altdata.config import Settings

Z_THRESHOLD = 4.0
MIN_OBS = 182  # the smoothers below need about half a year
SEASONAL_SMOOTHER = 53  # odd; ~1 year of each weekday
TREND_SMOOTHER = 91  # odd; ~1 quarter
MAD_TO_SIGMA = 1.4826  # scales the MAD to a normal standard deviation


def robust_z(x: np.ndarray) -> np.ndarray:
    """z-scores from the median and MAD, so outliers cannot hide themselves."""
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    if mad == 0 or np.isnan(mad):
        return np.zeros_like(x, dtype=float)
    return (x - med) / (MAD_TO_SIGMA * mad)


def adjust_series(views: pd.Series, z_threshold: float = Z_THRESHOLD) -> pd.DataFrame:
    """Decompose one daily series indexed by date.

    Returns columns: views, trend, seasonal, resid_z, is_anomaly, views_adj,
    is_imputed. Missing days are filled by interpolation so STL sees a regular
    grid; they are flagged and never counted as observations downstream.
    """
    idx = pd.date_range(views.index.min(), views.index.max(), freq="D")
    raw = views.reindex(idx).astype(float)
    imputed = raw.isna()
    log_v = np.log1p(raw).interpolate(limit_direction="both")

    out = pd.DataFrame({"views": raw, "is_imputed": imputed}, index=idx)
    if len(log_v) < MIN_OBS:
        out["trend"] = out["seasonal"] = np.nan
        out["resid_z"] = 0.0
        out["is_anomaly"] = False
        out["views_adj"] = raw
        return out

    # Wide smoothers on purpose. With the defaults the seasonal and trend
    # terms chase day-to-day noise, the residual scale shrinks, and ordinary
    # days get flagged. A stable weekly shape (about a year of each weekday)
    # and a quarter-length trend leave the noise in the residual where the
    # z-score can measure it.
    fit = STL(log_v, period=7, seasonal=SEASONAL_SMOOTHER, trend=TREND_SMOOTHER, robust=True).fit()
    z = robust_z(fit.resid.to_numpy())
    out["trend"] = fit.trend
    out["seasonal"] = fit.seasonal
    out["resid_z"] = z
    # Only upward spikes are news events; a low day is usually a real lull or
    # an outage and is left alone.
    out["is_anomaly"] = (z > z_threshold) & ~imputed
    expected = np.expm1(fit.trend + fit.seasonal)
    out["views_adj"] = np.where(out.is_anomaly, expected, raw)
    return out


def adjust_daily(daily: pd.DataFrame, z_threshold: float = Z_THRESHOLD) -> pd.DataFrame:
    """Apply :func:`adjust_series` per ticker to a (ticker, date, views) frame."""
    frames = []
    for ticker, grp in daily.groupby("ticker", sort=True):
        series = grp.set_index(pd.to_datetime(grp["date"]))["views"].sort_index()
        adj = adjust_series(series, z_threshold)
        adj = adj[~adj.is_imputed].drop(columns="is_imputed")
        adj.insert(0, "ticker", ticker)
        frames.append(adj.rename_axis("date").reset_index())
    out = pd.concat(frames, ignore_index=True)
    out["date"] = out["date"].dt.date
    return out


def build_adjusted(settings: Settings) -> pd.DataFrame:
    daily = pd.read_parquet(settings.gold_company_daily, columns=["ticker", "date", "views"])
    out = adjust_daily(daily)
    settings.gold_company_daily_adjusted.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(settings.gold_company_daily_adjusted, index=False)
    return out
