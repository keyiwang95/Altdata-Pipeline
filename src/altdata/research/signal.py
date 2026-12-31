"""Does attention growth tell us anything about revenue growth?

Three views of the same question, from least to most demanding:

1. **Rank IC**: within each calendar quarter, do companies with faster
   attention growth also post faster revenue growth? (Spearman, cross-section.)
2. **Panel regression**: after company fixed effects and last quarter's
   revenue growth, is attention still informative? (Cluster-robust errors.)
3. **Walk-forward**: fitting only on the past, does adding attention reduce
   out-of-sample error versus a persistence baseline?

Only (3) is a fair test of usefulness: revenue growth is persistent, so any
smooth series looks predictive in-sample.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

TARGET = "revenue_yoy"
SIGNAL = "attention_yoy"
BASELINE = "prev_revenue_yoy"


@dataclass(frozen=True)
class ICResult:
    mean_ic: float
    t_stat: float
    hit_rate: float
    n_quarters: int
    ci_low: float
    ci_high: float


@dataclass(frozen=True)
class PanelResult:
    beta: float
    std_err: float
    t_stat: float
    p_value: float
    n_obs: int
    n_companies: int
    r2_within: float


@dataclass(frozen=True)
class WalkForwardResult:
    rmse_baseline: float
    rmse_with_signal: float
    rmse_reduction: float  # fraction; positive = the signal helps
    dm_p_value: float  # one-sided Diebold-Mariano: is the improvement real?
    n_predictions: int


def research_frame(mart: pd.DataFrame, signal: str = SIGNAL) -> pd.DataFrame:
    """Reported quarters with a complete (target, signal, baseline) row."""
    df = mart[mart["is_reported"]].dropna(subset=[TARGET, signal, BASELINE]).copy()
    df["period_end"] = pd.to_datetime(df["period_end"])
    return df.sort_values(["period_end", "ticker"]).reset_index(drop=True)


def ic_by_quarter(df: pd.DataFrame, signal: str = SIGNAL, min_names: int = 5) -> pd.Series:
    """Spearman rank correlation of signal vs target within each quarter."""
    out = {}
    for quarter, grp in df.groupby("calendar_quarter"):
        if len(grp) >= min_names and grp[signal].nunique() > 1 and grp[TARGET].nunique() > 1:
            out[quarter] = stats.spearmanr(grp[signal], grp[TARGET]).statistic
    return pd.Series(out, name="ic", dtype=float).sort_index()


def rank_ic(df: pd.DataFrame, signal: str = SIGNAL, n_boot: int = 2000, seed: int = 0) -> ICResult:
    ic = ic_by_quarter(df, signal)
    n = len(ic)
    if n < 2:
        return ICResult(float("nan"), float("nan"), float("nan"), n, float("nan"), float("nan"))
    mean = float(ic.mean())
    t = mean / (ic.std(ddof=1) / np.sqrt(n))
    # Bootstrap over quarters: the quarter is the independent unit, not the row.
    rng = np.random.default_rng(seed)
    boots = rng.choice(ic.to_numpy(), size=(n_boot, n), replace=True).mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return ICResult(mean, float(t), float((ic > 0).mean()), n, float(lo), float(hi))


def panel_regression(df: pd.DataFrame, signal: str = SIGNAL) -> PanelResult:
    """revenue_yoy ~ signal + prev_revenue_yoy + company fixed effects."""
    model = smf.ols(f"{TARGET} ~ {signal} + {BASELINE} + C(ticker)", data=df)
    # Errors are correlated within a company over time; cluster on it.
    fit = model.fit(
        cov_type="cluster", cov_kwds={"groups": df["ticker"].astype("category").cat.codes}
    )
    within = df[[TARGET, signal, BASELINE]] - df.groupby("ticker")[
        [TARGET, signal, BASELINE]
    ].transform("mean")
    resid_ss = float((fit.resid**2).sum())
    return PanelResult(
        beta=float(fit.params[signal]),
        std_err=float(fit.bse[signal]),
        t_stat=float(fit.tvalues[signal]),
        p_value=float(fit.pvalues[signal]),
        n_obs=int(fit.nobs),
        n_companies=int(df["ticker"].nunique()),
        r2_within=1.0 - resid_ss / float((within[TARGET] ** 2).sum()),
    )


def _fit_predict(train: pd.DataFrame, test: pd.DataFrame, features: list[str]) -> np.ndarray:
    x = np.column_stack([np.ones(len(train)), train[features].to_numpy()])
    coef, *_ = np.linalg.lstsq(x, train[TARGET].to_numpy(), rcond=None)
    return np.column_stack([np.ones(len(test)), test[features].to_numpy()]) @ coef


def walk_forward_predictions(
    df: pd.DataFrame, signal: str = SIGNAL, min_train_quarters: int = 8
) -> pd.DataFrame:
    """Expanding-window forecasts for each quarter from strictly earlier data.

    Training uses only quarters whose results had been *filed* before the test
    quarter ended, so the fit never sees a number that was not yet public.
    """
    preds = []
    quarters = sorted(df["period_end"].unique())
    for q_end in quarters[min_train_quarters:]:
        test = df[df["period_end"] == q_end]
        train = df[pd.to_datetime(df["filed"]) < q_end]
        if train["period_end"].nunique() < min_train_quarters:
            continue
        preds.append(
            pd.DataFrame(
                {
                    "ticker": test["ticker"].to_numpy(),
                    "period_end": q_end,
                    "actual": test[TARGET].to_numpy(),
                    "pred_baseline": _fit_predict(train, test, [BASELINE]),
                    "pred_signal": _fit_predict(train, test, [BASELINE, signal]),
                }
            )
        )
    cols = ["ticker", "period_end", "actual", "pred_baseline", "pred_signal"]
    return pd.concat(preds, ignore_index=True) if preds else pd.DataFrame(columns=cols)


def walk_forward(
    df: pd.DataFrame, signal: str = SIGNAL, min_train_quarters: int = 8
) -> WalkForwardResult:
    p = walk_forward_predictions(df, signal, min_train_quarters)
    if p.empty:
        return WalkForwardResult(float("nan"), float("nan"), float("nan"), float("nan"), 0)
    e_base = (p["actual"] - p["pred_baseline"]) ** 2
    e_sig = (p["actual"] - p["pred_signal"]) ** 2
    rmse_b, rmse_s = float(np.sqrt(e_base.mean())), float(np.sqrt(e_sig.mean()))
    # Diebold-Mariano on per-quarter mean loss differences (one-step forecasts,
    # so no autocorrelation correction is applied).
    d = (e_base - e_sig).groupby(p["period_end"]).mean()
    if len(d) > 1 and d.std(ddof=1) > 0:
        dm = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
        p_value = float(1 - stats.t.cdf(dm, df=len(d) - 1))
    else:
        p_value = float("nan")
    return WalkForwardResult(rmse_b, rmse_s, 1 - rmse_s / rmse_b, p_value, len(p))


def nowcast(mart: pd.DataFrame) -> pd.DataFrame:
    """Forecast revenue growth for each company's not-yet-reported quarter.

    Uses the full-quarter signal once the quarter is complete and the
    first-60-day signal before that. Each is scored by a model trained on the
    same signal, so an early read is never passed through full-quarter
    coefficients.
    """
    cols = ["ticker", "period_end", "window", "attention_yoy", "baseline", "nowcast"]
    out = []
    done: set[str] = set()
    for window, signal in (("full", SIGNAL), ("first_60d", SIGNAL + "_60d")):
        train = research_frame(mart, signal)
        todo = mart[~mart["is_reported"] & ~mart["ticker"].isin(done)]
        todo = todo.dropna(subset=[signal, BASELINE])
        if train.empty or todo.empty:
            continue
        out.append(
            pd.DataFrame(
                {
                    "ticker": todo["ticker"].to_numpy(),
                    "period_end": todo["period_end"].to_numpy(),
                    "window": window,
                    "attention_yoy": todo[signal].to_numpy(),
                    "baseline": _fit_predict(train, todo, [BASELINE]),
                    "nowcast": _fit_predict(train, todo, [BASELINE, signal]),
                }
            )
        )
        done.update(todo["ticker"])
    if not out:
        return pd.DataFrame(columns=cols)
    return pd.concat(out, ignore_index=True).sort_values("ticker").reset_index(drop=True)


def evaluate(mart: pd.DataFrame, signal: str = SIGNAL) -> dict:
    """Run all three tests and return plain dictionaries for reporting."""
    df = research_frame(mart, signal)
    return {
        "signal": signal,
        "n_obs": len(df),
        "rank_ic": asdict(rank_ic(df, signal)),
        "panel": asdict(panel_regression(df, signal)),
        "walk_forward": asdict(walk_forward(df, signal)),
    }
