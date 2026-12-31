"""Render the research results as a short Markdown note."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pandas as pd

from altdata.config import Settings
from altdata.research import signal as sig
from altdata.transform.warehouse import read_table

SYNTHETIC_BANNER = (
    "> **Synthetic data.** This note was generated from the sample generator, which "
    "plants a relationship between attention and revenue. The numbers check that the "
    "pipeline recovers a known answer; they say nothing about real companies.\n"
)


def _pct(x: float) -> str:
    return "n/a" if pd.isna(x) else f"{100 * x:.1f}%"


def _num(x: float, digits: int = 2) -> str:
    return "n/a" if pd.isna(x) else f"{x:.{digits}f}"


def _verdict(res: dict) -> str:
    wf, ic = res["walk_forward"], res["rank_ic"]
    if pd.isna(wf["rmse_reduction"]):
        return "There is not enough history to run the out-of-sample test."
    helped = wf["rmse_reduction"] > 0 and wf["dm_p_value"] < 0.05
    ranked = ic["ci_low"] > 0
    if helped and ranked:
        return (
            "Attention growth ranks companies in the right order and reduces "
            "out-of-sample error beyond a persistence baseline."
        )
    if helped or ranked:
        return (
            "The evidence is mixed: one of the two tests (cross-sectional ranking, "
            "out-of-sample error) supports the signal and the other does not."
        )
    return (
        "Attention growth does not add information beyond last quarter's revenue "
        "growth on this sample."
    )


def render(settings: Settings) -> str:
    mart = read_table(settings, "mart_signal")
    full = sig.evaluate(mart, "attention_yoy")
    early = sig.evaluate(mart, "attention_yoy_60d")
    now = sig.nowcast(mart)
    reported = mart[mart["is_reported"]]
    lead = reported["lead_days"].median()

    lines = ["# Does Wikipedia attention lead reported revenue?", ""]
    if settings.is_synthetic:
        lines += [SYNTHETIC_BANNER]
    lines += [
        f"_Generated {datetime.now(UTC):%Y-%m-%d %H:%M} UTC from "
        f"{reported['ticker'].nunique()} companies and {full['n_obs']} company-quarters._",
        "",
        "## Summary",
        "",
        _verdict(full),
        f"The full-quarter signal is available a median of {_num(lead, 0)} days before "
        "the company reports.",
        "",
        "## Results",
        "",
        "| Test | Full quarter | First 60 days |",
        "|---|---|---|",
    ]
    rows = [
        ("Mean rank IC", lambda r: _num(r["rank_ic"]["mean_ic"])),
        (
            "IC 95% interval (bootstrap)",
            lambda r: f"{_num(r['rank_ic']['ci_low'])} to {_num(r['rank_ic']['ci_high'])}",
        ),
        ("Quarters with positive IC", lambda r: _pct(r["rank_ic"]["hit_rate"])),
        ("Panel beta (company fixed effects)", lambda r: _num(r["panel"]["beta"])),
        ("Panel t-stat (clustered)", lambda r: _num(r["panel"]["t_stat"])),
        ("Out-of-sample RMSE, baseline", lambda r: _num(r["walk_forward"]["rmse_baseline"], 4)),
        (
            "Out-of-sample RMSE, with signal",
            lambda r: _num(r["walk_forward"]["rmse_with_signal"], 4),
        ),
        ("RMSE reduction", lambda r: _pct(r["walk_forward"]["rmse_reduction"])),
        ("Diebold-Mariano p-value", lambda r: _num(r["walk_forward"]["dm_p_value"], 3)),
    ]
    lines += [f"| {name} | {fn(full)} | {fn(early)} |" for name, fn in rows]

    lines += ["", "## Nowcast for the unreported quarter", ""]
    if now.empty:
        lines.append("No unreported quarter has enough attention data yet.")
    else:
        lines += [
            "Log year-over-year revenue growth. Baseline uses last quarter's growth only.",
            "",
            "| Ticker | Quarter end | Signal window | Attention YoY | Baseline | Nowcast |",
            "|---|---|---|---|---|---|",
        ]
        for r in now.itertuples():
            lines.append(
                f"| {r.ticker} | {pd.Timestamp(r.period_end):%Y-%m-%d} | {r.window} "
                f"| {_pct(r.attention_yoy)} | {_pct(r.baseline)} | {_pct(r.nowcast)} |"
            )

    lines += [
        "",
        "## Method and limitations",
        "",
        "- Growth rates are log year-over-year changes on each company's own fiscal quarters.",
        "- Revenue is point-in-time: the first-filed value, with its filing date.",
        "- News spikes are removed with a robust STL residual filter before aggregation.",
        "- The out-of-sample test trains only on results filed before the test quarter ended.",
        "- Small cross-section: with about 15 names, a quarterly IC is noisy by construction.",
        "- Survivorship: the universe was chosen today, so companies that failed are absent.",
        "- Wikipedia attention measures curiosity, not purchases; the sign of the link can "
        "flip for a company in trouble.",
        "- This forecasts reported revenue growth, not returns. Whether the market already "
        "prices it is a separate question this note does not test.",
        "",
    ]
    return "\n".join(lines)


def write_report(settings: Settings) -> str:
    text = render(settings)
    settings.reports.mkdir(parents=True, exist_ok=True)
    (settings.reports / "research_note.md").write_text(text)
    mart = read_table(settings, "mart_signal")
    results = {
        "synthetic": settings.is_synthetic,
        "full": sig.evaluate(mart, "attention_yoy"),
        "first_60d": sig.evaluate(mart, "attention_yoy_60d"),
    }
    (settings.reports / "results.json").write_text(json.dumps(results, indent=2))
    return text
