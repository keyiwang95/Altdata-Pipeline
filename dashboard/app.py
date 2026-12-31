"""Streamlit dashboard: `streamlit run dashboard/app.py`.

Reads only the pipeline's outputs (DuckDB marts, the adjusted Parquet file
and the JSON reports); it computes nothing the pipeline has not already
computed, so the numbers here always match the research note.
"""

from __future__ import annotations

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from altdata.config import Settings, load_universe
from altdata.graph.build import build_graph, peers
from altdata.research import signal as sig
from altdata.transform.warehouse import read_table

# Categorical slots 1 and 2 of a colour-blind-validated palette. Colour follows
# the measure (attention = blue, revenue = orange) on every chart.
BLUE, ORANGE, MUTED = "#257de0", "#f47230", "#9c9c9c"

st.set_page_config(page_title="Attention vs revenue", layout="wide")
settings = Settings()


@st.cache_data(ttl=300)
def load() -> tuple[pd.DataFrame, pd.DataFrame, list[dict], dict]:
    mart = read_table(settings, "mart_signal")
    daily = pd.read_parquet(settings.gold_company_daily_adjusted)
    quality = json.loads((settings.reports / "quality_report.json").read_text())
    results = json.loads((settings.reports / "results.json").read_text())
    return mart, daily, quality, results


def layout(fig: go.Figure, y_title: str, y_format: str | None = None) -> go.Figure:
    fig.update_layout(
        height=340,
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
        legend={"orientation": "h", "y": 1.12, "x": 0},
        hovermode="x unified",
        yaxis={"title": y_title, "tickformat": y_format},
    )
    return fig


if not settings.warehouse.exists():
    st.title("Attention vs revenue")
    st.info("No data yet. Run `altdata run --source sample` (or `--source live`) first.")
    st.stop()

mart, daily, quality, results = load()
universe = load_universe()

st.title("Does Wikipedia attention lead reported revenue?")
if settings.is_synthetic:
    st.warning(
        "Synthetic sample data with a planted relationship. These numbers test the "
        "pipeline; they are not findings about real companies."
    )

# ---- headline -----------------------------------------------------------
full = results["full"]
c1, c2, c3, c4 = st.columns(4)
c1.metric(
    "Mean rank IC",
    f"{full['rank_ic']['mean_ic']:.2f}",
    help="Average cross-sectional Spearman correlation per quarter",
)
c2.metric(
    "Out-of-sample RMSE reduction",
    f"{full['walk_forward']['rmse_reduction']:.1%}",
    help="Versus a model using last quarter's revenue growth only",
)
c3.metric(
    "Panel t-stat",
    f"{full['panel']['t_stat']:.1f}",
    help="Attention coefficient, company fixed effects, clustered errors",
)
c4.metric(
    "Median lead",
    f"{mart.loc[mart.is_reported, 'lead_days'].median():.0f} days",
    help="Quarter end to filing date",
)

# ---- company view -------------------------------------------------------
tickers = sorted(mart["ticker"].unique())
left, right = st.columns([1, 3])
ticker = left.selectbox("Company", tickers, format_func=lambda t: f"{t} · {universe.get(t).name}")
log_scale = left.checkbox("Log scale", value=True, help="Spikes are 5-10x a normal day")
company = universe.get(ticker)
left.caption(f"Sector: {company.sector}")
left.caption("Peers: " + (", ".join(peers(build_graph(universe), ticker)) or "none in universe"))
left.caption("Articles: " + ", ".join(a.title.replace("_", " ") for a in company.articles))

d = daily[daily["ticker"] == ticker].sort_values("date")
spikes = d[d["is_anomaly"]]
fig = go.Figure()
fig.add_scatter(
    x=d["date"],
    y=d["views_adj"],
    name="Daily views (spikes removed)",
    mode="lines",
    line={"color": BLUE, "width": 1.5},
)
fig.add_scatter(
    x=spikes["date"],
    y=spikes["views"],
    name="Removed news spike (raw value)",
    mode="markers",
    marker={
        "color": ORANGE,
        "size": 8,
        "symbol": "diamond",
        "line": {"color": "white", "width": 1},
    },
)
if log_scale:
    fig.update_yaxes(type="log")
right.subheader("Daily attention")
right.plotly_chart(layout(fig, "Pageviews per day", ",.0f"), width="stretch")

m = mart[mart["ticker"] == ticker].sort_values("period_end")
fig = go.Figure()
fig.add_scatter(
    x=m["period_end"],
    y=m["attention_yoy"],
    name="Attention growth",
    mode="lines+markers",
    line={"color": BLUE, "width": 2},
    marker={"size": 8},
)
fig.add_scatter(
    x=m["period_end"],
    y=m["revenue_yoy"],
    name="Revenue growth (reported)",
    mode="lines+markers",
    line={"color": ORANGE, "width": 2},
    marker={"size": 8, "symbol": "square"},
)
st.subheader("Year-over-year growth by fiscal quarter")
st.plotly_chart(layout(fig, "Log growth, year over year", ".0%"), width="stretch")
with st.expander("Table view"):
    st.dataframe(
        m[
            [
                "period_end",
                "is_reported",
                "revenue",
                "revenue_yoy",
                "attention_yoy",
                "attention_yoy_60d",
                "anomaly_days",
                "filed",
                "lead_days",
            ]
        ],
        hide_index=True,
    )

# ---- cross-section ------------------------------------------------------
a, b = st.columns(2)
frame = sig.research_frame(mart)
others, mine = frame[frame["ticker"] != ticker], frame[frame["ticker"] == ticker]
fig = go.Figure()
fig.add_scatter(
    x=others["attention_yoy"],
    y=others["revenue_yoy"],
    name="Other companies",
    mode="markers",
    marker={"color": MUTED, "size": 8, "opacity": 0.6},
    text=others["ticker"],
    hovertemplate="%{text}: %{x:.1%}, %{y:.1%}<extra></extra>",
)
fig.add_scatter(
    x=mine["attention_yoy"],
    y=mine["revenue_yoy"],
    name=ticker,
    mode="markers",
    marker={"color": BLUE, "size": 10, "symbol": "diamond", "line": {"color": "white", "width": 1}},
    hovertemplate=ticker + ": %{x:.1%}, %{y:.1%}<extra></extra>",
)
fig = layout(fig, "Revenue growth", ".0%")
fig.update_layout(hovermode="closest", xaxis={"title": "Attention growth", "tickformat": ".0%"})
a.subheader("All company-quarters")
a.plotly_chart(fig, width="stretch")

ic = sig.ic_by_quarter(frame)
fig = go.Figure()
fig.add_bar(
    x=ic.index,
    y=ic.to_numpy(),
    marker={"color": BLUE, "cornerradius": 4},
    hovertemplate="%{x}: IC %{y:.2f}<extra></extra>",
)
b.subheader("Rank IC by calendar quarter")
b.plotly_chart(layout(fig, "Spearman rank correlation", ".2f"), width="stretch")

# ---- nowcast and quality -------------------------------------------------
a, b = st.columns(2)
a.subheader("Nowcast: unreported quarter")
now = sig.nowcast(mart)
if now.empty:
    a.caption("No unreported quarter has enough attention data yet.")
else:
    now["period_end"] = pd.to_datetime(now["period_end"]).dt.date
    a.dataframe(
        now.style.format({"attention_yoy": "{:.1%}", "baseline": "{:.1%}", "nowcast": "{:.1%}"}),
        hide_index=True,
    )
b.subheader("Data quality")
q = pd.DataFrame(quality)
q["status"] = [
    "✓ pass" if p else ("✗ fail" if s == "error" else "! warn")
    for p, s in zip(q["passed"], q["severity"], strict=True)
]
b.dataframe(q[["status", "name", "detail"]], hide_index=True)
