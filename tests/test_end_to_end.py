"""The whole pipeline on synthetic data, checked against what was planted."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from altdata.cli import app
from altdata.config import Settings, Universe
from altdata.flows.pipeline import step_ingest
from altdata.ingest.sample import PLANTED_BETA
from altdata.research import signal as sig
from altdata.transform.warehouse import read_table

pytestmark = pytest.mark.spark
runner = CliRunner()


def test_outputs_exist_and_are_labelled_synthetic(sample_run: Settings):
    assert sample_run.is_synthetic
    note = (sample_run.reports / "research_note.md").read_text()
    assert "**Synthetic data.**" in note and "| Mean rank IC |" in note
    assert json.loads((sample_run.reports / "results.json").read_text())["synthetic"] is True
    quality = json.loads((sample_run.reports / "quality_report.json").read_text())
    assert all(c["passed"] for c in quality)


def test_revenue_is_complete_and_point_in_time(sample_run: Settings, universe: Universe):
    rev = pd.read_parquet(sample_run.silver_revenue)
    assert set(rev.ticker) == set(universe.tickers)
    assert rev.groupby("ticker").size().min() >= 34
    assert rev.derived.mean() == pytest.approx(0.25, abs=0.03)  # every Q4 is derived
    # The sample plants a restated value filed a year late; it must not leak in.
    assert ((pd.to_datetime(rev.filed) - pd.to_datetime(rev.period_end)).dt.days <= 50).all()


def test_planted_relationship_is_recovered(sample_run: Settings):
    df = sig.research_frame(read_table(sample_run, "mart_signal"))
    slope = np.polyfit(df.revenue_yoy, df.attention_yoy, 1)[0]
    assert slope == pytest.approx(PLANTED_BETA, abs=0.08)
    res = sig.evaluate(read_table(sample_run, "mart_signal"))
    assert res["rank_ic"]["ci_low"] > 0.5
    assert res["walk_forward"]["rmse_reduction"] > 0.1


def test_anomaly_filter_matters(sample_run: Settings):
    daily = pd.read_parquet(sample_run.gold_company_daily_adjusted)
    rate = daily.is_anomaly.mean()
    assert 0.003 < rate < 0.012  # planted at 0.6% of days
    assert (daily.views_adj <= daily.views + 1e-9).all()  # only upward spikes are removed


def test_every_company_gets_a_nowcast(sample_run: Settings, universe: Universe):
    now = sig.nowcast(read_table(sample_run, "mart_signal")).set_index("ticker")
    assert set(now.index) == set(universe.tickers)
    assert now.loc["ZM", "window"] == "full"  # fiscal quarter already over
    assert now.loc["NFLX", "window"] == "first_60d"


def test_live_ingest_refuses_a_synthetic_directory(sample_run: Settings, universe: Universe):
    with pytest.raises(RuntimeError, match="synthetic"):
        step_ingest(universe, sample_run, "live")


def test_cli(sample_run: Settings, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("ALTDATA_DATA_DIR", str(sample_run.data_dir))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    out = runner.invoke(app, ["quality"])
    assert out.exit_code == 0 and out.stdout.count("PASS") == 9

    out = runner.invoke(app, ["graph", "--ticker", "PINS"])
    assert "peers of PINS: SNAP" in out.stdout

    cypher = tmp_path / "graph.cypher"
    assert runner.invoke(app, ["graph", "--cypher", str(cypher)]).exit_code == 0
    assert "MERGE (n:Company {ticker: 'NFLX'})" in cypher.read_text()

    text = tmp_path / "release.txt"
    text.write_text("Revenue was $1.5 billion and net income was $200 million.")
    payload = json.loads(runner.invoke(app, ["extract", str(text)]).stdout)
    assert payload["backend"] == "RuleBasedBackend" and len(payload["kpis"]) == 2

    assert json.loads(runner.invoke(app, ["eval-extract", "--rules"]).stdout)["precision"] > 0.7
    assert runner.invoke(app, ["run", "--source", "nope"]).exit_code != 0


def test_dashboard_renders(sample_run: Settings, monkeypatch: pytest.MonkeyPatch):
    st_testing = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.setenv("ALTDATA_DATA_DIR", str(sample_run.data_dir))
    app_path = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
    at = st_testing.AppTest.from_file(str(app_path), default_timeout=60).run()
    assert not at.exception
    assert len(at.metric) == 4 and at.warning  # headline tiles and the synthetic banner
    at.selectbox[0].select("ZM").run()
    assert not at.exception
