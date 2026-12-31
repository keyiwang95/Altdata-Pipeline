# altdata-pipeline

[![CI](https://github.com/keyiwang95/altdata-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/keyiwang95/altdata-pipeline/actions/workflows/ci.yml)

An end-to-end alternative-data research pipeline that asks one question:

> **Does public attention to a company on Wikipedia tell us about its revenue growth before the company reports it?**

It ingests daily Wikipedia pageviews and SEC filings for 15 consumer-facing US companies, turns them into a point-in-time research table, tests the signal three ways, and serves the result as a research note and a dashboard.

![Dashboard](docs/dashboard.png)

*The screenshot shows the bundled synthetic sample, which is labelled as such everywhere it appears. See [Results](#results).*

## Quick start

Requires Python 3.11+ and Java 17+ (for Spark).

```bash
pip install -e ".[dev,dashboard,llm,orchestration]"

# Offline: synthetic data, about 30 seconds
ALTDATA_DATA_DIR=data/sample altdata run --source sample
ALTDATA_DATA_DIR=data/sample streamlit run dashboard/app.py

# Live: real pageviews and filings (both APIs are free and need no key)
export ALTDATA_USER_AGENT="your-name your@email"   # required by both APIs
altdata validate-universe                          # check Wikipedia titles
ALTDATA_DATA_DIR=data/live altdata -v run --source live
```

Or with Docker: `docker compose run --rm pipeline run --source sample`, then `docker compose up dashboard`.

## Architecture

```mermaid
flowchart LR
    W[Wikimedia pageviews API] --> B1[(bronze: JSON lines)]
    S[SEC EDGAR company facts] --> B2[(bronze: raw JSON)]
    U[universe.yaml] --> G[knowledge graph]
    B1 --> SP[PySpark: dedupe, validate]
    SP --> SI[(silver: Parquet)]
    G -- article to company --> GD
    SI --> GD[PySpark: company roll-up] --> GO[(gold: daily)]
    B2 --> PIT[point-in-time revenue, derived Q4] --> SR[(silver: revenue)]
    GO --> Q{quality gate}
    SR --> Q
    Q --> ADJ[STL + anomaly filter]
    ADJ --> SQL[DuckDB SQL marts]
    SR --> SQL
    SQL --> R[rank IC, panel regression, walk-forward]
    R --> N[research note]
    R --> D[Streamlit dashboard]
```

| Layer | Code | What it does |
|---|---|---|
| Ingestion | `ingest/wikimedia.py`, `ingest/edgar.py`, `http.py` | Incremental pulls with watermarks, client-side rate limiting, retries with backoff |
| Transform | `transform/spark_jobs.py` | Bronze to silver to gold in PySpark, partitioned Parquet |
| Entities | `graph/build.py` | Knowledge graph of companies, articles and sectors; Neo4j Cypher export |
| Quality | `quality/checks.py` | Nine checks; error-severity failures stop the run |
| Research prep | `research/adjust.py` | Robust STL decomposition and news-spike removal |
| Marts | `transform/sql/*.sql` | Fiscal-quarter alignment and year-over-year growth in DuckDB SQL |
| Research | `research/signal.py` | Rank IC, panel regression, walk-forward test, nowcast |
| LLM | `llm/extract.py`, `llm/evaluate.py` | KPI extraction from earnings text with grounding checks |
| Orchestration | `flows/` | Plain step functions, a Prefect flow, a scheduled GitHub Action |
| Delivery | `research/report.py`, `dashboard/app.py` | Markdown research note and Streamlit dashboard |

## Why this data

| Source | Cost and access | History | Verdict |
|---|---|---|---|
| **Wikipedia pageviews** | Free, no key, CC0 licence, official API | Daily since July 2015 | **Used.** Clean, stable, per-entity, long enough to test |
| **SEC EDGAR company facts** | Free, no key, official API | XBRL since about 2009 | **Used** as ground truth for revenue |
| Google Trends | Official API is an invite-only alpha; the unofficial `pytrends` library is archived | 5 years | Rejected: no dependable free access |
| App rankings, web traffic, job postings | Paid vendors, or scraping against terms of service | Varies | Rejected: not free, or not clean to obtain |

## Design decisions

**Point-in-time revenue.** Filings restate earlier periods. `edgar.py` keeps the first-filed value and its filing date for each quarter, so a backtest only sees what was public at the time. Q4 is never reported on its own, so it is derived as the annual figure minus Q1 to Q3, and only when all three are present.

**Fiscal calendars.** Companies close quarters on different dates (Zoom's year ends in January). The attention mart uses a SQL range join against each company's own quarter boundaries rather than calendar quarters.

**Seasonality without a model.** Year-over-year growth on the identical fiscal window cancels the seasonal pattern. Daily means with a 90% coverage floor keep the ratio honest when days are missing.

**News spikes are not demand.** A single viral day can outweigh a month of normal traffic. A robust STL fit on log views plus a MAD-based z-score flags upward spikes and replaces them with the fitted value. The smoother widths are deliberately wide: with the statsmodels defaults the fit chases daily noise and flags about 3% of ordinary days.

**Three tests, in increasing order of difficulty.** Cross-sectional rank IC with a bootstrap interval over quarters; a panel regression with company fixed effects and company-clustered errors; and an expanding-window out-of-sample comparison against a persistence baseline, scored with a Diebold-Mariano test. Revenue growth is persistent, so only the last test shows whether attention adds anything new.

**No look-ahead in the walk-forward test.** Each forecast trains only on results *filed* before the test quarter ended. A test poisons the unfiled rows and asserts the forecast does not move.

**Idempotent by construction.** Bronze is append-only, silver de-duplicates with a window function (latest ingestion wins), and partitions are overwritten dynamically. Re-running any step gives the same output.

**LLM output is untrusted.** The extractor must answer through a JSON schema, and every KPI is rejected unless its evidence quote appears verbatim in the source and contains the stated number. A regex baseline implements the same interface as a fallback and a benchmark.

**Entity mapping as a graph.** Which articles roll up to which company is read from the knowledge graph, so adding a product or brand is a config change. `altdata validate-universe` checks every title against Wikipedia, because the pageviews API does not follow redirects and a renamed article silently loses its traffic.

## Results

**This repository does not yet contain results on real data.** Run `altdata run --source live`, or trigger the *Refresh (live data)* GitHub Action, and the research note is written to `data/live/reports/research_note.md`.

The bundled sample is synthetic. Its generator plants a known relationship (attention growth = 0.6 x revenue growth + noise) so the estimators can be checked against a ground truth: the end-to-end test asserts the pipeline recovers that slope, finds the planted news spikes, and ignores a planted restatement. Sample output proves the code is correct. It is not evidence about any company.

## Limitations

- **Small universe.** With 15 names, a quarterly rank IC is noisy by construction.
- **Survivorship.** The universe was picked today, so companies that failed or were acquired are absent.
- **Attention is not purchase intent.** Pageviews rise on scandals too; the anomaly filter removes spikes, not sustained bad news.
- **Revenue, not returns.** The pipeline forecasts reported growth. Whether the market already prices it is not tested.
- **English Wikipedia only**, which under-represents non-US demand.
- **LLM extraction** runs on text you supply; fetching earnings releases from EDGAR is not implemented.

## Development

```bash
make lint    # ruff + mypy
make test    # pytest with coverage (64 tests; Spark tests need Java 17+)
```

CI runs lint, type checks and tests on Python 3.11 and 3.12, then builds the Docker image and runs the pipeline inside it.

Set `ANTHROPIC_API_KEY` to use the LLM backend for `altdata extract` and `altdata eval-extract`; without it the regex baseline runs.

## Licence

MIT. Wikipedia pageview data is CC0. SEC EDGAR data is public domain.
