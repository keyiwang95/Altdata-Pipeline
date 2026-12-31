"""Prefect orchestration: the pipeline steps as a DAG with retries.

    python -m altdata.flows.prefect_flow            # one run, sample data
    prefect deploy ...                              # or schedule `daily_refresh`

Ingestion is the only step that talks to the network, so it is the only one
with retries. A failed quality gate fails the run and nothing downstream is
rebuilt, leaving the previous warehouse and report in place.
"""

from __future__ import annotations

from datetime import date

from prefect import flow, task

from altdata.config import Settings, load_universe
from altdata.flows import pipeline as steps
from altdata.flows.pipeline import Source


@task(retries=3, retry_delay_seconds=[30, 120, 600])
def ingest(source: Source) -> dict:
    return steps.step_ingest(load_universe(), Settings(), source)


@task
def transform() -> dict:
    return steps.step_transform(load_universe(), Settings())


@task
def quality(source: Source) -> int:
    as_of = date.today() if source == "live" else None
    return len(steps.step_quality(load_universe(), Settings(), as_of))


@task
def research() -> dict:
    return steps.step_research(load_universe(), Settings())


@flow(name="altdata-daily-refresh")
def daily_refresh(source: Source = "live") -> dict:
    ingested = ingest(source)
    transformed = transform(wait_for=[ingested])
    checked = quality(source, wait_for=[transformed])
    return research(wait_for=[checked])


if __name__ == "__main__":
    print(daily_refresh("sample"))
