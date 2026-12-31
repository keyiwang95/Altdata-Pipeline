from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from altdata.config import Settings, Universe, load_universe


@pytest.fixture(scope="session")
def universe() -> Universe:
    return load_universe()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(data_dir=tmp_path / "data", user_agent="altdata-tests (test@example.com)")


@pytest.fixture(scope="session")
def spark() -> Iterator:
    from altdata.transform.spark_jobs import build_spark

    session = build_spark("altdata-tests", master="local[2]")
    yield session
    session.stop()


@pytest.fixture(scope="session")
def sample_run(tmp_path_factory: pytest.TempPathFactory, universe: Universe) -> Settings:
    """The full pipeline on synthetic data, run once and shared by slow tests."""
    from altdata.flows.pipeline import run_pipeline

    settings = Settings(data_dir=tmp_path_factory.mktemp("sample") / "data")
    run_pipeline(universe, settings, source="sample")
    return settings
