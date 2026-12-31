"""Settings, storage layout and the research universe."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

DEFAULT_UNIVERSE = Path(__file__).resolve().parents[2] / "config" / "universe.yaml"


class Article(BaseModel):
    title: str
    kind: Literal["company", "product", "brand"] = "company"

    @field_validator("title")
    @classmethod
    def _canonical(cls, v: str) -> str:
        # Wikipedia titles use underscores; the pageviews API is case- and
        # underscore-sensitive, so normalise once at the edge.
        return v.strip().replace(" ", "_")


class Company(BaseModel):
    ticker: str
    name: str
    cik: int = Field(gt=0)
    sector: str
    articles: list[Article] = Field(min_length=1)
    competitors: list[str] = Field(default_factory=list)

    @property
    def cik10(self) -> str:
        return f"{self.cik:010d}"


class Universe(BaseModel):
    companies: list[Company]

    @model_validator(mode="after")
    def _consistent(self) -> Universe:
        tickers = [c.ticker for c in self.companies]
        if len(set(tickers)) != len(tickers):
            raise ValueError("duplicate tickers in universe")
        titles = [a.title for c in self.companies for a in c.articles]
        if len(set(titles)) != len(titles):
            raise ValueError("an article is mapped to more than one company")
        unknown = {p for c in self.companies for p in c.competitors} - set(tickers)
        if unknown:
            raise ValueError(f"competitors not in universe: {sorted(unknown)}")
        return self

    @property
    def tickers(self) -> list[str]:
        return [c.ticker for c in self.companies]

    def get(self, ticker: str) -> Company:
        for c in self.companies:
            if c.ticker == ticker:
                return c
        raise KeyError(ticker)


def load_universe(path: Path | str | None = None) -> Universe:
    p = Path(path) if path else Path(os.environ.get("ALTDATA_UNIVERSE", DEFAULT_UNIVERSE))
    return Universe.model_validate(yaml.safe_load(p.read_text()))


@dataclass(frozen=True)
class Settings:
    """Runtime settings. Every field can be overridden by an ALTDATA_* env var."""

    data_dir: Path = field(default_factory=lambda: Path(os.environ.get("ALTDATA_DATA_DIR", "data")))
    # Wikimedia and the SEC both require a descriptive User-Agent with contact
    # details; anonymous agents get blocked.
    user_agent: str = field(
        default_factory=lambda: os.environ.get(
            "ALTDATA_USER_AGENT", "altdata-pipeline/0.1 (set ALTDATA_USER_AGENT to your email)"
        )
    )
    start_date: date = field(
        default_factory=lambda: date.fromisoformat(
            os.environ.get("ALTDATA_START_DATE", "2017-01-01")
        )
    )

    # --- medallion layout -------------------------------------------------
    @property
    def bronze_pageviews(self) -> Path:
        return self.data_dir / "bronze" / "pageviews"

    @property
    def bronze_edgar(self) -> Path:
        return self.data_dir / "bronze" / "edgar"

    @property
    def silver_pageviews(self) -> Path:
        return self.data_dir / "silver" / "pageviews"

    @property
    def silver_revenue(self) -> Path:
        return self.data_dir / "silver" / "revenue_quarterly.parquet"

    @property
    def gold_company_daily(self) -> Path:
        return self.data_dir / "gold" / "company_daily"

    @property
    def gold_company_daily_adjusted(self) -> Path:
        return self.data_dir / "gold" / "company_daily_adjusted.parquet"

    @property
    def warehouse(self) -> Path:
        return self.data_dir / "warehouse.duckdb"

    @property
    def watermarks(self) -> Path:
        return self.data_dir / "state" / "watermarks.json"

    @property
    def reports(self) -> Path:
        return self.data_dir / "reports"

    @property
    def synthetic_marker(self) -> Path:
        """Present when the data directory was filled by the sample generator."""
        return self.data_dir / "SYNTHETIC"

    @property
    def is_synthetic(self) -> bool:
        return self.synthetic_marker.exists()
