"""DuckDB warehouse: staging views over Parquet, then the SQL models in order."""

from __future__ import annotations

from importlib import resources
from pathlib import Path

import duckdb
import pandas as pd

from altdata.config import Settings, Universe

MODELS = ("dim_fiscal_quarter", "fct_revenue_quarterly", "fct_attention_quarterly", "mart_signal")


def sql_models() -> list[tuple[str, str]]:
    """(file name, SQL) for every model, in execution order."""
    files = sorted(
        (f for f in resources.files("altdata.transform.sql").iterdir() if f.name.endswith(".sql")),
        key=lambda f: f.name,
    )
    return [(f.name, f.read_text()) for f in files]


def _quote(path: Path) -> str:
    return "'" + str(path).replace("'", "''") + "'"


def build_warehouse(universe: Universe, settings: Settings) -> dict[str, int]:
    """Rebuild every model from the current Parquet layers. Returns row counts."""
    settings.warehouse.parent.mkdir(parents=True, exist_ok=True)
    companies = pd.DataFrame(  # noqa: F841  (referenced by DuckDB's replacement scan)
        [{"ticker": c.ticker, "name": c.name, "sector": c.sector} for c in universe.companies]
    )
    with duckdb.connect(str(settings.warehouse)) as con:
        con.execute("CREATE OR REPLACE TABLE stg_company AS SELECT * FROM companies")
        con.execute(
            "CREATE OR REPLACE TABLE stg_revenue AS "
            f"SELECT * FROM read_parquet({_quote(settings.silver_revenue)})"
        )
        con.execute(
            "CREATE OR REPLACE TABLE stg_company_daily AS "
            f"SELECT * FROM read_parquet({_quote(settings.gold_company_daily_adjusted)})"
        )
        for _, sql in sql_models():
            con.execute(sql)
        return {
            m: con.execute(f"SELECT count(*) FROM {m}").fetchone()[0]  # type: ignore[index]
            for m in MODELS
        }


def read_table(settings: Settings, table: str) -> pd.DataFrame:
    if table not in (*MODELS, "stg_company", "stg_revenue", "stg_company_daily"):
        raise ValueError(f"unknown table {table!r}")
    with duckdb.connect(str(settings.warehouse), read_only=True) as con:
        return con.execute(f"SELECT * FROM {table}").df()
