"""PySpark jobs: bronze -> silver -> gold.

The sample universe fits in memory, but the jobs are written the way they
would run on a cluster: explicit schemas, window-based de-duplication, a
broadcast join for the small dimension, partitioned Parquet output, and
dynamic partition overwrite so re-runs are idempotent.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql import types as T
from pyspark.sql.window import WindowSpec

BRONZE_SCHEMA = T.StructType(
    [
        T.StructField("project", T.StringType()),
        T.StructField("article", T.StringType()),
        T.StructField("granularity", T.StringType()),
        T.StructField("timestamp", T.StringType()),
        T.StructField("access", T.StringType()),
        T.StructField("agent", T.StringType()),
        T.StructField("views", T.LongType()),
        T.StructField("_ingested_at", T.StringType()),
        T.StructField("_corrupt_record", T.StringType()),
    ]
)


def build_spark(app_name: str = "altdata", master: str = "local[*]") -> SparkSession:
    return (
        SparkSession.builder.appName(app_name)
        .master(master)
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.sql.sources.partitionOverwriteMode", "dynamic")
        .config("spark.ui.enabled", "false")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .getOrCreate()
    )


def read_bronze_pageviews(spark: SparkSession, bronze: Path) -> DataFrame:
    # PERMISSIVE keeps malformed lines in _corrupt_record instead of failing
    # the job; they are counted and dropped in the silver step.
    return (
        spark.read.schema(BRONZE_SCHEMA)
        .option("mode", "PERMISSIVE")
        .option("columnNameOfCorruptRecord", "_corrupt_record")
        .option("pathGlobFilter", "*.jsonl")
        .json(str(bronze))
    )


def to_silver_pageviews(bronze: DataFrame) -> DataFrame:
    """Typed, validated, one row per (project, article, date).

    Bronze is append-only and runs overlap, so the same day can appear several
    times; the most recently ingested version wins.
    """
    typed = (
        bronze.where(F.col("_corrupt_record").isNull())
        # try_*: a malformed value becomes NULL and is filtered out below,
        # rather than failing the whole job under ANSI mode (Spark 4 default).
        .withColumn(
            "date",
            F.to_date(F.try_to_timestamp(F.substring("timestamp", 1, 8), F.lit("yyyyMMdd"))),
        )
        .withColumn("ingested_at", F.try_to_timestamp("_ingested_at"))
        .where(F.col("date").isNotNull() & F.col("article").isNotNull() & (F.col("views") >= 0))
    )
    latest = Window.partitionBy("project", "article", "date").orderBy(F.col("ingested_at").desc())
    return (
        typed.withColumn("_rn", F.row_number().over(latest))
        .where(F.col("_rn") == 1)
        .select(
            "project",
            "article",
            "date",
            "views",
            "ingested_at",
            F.year("date").alias("year"),
        )
    )


def to_gold_company_daily(silver: DataFrame, mapping: DataFrame) -> DataFrame:
    """Roll articles up to companies and add trailing averages.

    ``mapping`` (article, ticker) comes from the knowledge graph. It is tiny,
    so it is broadcast to avoid shuffling the fact table.
    """
    daily = (
        silver.join(F.broadcast(mapping.select("article", "ticker")), "article", "inner")
        .groupBy("ticker", "date")
        .agg(F.sum("views").alias("views"), F.countDistinct("article").alias("n_articles"))
    )
    # rangeBetween over the day number: a true calendar window, correct even
    # when days are missing (rowsBetween would silently stretch it).
    day_no = F.datediff("date", F.lit("1970-01-01"))

    def trailing(days: int) -> WindowSpec:
        return Window.partitionBy("ticker").orderBy(day_no).rangeBetween(-(days - 1), 0)

    return (
        daily.withColumn("views_7d_avg", F.avg("views").over(trailing(7)))
        .withColumn("views_28d_avg", F.avg("views").over(trailing(28)))
        .withColumn("year", F.year("date"))
    )


def run_spark_jobs(
    spark: SparkSession, bronze: Path, silver: Path, gold: Path, mapping: pd.DataFrame
) -> dict[str, int]:
    """Run both jobs and return row counts for the run log."""
    raw = read_bronze_pageviews(spark, bronze).cache()
    n_raw = raw.count()
    n_corrupt = raw.where(F.col("_corrupt_record").isNotNull()).count()

    to_silver_pageviews(raw).repartition("year").write.mode("overwrite").partitionBy(
        "year"
    ).parquet(str(silver))
    silver_df = spark.read.parquet(str(silver))

    mapping_df = spark.createDataFrame(mapping[["article", "ticker"]])
    to_gold_company_daily(silver_df, mapping_df).repartition("year").write.mode(
        "overwrite"
    ).partitionBy("year").parquet(str(gold))
    raw.unpersist()
    return {
        "bronze_rows": n_raw,
        "corrupt_rows": n_corrupt,
        "silver_rows": silver_df.count(),
        "gold_rows": spark.read.parquet(str(gold)).count(),
    }
