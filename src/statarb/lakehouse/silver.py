"""Silver: una riga affidabile per (ticker, data).

Regole:
  1. deduplica: se la stessa (ticker, data) arriva in più file, vince l'ingestion più recente
     (i prezzi aggiustati per dividendi cambiano retroattivamente: l'ultimo dato è il migliore);
  2. qualità: data e ticker presenti, prezzo presente e > 0, data non nel futuro, ticker
     nell'universo. Le righe che falliscono vanno in quarantena con il motivo, non spariscono;
  3. arricchimento: settore e log-rendimento giornaliero; i salti |r| > 40% sono segnalati
     (`suspect_jump`) ma non scartati, perché possono essere eventi reali (es. scissioni).

Le tabelle silver si ricostruiscono per intero a ogni run (pochi MB): semplice e idempotente.
"""

from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

JUMP_THRESHOLD = 0.4


def latest_per_key(bronze: DataFrame) -> DataFrame:
    w = Window.partitionBy("ticker", "date").orderBy(
        F.col("ingested_at").desc(), F.col("source_file").desc()
    )
    return bronze.withColumn("_rn", F.row_number().over(w)).filter("_rn = 1").drop("_rn")


def quality_reason(universe: list[str]) -> F.Column:
    """Primo motivo di scarto della riga, o NULL se la riga è valida."""
    return (
        F.when(F.col("date").isNull(), F.lit("data mancante"))
        .when(F.col("ticker").isNull(), F.lit("ticker mancante"))
        .when(F.col("close").isNull() | F.isnan("close"), F.lit("prezzo mancante"))
        .when(F.col("close") <= 0, F.lit("prezzo non positivo"))
        .when(F.col("date") > F.current_date(), F.lit("data nel futuro"))
        .when(~F.col("ticker").isin(universe), F.lit("ticker fuori universo"))
    )


def build(
    spark: SparkSession,
    bronze_table: str,
    silver_table: str,
    quarantine_table: str,
    tickers_table: str,
    sectors: dict[str, str],
) -> dict[str, int]:
    """Ricostruisce le tabelle silver. Restituisce i conteggi per il log del job."""
    universe = sorted(sectors)
    checked = latest_per_key(spark.table(bronze_table)).withColumn(
        "reject_reason", quality_reason(universe)
    )

    quarantine = checked.filter(F.col("reject_reason").isNotNull())
    valid = checked.filter(F.col("reject_reason").isNull()).drop("reject_reason")

    sector_df = spark.createDataFrame(sorted(sectors.items()), "ticker string, sector string")
    w = Window.partitionBy("ticker").orderBy("date")
    silver = (
        valid.join(F.broadcast(sector_df), on="ticker", how="left")
        .withColumn("log_return", F.log("close") - F.log(F.lag("close").over(w)))
        .withColumn("suspect_jump", F.abs(F.col("log_return")) > F.lit(JUMP_THRESHOLD))
        .select(
            "date",
            "ticker",
            "sector",
            "close",
            "log_return",
            "suspect_jump",
            "source_file",
            "ingested_at",
        )
    )

    _overwrite(silver, silver_table)
    _overwrite(quarantine, quarantine_table)

    present = silver.groupBy("ticker").agg(
        F.min("date").alias("first_date"),
        F.max("date").alias("last_date"),
        F.count("*").alias("n_obs"),
    )
    tickers = (
        sector_df.join(present, on="ticker", how="left")
        .withColumn("in_data", F.col("n_obs").isNotNull())
        .orderBy("sector", "ticker")
    )
    _overwrite(tickers, tickers_table)

    return {
        "silver_rows": spark.table(silver_table).count(),
        "quarantine_rows": spark.table(quarantine_table).count(),
        "tickers_in_data": spark.table(tickers_table).filter("in_data").count(),
    }


def _overwrite(df: DataFrame, table: str) -> None:
    df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(table)
