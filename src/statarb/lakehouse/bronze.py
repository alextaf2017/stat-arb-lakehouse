"""Bronze: i file del Volume diventano una tabella, senza trasformazioni.

L'ingestion è idempotente: un file già caricato (stesso percorso) non viene ricaricato,
quindi rilanciare il job non duplica i dati. Se silver esiste già, si accodano solo le righe
nuove o con un prezzo cambiato (vedi `ingest`).
"""

from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

BRONZE_COLUMNS = ["date", "ticker", "close", "source_file", "ingested_at"]


def read_source(spark: SparkSession, source_dir: str) -> DataFrame:
    """Legge tutti i parquet "long" (date, ticker, close) in `source_dir`."""
    return (
        spark.read.parquet(source_dir)
        .select(
            F.col("date").cast("date").alias("date"),
            F.col("ticker").cast("string").alias("ticker"),
            F.col("close").cast("double").alias("close"),
            F.col("_metadata.file_path").alias("source_file"),
        )
        .withColumn("ingested_at", F.current_timestamp())
    )


def ingest(
    spark: SparkSession, source_dir: str, table: str, current_table: str | None = None
) -> int:
    """Accoda a `table` i file di `source_dir` non ancora caricati. Restituisce le righe nuove.

    Con `current_table` (la tabella silver) si accodano solo le righe NUOVE o CAMBIATE
    rispetto ai prezzi correnti. Ogni giorno arriva la storia completa (~280k righe), ma
    di solito cambiano solo l'ultimo giorno e i titoli con un dividendo appena staccato:
    così bronze cresce di poche migliaia di righe al giorno invece che di 280k, e il
    compute (limitato in Free Edition) resta basso.
    """
    src = read_source(spark, source_dir)
    if spark.catalog.tableExists(table):
        done = spark.table(table).select("source_file").distinct()
        src = src.join(done, on="source_file", how="left_anti")
    if current_table and spark.catalog.tableExists(current_table):
        cur = spark.table(current_table).select(
            "ticker", "date", F.col("close").alias("_cur_close")
        )
        src = (
            src.join(cur, on=["ticker", "date"], how="left")
            .filter(
                F.col("_cur_close").isNull()
                | F.col("close").isNull()
                | (F.abs(F.col("close") - F.col("_cur_close")) > 1e-9 * F.abs(F.col("_cur_close")))
            )
            .drop("_cur_close")
        )
    src = src.select(*BRONZE_COLUMNS)
    n = src.count()
    if n:
        src.write.mode("append").saveAsTable(table)
    return n
