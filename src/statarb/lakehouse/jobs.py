"""Entry point dei task del job Databricks (python_wheel_task).

Ogni task riceve --catalog e --schema; i nomi delle tabelle derivano da lì:

    bronze:  /Volumes/<catalog>/<schema>/raw/prices/  ->  <catalog>.<schema>.bronze_prices
    silver:  bronze_prices  ->  silver_prices, silver_quarantine, silver_tickers
    gold:    silver_prices  ->  gold_strategy_*, gold_pair_*
    research: silver_prices ->  gold_pair_tests, gold_grid_results, gold_grid_returns (+ MLflow)
    validation: gold_grid_returns -> gold_validation, gold_validation_configs, gold_validation_pbo
    paper:   silver_prices  ->  gold_paper_* (segnali giornalieri append-only e P&L)

In locale si può passare --catalog spark_catalog e --source-dir per usare uno Spark locale.
"""

from __future__ import annotations

import argparse
import json
import warnings
from collections.abc import Mapping
from dataclasses import dataclass

from pyspark.sql import SparkSession

from statarb.config import sector_of
from statarb.lakehouse import bronze as bronze_mod
from statarb.lakehouse import gold as gold_mod
from statarb.lakehouse import paper_job as paper_mod
from statarb.lakehouse import research as research_mod
from statarb.lakehouse import silver as silver_mod
from statarb.lakehouse import validate as validate_mod


@dataclass(frozen=True)
class Names:
    catalog: str
    schema: str
    volume: str = "raw"

    def table(self, name: str) -> str:
        return f"{self.catalog}.{self.schema}.{name}"

    @property
    def source_dir(self) -> str:
        return f"/Volumes/{self.catalog}/{self.schema}/{self.volume}/prices/"


def get_spark() -> SparkSession:
    try:  # su Databricks: la sessione del runtime (serverless / Spark Connect)
        from databricks.sdk.runtime import spark

        return spark
    except ImportError:  # in locale
        return SparkSession.builder.getOrCreate()


def _parse(argv: list[str] | None) -> tuple[Names, argparse.Namespace]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--schema", required=True)
    ap.add_argument("--volume", default="raw")
    ap.add_argument("--source-dir", default=None, help="sovrascrive il percorso del Volume")
    ap.add_argument("--no-mlflow", action="store_true", help="non registra le run su MLflow")
    args = ap.parse_args(argv)
    return Names(args.catalog, args.schema, args.volume), args


def _log(step: str, info: Mapping[str, object]) -> None:
    print(json.dumps({"step": step, **info}, default=str))


def bronze(argv: list[str] | None = None) -> None:
    names, args = _parse(argv)
    source = args.source_dir or names.source_dir
    n = bronze_mod.ingest(
        get_spark(),
        source,
        names.table("bronze_prices"),
        current_table=names.table("silver_prices"),
    )
    _log("bronze", {"source": source, "new_rows": n})


def silver(argv: list[str] | None = None) -> None:
    names, _ = _parse(argv)
    counts = silver_mod.build(
        get_spark(),
        bronze_table=names.table("bronze_prices"),
        silver_table=names.table("silver_prices"),
        quarantine_table=names.table("silver_quarantine"),
        tickers_table=names.table("silver_tickers"),
        sectors=sector_of(),
    )
    _log("silver", counts)


def gold(argv: list[str] | None = None) -> None:
    names, _ = _parse(argv)
    warnings.filterwarnings("ignore", module="statsmodels")
    info = gold_mod.build(
        get_spark(),
        silver_table=names.table("silver_prices"),
        gold_prefix=names.table("gold"),
        sectors=sector_of(),
    )
    _log("gold", info)


def research(argv: list[str] | None = None) -> None:
    names, args = _parse(argv)
    warnings.filterwarnings("ignore", module="statsmodels")
    spark = get_spark()
    experiment = None if args.no_mlflow else _experiment(spark)
    info = research_mod.run_grid(
        spark,
        silver_table=names.table("silver_prices"),
        gold_prefix=names.table("gold"),
        sectors=sector_of(),
        mlflow_experiment=experiment,
    )
    _log("research", {**info, "mlflow_experiment": experiment})


def _experiment(spark: SparkSession) -> str:
    user = spark.sql("SELECT current_user() AS u").first()["u"]  # type: ignore[index]
    return f"/Users/{user}/stat_arb_grid"


def validation(argv: list[str] | None = None) -> None:
    names, args = _parse(argv)
    spark = get_spark()
    info = validate_mod.run_validation(
        spark,
        gold_prefix=names.table("gold"),
        mlflow_experiment=None if args.no_mlflow else _experiment(spark),
    )
    _log("validation", info)


def paper(argv: list[str] | None = None) -> None:
    names, _ = _parse(argv)
    warnings.filterwarnings("ignore", module="statsmodels")
    info = paper_mod.run_paper(
        get_spark(),
        silver_table=names.table("silver_prices"),
        prefix=names.table("gold"),
        sectors=sector_of(),
    )
    _log("paper", info)
