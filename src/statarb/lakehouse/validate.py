"""Validazione della griglia (milestone 4): legge gold_grid_returns dell'ultima griglia e
misura quanto il risultato migliore sia frutto dei tentativi.

Scrive:
  gold_validation          una riga per metrica (DSR, PBO, bootstrap, ...)
  gold_validation_configs  Sharpe e PSR di ogni configurazione
  gold_validation_pbo      una riga per split CSCV (logit, Sharpe IS e OOS del migliore IS)
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from statarb.lakehouse.gold import write_pandas
from statarb.validation import validate_grid


def load_grid_returns(spark: SparkSession, table: str) -> tuple[str, pd.DataFrame]:
    """(run_id dell'ultima griglia, rendimenti netti date x configurazioni)."""
    df = spark.table(table)
    latest = df.agg(F.max("run_ts").alias("ts")).first()["ts"]  # type: ignore[index]
    pdf = (
        df.filter(F.col("run_ts") == latest)
        .select("run_id", "config_id", "date", "returns")
        .toPandas()
    )
    run_id = str(pdf["run_id"].iloc[0])
    wide = pdf.pivot(index="date", columns="config_id", values="returns").sort_index()
    return run_id, wide.fillna(0.0)


def run_validation(
    spark: SparkSession, gold_prefix: str, mlflow_experiment: str | None = None
) -> dict[str, Any]:
    grid_run_id, returns = load_grid_returns(spark, f"{gold_prefix}_grid_returns")
    out = validate_grid(returns)
    m = out["metrics"]

    stamp: dict[str, Any] = {
        "grid_run_id": grid_run_id,
        "run_ts": datetime.now(UTC).replace(tzinfo=None),
    }
    table = pd.DataFrame(
        {
            "metric": list(m),
            "value": [float(v) if not isinstance(v, str) else np.nan for v in m.values()],
            "text": [v if isinstance(v, str) else None for v in m.values()],
        }
    )
    table["text"] = table["text"].fillna("").astype(str)
    write_pandas(spark, table.assign(**stamp), f"{gold_prefix}_validation")
    write_pandas(spark, out["configs"].assign(**stamp), f"{gold_prefix}_validation_configs")
    write_pandas(spark, out["splits"].assign(**stamp), f"{gold_prefix}_validation_pbo")

    if mlflow_experiment:
        try:
            import mlflow

            mlflow.set_experiment(mlflow_experiment)
            with mlflow.start_run(run_name=f"validation-{grid_run_id}"):
                mlflow.set_tag("grid_run_id", grid_run_id)
                mlflow.log_param("best_config", m["best_config"])
                mlflow.log_metrics(
                    {
                        k: float(v)
                        for k, v in m.items()
                        if not isinstance(v, str) and np.isfinite(float(v))
                    }
                )
                mlflow.log_table(out["splits"], "pbo_splits.json")
        except ImportError:
            print("mlflow non installato: salto il tracking")

    return {"grid_run_id": grid_run_id, **m}
