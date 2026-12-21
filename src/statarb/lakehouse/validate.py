"""Validazione della griglia (milestone 4): legge gold_grid_returns dell'ultima griglia e
misura quanto il risultato migliore sia frutto dei tentativi.

Scrive:
  gold_validation          una riga per metrica (DSR, PBO, bootstrap, ...)
  gold_validation_configs  Sharpe e PSR di ogni configurazione
  gold_validation_pbo      una riga per split CSCV (logit, Sharpe IS e OOS del migliore IS)
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from scipy import stats

from statarb.lakehouse.gold import write_pandas
from statarb.validation import (
    block_bootstrap_sharpe,
    deflated_sharpe,
    effective_trials,
    pbo_cscv,
    probabilistic_sharpe,
    sharpe_per_period,
)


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


def validate(returns: pd.DataFrame, n_blocks: int = 16) -> dict[str, Any]:
    """Tutte le misure su una matrice date x configurazioni (pura, senza Spark)."""
    ann = np.sqrt(252)
    n_cfg = int((returns.std() > 0).sum())
    n_eff = effective_trials(returns)
    dsr_all = deflated_sharpe(returns)
    dsr_eff = deflated_sharpe(returns, n_trials=n_eff)
    pbo = pbo_cscv(returns, n_blocks=n_blocks)
    boot = block_bootstrap_sharpe(returns[dsr_all.best].to_numpy())

    per_cfg = []
    for cid in returns.columns:
        x = returns[cid].to_numpy()
        sr = sharpe_per_period(x)
        per_cfg.append(
            {
                "config_id": cid,
                "sharpe_annual": sr * ann,
                "psr_zero": probabilistic_sharpe(
                    sr, len(x), float(stats.skew(x)), float(stats.kurtosis(x, fisher=False))
                )
                if np.isfinite(sr)
                else np.nan,
            }
        )
    configs = pd.DataFrame(per_cfg)

    metrics = {
        "n_configs": n_cfg,
        "n_effective_trials": n_eff,
        "best_config": dsr_all.best,
        "best_sharpe_annual": dsr_all.sr_annual,
        "best_psr_zero": dsr_all.psr_zero,
        "expected_max_sharpe_annual_N": dsr_all.sr_expected_max_annual,
        "dsr_N": dsr_all.dsr,
        "expected_max_sharpe_annual_Neff": dsr_eff.sr_expected_max_annual,
        "dsr_Neff": dsr_eff.dsr,
        "best_skew": dsr_all.skew,
        "best_kurtosis": dsr_all.kurtosis,
        "pbo": pbo.pbo,
        "pbo_n_splits": pbo.n_splits,
        "pbo_degradation_slope": pbo.degradation_slope,
        "pbo_prob_oos_loss": pbo.prob_oos_loss,
        "pbo_median_is_sharpe": float(np.nanmedian(pbo.is_sharpe)),
        "pbo_median_oos_sharpe": float(np.nanmedian(pbo.oos_sharpe)),
        "boot_ci_low": boot.ci_low,
        "boot_ci_high": boot.ci_high,
        "boot_p_value": boot.p_value,
        "share_configs_psr_gt_95": float((configs["psr_zero"] > 0.95).mean()),
        "share_configs_sharpe_gt_0": float((configs["sharpe_annual"] > 0).mean()),
    }
    splits = pd.DataFrame(
        {
            "split": np.arange(pbo.n_splits),
            "logit": pbo.logits,
            "is_sharpe": pbo.is_sharpe,
            "oos_sharpe": pbo.oos_sharpe,
        }
    )
    return {"metrics": metrics, "configs": configs, "splits": splits, "bootstrap": asdict(boot)}


def run_validation(
    spark: SparkSession, gold_prefix: str, mlflow_experiment: str | None = None
) -> dict[str, Any]:
    grid_run_id, returns = load_grid_returns(spark, f"{gold_prefix}_grid_returns")
    out = validate(returns)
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
