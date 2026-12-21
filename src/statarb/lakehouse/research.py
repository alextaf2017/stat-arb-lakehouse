"""Griglia di configurazioni della strategia, eseguita in parallelo e tracciata con MLflow.

Flusso:
  1. prezzi puliti da silver (gli stessi per tutte le configurazioni);
  2. screening distribuito per ogni lunghezza di formazione (`screening.py`);
  3. un backtest per configurazione, in parallelo: groupBy(config_id).applyInPandas;
  4. metriche sul driver, una run MLflow per configurazione (figlie di una run "grid");
  5. tabelle gold_pair_tests, gold_grid_results, gold_grid_returns.

Ogni configurazione provata va registrata, anche quelle andate male: il numero di
tentativi serve nella milestone 4 per correggere lo Sharpe del migliore (Deflated Sharpe).
"""

from __future__ import annotations

import itertools
import json
import uuid
from dataclasses import asdict, replace
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
from pyspark.sql import SparkSession
from scipy import stats

from statarb.config import StrategyParams
from statarb.lakehouse.gold import load_prices, write_pandas
from statarb.lakehouse.screening import screen_distributed
from statarb.metrics import TRADING_DAYS, summary
from statarb.pipeline import run_from_screens

GRID: dict[str, list[Any]] = {
    "formation_days": [252, 504],
    "fdr_alpha": [0.05, 0.20, None],
    "require_johansen": [True, False],
    "entry_z": [1.5, 2.0, 2.5],
    "hedge": ["static", "kalman"],
    "capital": ["slots", "selected"],
}

RETURNS_SCHEMA = (
    "config_id string, date string, returns double, gross_returns double, "
    "turnover double, gross_exposure double, n_open_pairs long, "
    "n_pair_periods long, n_active_periods long, n_periods long"
)


def make_configs(grid: dict[str, list[Any]] | None = None) -> pd.DataFrame:
    """Prodotto cartesiano della griglia, con un `config_id` leggibile e stabile."""
    grid = grid or GRID
    keys = list(grid)
    rows = []
    for values in itertools.product(*(grid[k] for k in keys)):
        cfg = dict(zip(keys, values, strict=True))
        cfg["config_id"] = "-".join(f"{k}={cfg[k]}" for k in keys)
        rows.append(cfg)
    return pd.DataFrame(rows)


def params_of(cfg: dict[str, Any], base: StrategyParams) -> StrategyParams:
    fdr = cfg["fdr_alpha"]
    fdr = None if fdr is None or (isinstance(fdr, float) and np.isnan(fdr)) else float(fdr)
    return replace(
        base,
        formation_days=int(cfg["formation_days"]),
        fdr_alpha=fdr,
        require_johansen=bool(cfg["require_johansen"]),
        entry_z=float(cfg["entry_z"]),
        capital=cfg["capital"],
    )


def run_config(
    prices: pd.DataFrame, screens: pd.DataFrame, cfg: dict[str, Any], base: StrategyParams
) -> pd.DataFrame:
    """Backtest di una configurazione -> serie giornaliere + conteggi delle coppie."""
    params = params_of(cfg, base)
    res = run_from_screens(prices, screens, params, hedge=cfg["hedge"])
    bt = res.backtest
    n_open = (res.pair_positions != 0).sum(axis=1) if not res.pair_positions.empty else 0
    return pd.DataFrame(
        {
            "config_id": cfg["config_id"],
            "date": pd.DatetimeIndex(bt.returns.index).strftime("%Y-%m-%d"),
            "returns": bt.returns.to_numpy(),
            "gross_returns": bt.gross_returns.to_numpy(),
            "turnover": bt.turnover.to_numpy(),
            "gross_exposure": bt.gross_exposure.to_numpy(),
            "n_open_pairs": pd.Series(n_open, index=bt.returns.index).astype("int64").to_numpy(),
            "n_pair_periods": sum(len(p.pairs) for p in res.periods),
            "n_active_periods": sum(1 for p in res.periods if p.pairs),
            "n_periods": len(res.periods),
        }
    )


def config_metrics(daily: pd.DataFrame) -> pd.Series:
    """Metriche di una configurazione dalle sue serie giornaliere."""
    d = daily.sort_values("date")
    r = d.set_index("date")["returns"]
    g = d.set_index("date")["gross_returns"]
    s = summary(r, d.set_index("date")["turnover"], d.set_index("date")["gross_exposure"])
    out = {
        "sharpe": s["Sharpe"],
        "sharpe_gross": summary(g)["Sharpe"],
        "cagr": s["CAGR"],
        "volatility": s["Volatilità"],
        "max_drawdown": s["Max Drawdown"],
        "turnover": s["Turnover annuo"],
        "time_invested": s["Tempo investito"],
        "avg_gross_exposure": s["Esposizione lorda media"],
        # Rendimento annuo per unità di capitale effettivamente impegnato.
        "return_on_exposure": float(r.mean() / max(d["gross_exposure"].mean(), 1e-12))
        * TRADING_DAYS,
        "n_days": float(len(r)),
        "n_pair_periods": float(d["n_pair_periods"].iloc[0]),
        "n_active_periods": float(d["n_active_periods"].iloc[0]),
        "n_periods": float(d["n_periods"].iloc[0]),
        "skew": float(stats.skew(r.to_numpy())),
        # kurtosi "piena" (normale = 3), serve per il Deflated Sharpe Ratio
        "kurtosis": float(stats.kurtosis(r.to_numpy(), fisher=False)),
    }
    return pd.Series(out)


def run_grid(
    spark: SparkSession,
    silver_table: str,
    gold_prefix: str,
    sectors: dict[str, str],
    grid: dict[str, list[Any]] | None = None,
    base: StrategyParams | None = None,
    mlflow_experiment: str | None = None,
) -> dict[str, Any]:
    from statarb.data import clean_prices

    base = base or StrategyParams()
    configs = make_configs(grid)
    prices = clean_prices(load_prices(spark, silver_table))
    sectors = {t: s for t, s in sectors.items() if t in prices.columns}
    formations = sorted({int(f) for f in configs["formation_days"]})

    # 1. Screening distribuito (una volta per lunghezza di formazione).
    tests_sdf = screen_distributed(spark, prices, sectors, formations, base.trading_days)
    tests = tests_sdf.toPandas()
    tests["trading_start"] = pd.to_datetime(tests["trading_start"])
    screens = {
        F: g.drop(columns=["formation_days", "sector"]).reset_index(drop=True)
        for F, g in tests.groupby("formation_days")
    }

    # 2. Un backtest per configurazione, distribuito. prices e screens viaggiano nella
    #    closure (pochi MB) verso gli executor.
    def _run(pdf: pd.DataFrame) -> pd.DataFrame:
        import warnings

        warnings.filterwarnings("ignore")
        cfg = json.loads(pdf["config_json"].iloc[0])
        return run_config(prices, screens[int(cfg["formation_days"])], cfg, base)

    cfg_sdf = spark.createDataFrame(
        pd.DataFrame(
            {
                "config_id": configs["config_id"],
                "config_json": [json.dumps(r) for r in configs.to_dict("records")],
            }
        )
    )
    n_parts = max(1, min(len(configs), 64))
    daily = (
        cfg_sdf.repartition(n_parts, "config_id")
        .groupBy("config_id")
        .applyInPandas(_run, schema=RETURNS_SCHEMA)
        .toPandas()
    )
    daily["date"] = pd.to_datetime(daily["date"])

    # 3. Metriche per configurazione.
    metrics = daily.groupby("config_id").apply(config_metrics, include_groups=False)
    results = configs.set_index("config_id").join(metrics).reset_index()
    results["fdr_alpha"] = results["fdr_alpha"].astype(object)

    run_id = uuid.uuid4().hex[:12]
    run_ts = datetime.now(UTC).replace(tzinfo=None)
    results["mlflow_run_id"] = None
    if mlflow_experiment:
        results["mlflow_run_id"] = log_mlflow(results, base, mlflow_experiment, run_id)

    # 4. Tabelle gold.
    stamp: dict[str, Any] = {"run_id": run_id, "run_ts": run_ts}
    write_pandas(spark, tests.assign(**stamp), f"{gold_prefix}_pair_tests")
    out = results.copy()
    out["fdr_alpha"] = out["fdr_alpha"].map(lambda v: None if v is None else float(v))
    out["mlflow_run_id"] = out["mlflow_run_id"].fillna("").astype(str)
    write_pandas(spark, out.assign(**stamp), f"{gold_prefix}_grid_results")
    write_pandas(
        spark,
        daily[["config_id", "date", "returns", "gross_returns"]].assign(**stamp),
        f"{gold_prefix}_grid_returns",
    )

    best = results.sort_values("sharpe", ascending=False).iloc[0]
    return {
        "run_id": run_id,
        "n_configs": len(results),
        "n_tests": len(tests),
        "best_config": best["config_id"],
        "best_sharpe": float(best["sharpe"]),
        "median_sharpe": float(results["sharpe"].median()),
    }


def log_mlflow(
    results: pd.DataFrame, base: StrategyParams, experiment: str, grid_run_id: str
) -> list[str | None]:
    """Una run MLflow per configurazione, figlie di una run che rappresenta la griglia."""
    try:
        import mlflow
    except ImportError:
        print("mlflow non installato: salto il tracking")
        return [None] * len(results)

    mlflow.set_experiment(experiment)
    param_cols = list(GRID)
    metric_cols = [
        c for c in results.columns if c not in param_cols + ["config_id", "mlflow_run_id"]
    ]
    ids: list[str | None] = []
    with mlflow.start_run(run_name=f"grid-{grid_run_id}") as parent:
        mlflow.log_params({f"base_{k}": v for k, v in asdict(base).items()})
        mlflow.log_param("n_configs", len(results))
        mlflow.log_metric("best_sharpe", float(results["sharpe"].max()))
        mlflow.log_metric("median_sharpe", float(results["sharpe"].median()))
        mlflow.log_table(results.astype({"fdr_alpha": str}), "grid_results.json")
        for row in results.to_dict("records"):
            with mlflow.start_run(run_name=row["config_id"], nested=True) as child:
                mlflow.log_params({k: str(row[k]) for k in param_cols})
                mlflow.log_metrics(
                    {k: float(row[k]) for k in metric_cols if np.isfinite(float(row[k]))}
                )
                mlflow.set_tag("grid_run_id", grid_run_id)
                mlflow.set_tag("parent_run_id", parent.info.run_id)
                ids.append(child.info.run_id)
    return ids
