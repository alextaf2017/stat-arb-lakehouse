"""Griglia di configurazioni della strategia: parte pura (pandas), senza Spark.

Usata sia dal job Databricks (`statarb.lakehouse.research`, che distribuisce le
configurazioni con Spark) sia dal report locale (`scripts/make_report.py`).
"""

from __future__ import annotations

import itertools
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from statarb.config import StrategyParams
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
