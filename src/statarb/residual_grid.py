"""Griglia di configurazioni per la strategia sui residui (stesso formato di `grid.py`,
così metriche e validazione si riusano senza modifiche)."""

from __future__ import annotations

import itertools
from dataclasses import replace
from typing import Any

import pandas as pd

from statarb.residual import FactorModel, ResidualParams, run_residual_strategy

RESIDUAL_GRID: dict[str, list[Any]] = {
    "factors": ["pca1", "pca3", "pca5", "sector"],
    "window": [60, 120],
    "entry": [1.25, 1.75],
    "kappa_filter": [True, False],
}


def make_residual_configs(grid: dict[str, list[Any]] | None = None) -> pd.DataFrame:
    grid = grid or RESIDUAL_GRID
    keys = list(grid)
    rows = []
    for values in itertools.product(*(grid[k] for k in keys)):
        cfg = dict(zip(keys, values, strict=True))
        cfg["config_id"] = "resid-" + "-".join(f"{k}={cfg[k]}" for k in keys)
        rows.append(cfg)
    return pd.DataFrame(rows)


def residual_params_of(cfg: dict[str, Any], base: ResidualParams) -> ResidualParams:
    f = str(cfg["factors"])
    model: FactorModel = "sector" if f == "sector" else "pca"
    return replace(
        base,
        model=model,
        n_factors=int(f[3:]) if model == "pca" else base.n_factors,
        window=int(cfg["window"]),
        entry=float(cfg["entry"]),
        kappa_min=base.kappa_min if bool(cfg["kappa_filter"]) else 0.0,
    )


def run_residual_config(
    prices: pd.DataFrame, sectors: dict[str, str], cfg: dict[str, Any], base: ResidualParams
) -> pd.DataFrame:
    """Serie giornaliere nel formato di `statarb.grid.run_config`.

    Le colonne dei conteggi hanno qui questo significato: n_pair_periods = numero di
    posizioni aperte (operazioni), n_active_periods = giorni con posizioni, n_periods = giorni.
    """
    res = run_residual_strategy(prices, sectors, residual_params_of(cfg, base))
    bt = res.backtest
    pos = res.positions.loc[bt.returns.index]
    opened = int(((pos != 0) & (pos.shift(1, fill_value=0) == 0)).to_numpy().sum())
    n_open = (pos != 0).sum(axis=1)
    return pd.DataFrame(
        {
            "config_id": cfg["config_id"],
            "date": pd.DatetimeIndex(bt.returns.index).strftime("%Y-%m-%d"),
            "returns": bt.returns.to_numpy(),
            "gross_returns": bt.gross_returns.to_numpy(),
            "turnover": bt.turnover.to_numpy(),
            "gross_exposure": bt.gross_exposure.to_numpy(),
            "n_open_pairs": n_open.astype("int64").to_numpy(),
            "n_pair_periods": opened,
            "n_active_periods": int((n_open > 0).sum()),
            "n_periods": len(pos),
        }
    )
