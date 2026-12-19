"""Metriche di performance su rendimenti giornalieri."""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def cagr(returns: pd.Series) -> float:
    r = returns.dropna()
    if r.empty:
        return np.nan
    growth = float(np.prod(1 + r.to_numpy()))
    years = len(r) / TRADING_DAYS
    return growth ** (1 / years) - 1 if growth > 0 else -1.0


def volatility(returns: pd.Series) -> float:
    return float(returns.dropna().std(ddof=1) * np.sqrt(TRADING_DAYS))


def sharpe(returns: pd.Series, rf_annual: float = 0.0) -> float:
    r = returns.dropna() - rf_annual / TRADING_DAYS
    sd = r.std(ddof=1)
    return float(r.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else np.nan


def sortino(returns: pd.Series) -> float:
    r = returns.dropna()
    downside = np.sqrt((r.clip(upper=0) ** 2).mean())
    return float(r.mean() / downside * np.sqrt(TRADING_DAYS)) if downside > 0 else np.nan


def drawdown(returns: pd.Series) -> pd.Series:
    equity = (1 + returns.fillna(0)).cumprod()
    return (equity / equity.cummax() - 1).rename("drawdown")


def max_drawdown(returns: pd.Series) -> float:
    return float(drawdown(returns).min())


def calmar(returns: pd.Series) -> float:
    mdd = max_drawdown(returns)
    return cagr(returns) / abs(mdd) if mdd < 0 else np.nan


def summary(
    returns: pd.Series,
    turnover: pd.Series | None = None,
    exposure: pd.Series | None = None,
) -> pd.Series:
    """Tabella riassuntiva. `exposure` = esposizione lorda giornaliera (per % tempo investito)."""
    out = {
        "CAGR": cagr(returns),
        "Volatilità": volatility(returns),
        "Sharpe": sharpe(returns),
        "Sortino": sortino(returns),
        "Max Drawdown": max_drawdown(returns),
        "Calmar": calmar(returns),
        "Giorni": float(returns.dropna().size),
    }
    if turnover is not None:
        out["Turnover annuo"] = float(turnover.mean() * TRADING_DAYS)
    if exposure is not None:
        out["Tempo investito"] = float((exposure > 1e-9).mean())
        out["Esposizione lorda media"] = float(exposure.mean())
    return pd.Series(out, name=returns.name)
