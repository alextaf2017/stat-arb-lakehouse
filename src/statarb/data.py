"""Download e caricamento dei prezzi.

Formato canonico: DataFrame "wide" (indice = date, colonne = ticker) di prezzi di chiusura
aggiustati per dividendi e split. Su disco: `data/prices.parquet`.

Su Databricks lo stesso file finisce nel Volume `raw` e diventa la tabella bronze
(formato "long": date, ticker, close): vedi `to_long` / `from_long`.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DEFAULT_PATH = Path("data/prices.parquet")


def download_prices(tickers: list[str], start: str = "2010-01-01") -> pd.DataFrame:
    """Scarica le chiusure aggiustate da Yahoo Finance (richiede l'extra `data`)."""
    import yfinance as yf  # import locale: dipendenza opzionale

    raw = yf.download(
        tickers, start=start, auto_adjust=True, progress=False, group_by="column", threads=True
    )
    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"]
    else:  # versioni vecchie di yfinance con un solo ticker
        close = raw[["Close"]].set_axis(tickers[:1], axis=1)
    close = close.dropna(how="all", axis=1).dropna(how="all", axis=0)
    close.index = pd.DatetimeIndex(close.index).tz_localize(None).rename("date")
    return close.sort_index()


def clean_prices(prices: pd.DataFrame, max_gap: int = 3, min_history: int = 252) -> pd.DataFrame:
    """Pulizia minima e conservativa.

    * prezzi <= 0 -> NaN;
    * buchi brevi (festività locali diverse tra borse) riempiti in avanti fino a `max_gap`
      giorni; i buchi lunghi restano NaN, e la strategia non opera su quei titoli;
    * titoli con meno di `min_history` osservazioni scartati.
    """
    px = prices.where(prices > 0)
    px = px.ffill(limit=max_gap)
    keep = px.notna().sum() >= min_history
    return px.loc[:, keep]


def save_prices(prices: pd.DataFrame, path: Path | str = DEFAULT_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_parquet(path)
    return path


def load_prices(path: Path | str = DEFAULT_PATH, tickers: list[str] | None = None) -> pd.DataFrame:
    px = pd.read_parquet(path)
    px.index = pd.DatetimeIndex(px.index, name="date")
    if tickers is not None:
        px = px[[t for t in tickers if t in px.columns]]
    return px.sort_index()


def to_long(prices: pd.DataFrame) -> pd.DataFrame:
    """Wide -> long (date, ticker, close), senza NaN: il formato delle tabelle Delta."""
    long = (
        prices.rename_axis("date").reset_index().melt("date", var_name="ticker", value_name="close")
    )
    return long.dropna(subset=["close"]).sort_values(["ticker", "date"]).reset_index(drop=True)


def from_long(long: pd.DataFrame) -> pd.DataFrame:
    """Long -> wide."""
    wide = long.pivot(index="date", columns="ticker", values="close")
    wide.index = pd.DatetimeIndex(wide.index, name="date")
    wide.columns.name = None
    return wide.sort_index()
