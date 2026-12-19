"""Motore di backtest long/short a pesi target giornalieri.

Cronologia (execution_lag = 1):

    giorno t   chiusura nota -> la strategia decide i pesi target usando SOLO dati fino a t
    giorno t+1 si eseguono gli ordini alla chiusura: i pesi sono "tenuti" da t+1,
               quindi guadagnano il rendimento close(t+1) -> close(t+2)

Costi:
  * transazione: cost_bps per unità di turnover (|Δpeso| sommato sui titoli), per lato;
  * prestito titoli: borrow_bps_annual / 252 al giorno sulla somma dei pesi short.

Semplificazione dichiarata: il portafoglio è ribilanciato ogni giorno ai pesi target
(nessuna deriva intra-periodo). Per una strategia market-neutral con pesi piccoli e
frequenti aggiustamenti del beta è un'approssimazione ragionevole.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class BacktestResult:
    returns: pd.Series  # rendimenti giornalieri netti
    gross_returns: pd.Series  # prima dei costi
    weights: pd.DataFrame  # pesi tenuti (già sfasati dell'execution lag)
    turnover: pd.Series
    costs: pd.Series  # transazione + prestito, in % del capitale

    @property
    def equity(self) -> pd.Series:
        return (1 + self.returns).cumprod().rename("equity")

    @property
    def gross_exposure(self) -> pd.Series:
        return self.weights.abs().sum(axis=1).rename("gross_exposure")

    @property
    def net_exposure(self) -> pd.Series:
        return self.weights.sum(axis=1).rename("net_exposure")


def run_backtest(
    prices: pd.DataFrame,
    target_weights: pd.DataFrame,
    cost_bps: float = 5.0,
    borrow_bps_annual: float = 50.0,
    execution_lag: int = 1,
) -> BacktestResult:
    """Simula i `target_weights` (date x ticker, decisi a fine giornata) sui `prices`."""
    if execution_lag < 0:
        raise ValueError("execution_lag deve essere >= 0")
    if cost_bps < 0 or borrow_bps_annual < 0:
        raise ValueError("i costi devono essere >= 0")
    missing = set(target_weights.columns) - set(prices.columns)
    if missing:
        raise ValueError(f"pesi su titoli senza prezzi: {sorted(missing)}")

    tickers = list(target_weights.columns)
    px = prices[tickers]
    tw = target_weights.reindex(px.index).fillna(0.0)

    # Pesi tenuti durante il giorno t (guadagnano il rendimento close(t-1) -> close(t)).
    # Con lag L: decisi a fine t-1-L, eseguiti alla chiusura di t-1-L+L = t-1.
    held = tw.shift(1 + execution_lag).fillna(0.0)

    # Prezzo mancante: rendimento 0 (posizione "congelata"); la strategia stessa evita di
    # aprire posizioni su titoli senza prezzo.
    asset_ret = px.pct_change(fill_method=None).fillna(0.0)
    gross = (held * asset_ret).sum(axis=1)

    # Il turnover si paga il giorno in cui si esegue (fine t-1 nella convenzione sopra),
    # lo addebitiamo sul rendimento del giorno in cui i nuovi pesi iniziano a contare.
    turnover = held.diff().abs().sum(axis=1)
    turnover.iloc[0] = held.iloc[0].abs().sum()
    trade_cost = turnover * cost_bps / 1e4
    borrow_cost = held.clip(upper=0).abs().sum(axis=1) * borrow_bps_annual / 1e4 / 252

    costs = trade_cost + borrow_cost
    net = gross - costs
    return BacktestResult(
        returns=net.rename("returns"),
        gross_returns=gross.rename("gross_returns"),
        weights=held,
        turnover=turnover.rename("turnover"),
        costs=costs.rename("costs"),
    )
