"""Paper trading: la strategia "pre-registrata" gira ogni giorno su dati nuovi.

Perché serve, dopo la milestone 4: il backtest è stato visto e rivisto, quindi è
inevitabilmente "contaminato" dalle scelte fatte guardandolo. L'unico test pulito è sui
dati che arrivano DOPO aver fissato la strategia. La configurazione qui sotto è fissata
il 21/12/2026 e non va più cambiata: se la si modifica, il conteggio riparte da zero.

Funzionamento (nessun look-ahead per costruzione):
  * ogni giorno, alla chiusura del giorno t, si calcolano i pesi target con i dati fino a t
    e si REGISTRANO in una tabella append-only (con l'ora di generazione);
  * il P&L si calcola solo da ciò che è stato registrato: pesi decisi a t, eseguiti alla
    chiusura di t+1, con gli stessi costi del backtest. Un segnale registrato non si
    riscrive mai, anche se i prezzi storici vengono poi rivisti.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from statarb.backtest import BacktestResult, run_backtest
from statarb.config import StrategyParams
from statarb.pipeline import HedgeMethod, StrategyResult, run_strategy

PAPER_START = date(2026, 12, 21)
LIVE_HEDGE: HedgeMethod = "static"
# Scelta motivata dalla tabella per famiglie della griglia (formazione 1 anno, Johansen,
# nessuna correzione FDR: la famiglia con lo Sharpe medio più alto) con parametri "centrali"
# per il resto, NON la singola configurazione migliore (che la validazione dice essere caso).
LIVE_PARAMS = StrategyParams(
    formation_days=252,
    fdr_alpha=None,
    require_johansen=True,
    entry_z=2.0,
    capital="selected",
)
LIVE_CONFIG_ID = "live-v1-F252-noFDR-johansen-z2.0-static-selected"


@dataclass(frozen=True)
class DailySignal:
    as_of: pd.Timestamp  # ultimo giorno di prezzi usato
    weights: pd.Series  # pesi target, solo quelli != 0
    pairs: pd.DataFrame  # coppie aperte: pair, position, z, legs
    result: StrategyResult  # backtest completo della configurazione live (per contesto)


def compute_signal(
    prices: pd.DataFrame,
    sectors: dict[str, str],
    params: StrategyParams = LIVE_PARAMS,
    hedge: HedgeMethod = LIVE_HEDGE,
) -> DailySignal:
    """Pesi target alla chiusura dell'ultimo giorno disponibile."""
    res = run_strategy(prices, params, sectors=sectors, hedge=hedge)
    as_of = pd.Timestamp(prices.index.max())
    w = res.target_weights.loc[as_of]
    w = w[w.abs() > 1e-12]

    rows = []
    if not res.pair_positions.empty:
        last_pos = res.pair_positions.loc[as_of]
        last_z = res.pair_zscores.loc[as_of] if not res.pair_zscores.empty else None
        for pair, pos in last_pos[last_pos != 0].items():
            y, x = str(pair).split("/")
            rows.append(
                {
                    "pair": pair,
                    "side": "long spread" if pos > 0 else "short spread",
                    "position": float(pos),
                    "z": float(last_z[pair]) if last_z is not None else np.nan,
                    "weight_y": float(w.get(y, 0.0)),
                    "weight_x": float(w.get(x, 0.0)),
                }
            )
    cols = ["pair", "side", "position", "z", "weight_y", "weight_x"]
    return DailySignal(as_of, w, pd.DataFrame(rows, columns=cols), res)


def paper_pnl(
    prices: pd.DataFrame,
    log: pd.DataFrame,
    signals: pd.DataFrame,
    params: StrategyParams = LIVE_PARAMS,
) -> BacktestResult | None:
    """P&L dai soli segnali registrati.

    `log`: una riga per giorno registrato (as_of_date); `signals`: as_of_date, ticker,
    target_weight (solo pesi != 0). I giorni senza registrazione (job non partito)
    mantengono l'ultimo target: le posizioni restano aperte, come nella realtà.
    """
    if log.empty:
        return None
    days = pd.DatetimeIndex(pd.to_datetime(log["as_of_date"])).sort_values().unique()
    tw = (
        signals.assign(as_of_date=pd.to_datetime(signals["as_of_date"]))
        .pivot_table(index="as_of_date", columns="ticker", values="target_weight", aggfunc="sum")
        .reindex(days)
        .fillna(0.0)
        if not signals.empty
        else pd.DataFrame(index=days)
    )
    px = prices.loc[days[0] :]
    tickers = [t for t in tw.columns if t in px.columns]
    tw = tw.reindex(columns=tickers).reindex(px.index).ffill().fillna(0.0)
    if not tickers:  # mai una posizione: rendimento nullo
        zero = pd.Series(0.0, index=px.index)
        return BacktestResult(zero, zero, pd.DataFrame(index=px.index), zero, zero)
    return run_backtest(
        px[tickers],
        tw,
        cost_bps=params.cost_bps,
        borrow_bps_annual=params.borrow_bps_annual,
        execution_lag=params.execution_lag,
    )
