"""Protocollo formazione/trading (walk-forward) per il pairs trading.

    |---- formazione (F giorni) ----|---- trading (T giorni) ----|
                                    |---- formazione ------------|---- trading ----|  ...

1. Formazione: si testano le coppie e si selezionano le migliori SOLO con dati passati.
2. Trading: le coppie selezionate si tradano nei T giorni successivi; a fine periodo
   tutte le posizioni vengono chiuse e si riparte con una nuova formazione.

Hedge ratio:
  * "kalman": beta e alpha aggiornati ogni giorno (filtro inizializzato sulla formazione);
  * "static": beta e alpha OLS della formazione, z-score con media/dev. std. della formazione.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from statarb.backtest import BacktestResult, run_backtest
from statarb.cointegration import ols_hedge_ratio, screen_pairs, select_pairs
from statarb.config import StrategyParams
from statarb.kalman import kalman_hedge
from statarb.signals import pair_weights, zscore_positions

HedgeMethod = Literal["kalman", "static"]


@dataclass
class PeriodLog:
    formation_start: pd.Timestamp
    trading_start: pd.Timestamp
    trading_end: pd.Timestamp
    n_tested: int
    n_selected: int
    pairs: list[tuple[str, str]]


@dataclass
class StrategyResult:
    backtest: BacktestResult
    target_weights: pd.DataFrame
    periods: list[PeriodLog] = field(default_factory=list)
    screens: pd.DataFrame = field(default_factory=pd.DataFrame)  # tutti i test, per periodo
    pair_positions: pd.DataFrame = field(default_factory=pd.DataFrame)  # +1/-1/0 per coppia


def _pair_signal(
    log_px: pd.DataFrame,
    y: str,
    x: str,
    formation_idx: pd.DatetimeIndex,
    trading_idx: pd.DatetimeIndex,
    params: StrategyParams,
    hedge: HedgeMethod,
) -> tuple[pd.Series, pd.Series]:
    """(posizione, beta) della coppia sui giorni di trading."""
    form = log_px.loc[formation_idx, [y, x]].dropna()
    alpha0, beta0 = ols_hedge_ratio(form[y].to_numpy(), form[x].to_numpy())
    resid = form[y] - alpha0 - beta0 * form[x]

    if hedge == "kalman":
        # Log-prezzi normalizzati all'inizio della formazione (x ≈ 0 ± qualche decimo):
        # così un aggiornamento di beta non sposta artificialmente il livello dello spread.
        window = log_px.loc[formation_idx.union(trading_idx), [y, x]].ffill().dropna()
        window = window - window.iloc[0]
        f = window.loc[form.index]
        X0 = np.column_stack([np.ones(len(f)), f[x].to_numpy()])
        a_n, b_n = ols_hedge_ratio(f[y].to_numpy(), f[x].to_numpy())
        r_var = float(np.var(f[y].to_numpy() - X0 @ np.array([a_n, b_n]), ddof=2))
        kf = kalman_hedge(
            window[y],
            window[x],
            q_beta=params.kalman_q_beta,
            obs_var=r_var,
            init_state=(a_n, b_n),
            init_cov=r_var * np.linalg.pinv(X0.T @ X0),
        )
        z = kf["z"].reindex(trading_idx)
        beta = kf["beta"].reindex(trading_idx)
    else:
        trade = log_px.loc[trading_idx, [y, x]]
        spread = trade[y] - alpha0 - beta0 * trade[x]
        z = (spread - resid.mean()) / resid.std(ddof=1)
        beta = pd.Series(beta0, index=trading_idx)

    # Senza prezzo quel giorno non si decide nulla: z = NaN => flat.
    missing = log_px.loc[trading_idx, [y, x]].isna().any(axis=1)
    z = z.mask(missing)

    pos = zscore_positions(z, params.entry_z, params.exit_z, params.stop_z)
    pos.iloc[-1] = 0.0  # chiusura forzata a fine periodo di trading
    return pos, beta.ffill().fillna(beta0)


def run_strategy(
    prices: pd.DataFrame,
    params: StrategyParams | None = None,
    sectors: dict[str, str] | None = None,
    hedge: HedgeMethod = "kalman",
) -> StrategyResult:
    """Esegue l'intero walk-forward e il backtest su `prices` (wide, prezzi aggiustati)."""
    params = params or StrategyParams()
    prices = prices.sort_index()
    log_px: pd.DataFrame = np.log(prices)  # type: ignore[assignment]
    dates = pd.DatetimeIndex(prices.index)
    F, T = params.formation_days, params.trading_days
    if len(dates) <= F:
        raise ValueError(f"servono più di {F} giorni di prezzi")

    weights = pd.DataFrame(0.0, index=dates, columns=prices.columns)
    periods: list[PeriodLog] = []
    screens: list[pd.DataFrame] = []
    positions: dict[str, list[pd.Series]] = {}
    slot = 1.0 / params.max_pairs  # capitale per coppia

    for start in range(F, len(dates), T):
        formation_idx = dates[start - F : start]
        trading_idx = dates[start : start + T]
        form_px = prices.loc[formation_idx]
        # Solo titoli con storia completa in formazione (niente riempimenti artificiali).
        form_px = form_px.loc[:, form_px.notna().all()]

        screen = screen_pairs(
            form_px,
            sectors=sectors,
            fdr_alpha=params.fdr_alpha,
            min_half_life=params.min_half_life,
            max_half_life=params.max_half_life,
            min_obs=int(0.8 * F),
        )
        pairs = select_pairs(screen, params.max_pairs)
        screens.append(screen.assign(trading_start=trading_idx[0]))
        periods.append(
            PeriodLog(
                formation_start=formation_idx[0],
                trading_start=trading_idx[0],
                trading_end=trading_idx[-1],
                n_tested=len(screen),
                n_selected=int(screen["selected"].sum()) if len(screen) else 0,
                pairs=pairs,
            )
        )

        for y, x in pairs:
            pos, beta = _pair_signal(log_px, y, x, formation_idx, trading_idx, params, hedge)
            w = pair_weights(pos, beta, y, x) * slot
            weights.loc[trading_idx, [y, x]] += w[[y, x]].to_numpy()
            key = f"{y}/{x}"
            positions.setdefault(key, []).append(pos)

    bt = run_backtest(
        prices,
        weights,
        cost_bps=params.cost_bps,
        borrow_bps_annual=params.borrow_bps_annual,
        execution_lag=params.execution_lag,
    )
    # Il primo periodo di formazione non è investibile: lo togliamo dalle serie.
    first = dates[F]
    bt = BacktestResult(
        returns=bt.returns.loc[first:],
        gross_returns=bt.gross_returns.loc[first:],
        weights=bt.weights.loc[first:],
        turnover=bt.turnover.loc[first:],
        costs=bt.costs.loc[first:],
    )
    pair_pos = (
        pd.DataFrame({k: pd.concat(v) for k, v in positions.items()}).reindex(dates[F:]).fillna(0.0)
        if positions
        else pd.DataFrame()
    )
    all_screens = pd.concat(screens, ignore_index=True) if screens else pd.DataFrame()
    return StrategyResult(
        backtest=bt,
        target_weights=weights,
        periods=periods,
        screens=all_screens,
        pair_positions=pair_pos,
    )
