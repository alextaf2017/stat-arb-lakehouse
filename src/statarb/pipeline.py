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
from statarb.cointegration import (
    TEST_COLUMNS,
    apply_selection,
    ols_hedge_ratio,
    select_pairs,
    test_all_pairs,
)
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
    pair_zscores: pd.DataFrame = field(default_factory=pd.DataFrame)  # z-score, NaN se non tradata


def _pair_signal(
    log_px: pd.DataFrame,
    y: str,
    x: str,
    formation_idx: pd.DatetimeIndex,
    trading_idx: pd.DatetimeIndex,
    params: StrategyParams,
    hedge: HedgeMethod,
    close_at_end: bool = True,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """(posizione, beta, z-score) della coppia sui giorni di trading.

    `close_at_end=False` per la finestra ancora in corso (paper trading): il suo ultimo
    giorno è "oggi", non la fine del periodo, quindi non si chiude nulla.
    """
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
    if close_at_end:
        pos.iloc[-1] = 0.0  # chiusura forzata a fine periodo di trading
    return pos, beta.ffill().fillna(beta0), z


@dataclass(frozen=True)
class Window:
    formation_idx: pd.DatetimeIndex
    trading_idx: pd.DatetimeIndex

    @property
    def trading_start(self) -> pd.Timestamp:
        return pd.Timestamp(self.trading_idx[0])


def walk_forward_windows(
    dates: pd.DatetimeIndex, formation_days: int, trading_days: int
) -> list[Window]:
    """Finestre formazione/trading consecutive sul calendario `dates`."""
    F, T = formation_days, trading_days
    if len(dates) <= F:
        raise ValueError(f"servono più di {F} giorni di prezzi")
    return [
        Window(dates[start - F : start], dates[start : start + T])
        for start in range(F, len(dates), T)
    ]


def formation_prices(prices: pd.DataFrame, window: Window) -> pd.DataFrame:
    """Prezzi della formazione, solo titoli con storia completa (niente riempimenti)."""
    form = prices.loc[window.formation_idx]
    return form.loc[:, form.notna().all()]


def screen_all_windows(
    prices: pd.DataFrame,
    sectors: dict[str, str] | None,
    formation_days: int,
    trading_days: int,
) -> pd.DataFrame:
    """Test di cointegrazione per ogni finestra di formazione (versione pandas, sequenziale).

    Restituisce una riga per (trading_start, coppia). Su Databricks la stessa tabella è
    prodotta in parallelo da `statarb.lakehouse.screening`.
    """
    prices = prices.sort_index()
    windows = walk_forward_windows(pd.DatetimeIndex(prices.index), formation_days, trading_days)
    out = []
    for w in windows:
        tests = test_all_pairs(
            formation_prices(prices, w), sectors, min_obs=int(0.8 * formation_days)
        )
        out.append(tests.assign(trading_start=w.trading_start))
    return pd.concat(out, ignore_index=True)


def run_from_screens(
    prices: pd.DataFrame,
    screens: pd.DataFrame,
    params: StrategyParams | None = None,
    hedge: HedgeMethod = "kalman",
) -> StrategyResult:
    """Selezione + trading + backtest a partire da test già calcolati (`screen_all_windows`).

    `screens` deve essere stato calcolato con gli stessi `formation_days`/`trading_days`
    di `params`: le finestre sono ricostruite dal calendario dei prezzi.
    """
    params = params or StrategyParams()
    prices = prices.sort_index()
    log_px: pd.DataFrame = np.log(prices)  # type: ignore[assignment]
    dates = pd.DatetimeIndex(prices.index)
    F = params.formation_days
    windows = walk_forward_windows(dates, F, params.trading_days)
    by_start = (
        {
            pd.Timestamp(k).normalize(): g.drop(columns="trading_start")  # type: ignore[arg-type]
            for k, g in screens.groupby("trading_start")
        }
        if len(screens)
        else {}
    )

    weights = pd.DataFrame(0.0, index=dates, columns=prices.columns)
    periods: list[PeriodLog] = []
    selected_screens: list[pd.DataFrame] = []
    positions: dict[str, list[pd.Series]] = {}
    zscores: dict[str, list[pd.Series]] = {}

    for w in windows:
        tests = by_start.get(w.trading_start.normalize(), pd.DataFrame(columns=TEST_COLUMNS))
        screen = apply_selection(
            tests,
            fdr_alpha=params.fdr_alpha,
            require_johansen=params.require_johansen,
            min_half_life=params.min_half_life,
            max_half_life=params.max_half_life,
        )
        pairs = select_pairs(screen, params.max_pairs)
        selected_screens.append(screen.assign(trading_start=w.trading_start))
        periods.append(
            PeriodLog(
                formation_start=pd.Timestamp(w.formation_idx[0]),
                trading_start=w.trading_start,
                trading_end=pd.Timestamp(w.trading_idx[-1]),
                n_tested=len(screen),
                n_selected=int(screen["selected"].sum()) if len(screen) else 0,
                pairs=pairs,
            )
        )
        if not pairs:
            continue
        slot = 1.0 / (params.max_pairs if params.capital == "slots" else len(pairs))
        for y, x in pairs:
            complete = len(w.trading_idx) == params.trading_days
            pos, beta, z = _pair_signal(
                log_px, y, x, w.formation_idx, w.trading_idx, params, hedge, close_at_end=complete
            )
            wts = pair_weights(pos, beta, y, x) * slot
            weights.loc[w.trading_idx, [y, x]] += wts[[y, x]].to_numpy()
            positions.setdefault(f"{y}/{x}", []).append(pos)
            zscores.setdefault(f"{y}/{x}", []).append(z)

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
    return StrategyResult(
        backtest=bt,
        target_weights=weights,
        periods=periods,
        screens=pd.concat(selected_screens, ignore_index=True),
        pair_positions=pair_pos,
        pair_zscores=pd.DataFrame({k: pd.concat(v) for k, v in zscores.items()}).reindex(dates[F:])
        if zscores
        else pd.DataFrame(),
    )


def run_strategy(
    prices: pd.DataFrame,
    params: StrategyParams | None = None,
    sectors: dict[str, str] | None = None,
    hedge: HedgeMethod = "kalman",
) -> StrategyResult:
    """Walk-forward completo: screening di tutte le finestre, poi selezione, trading, backtest."""
    params = params or StrategyParams()
    screens = screen_all_windows(prices, sectors, params.formation_days, params.trading_days)
    return run_from_screens(prices, screens, params, hedge)
