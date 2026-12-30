"""Statistical arbitrage sui residui (Avellaneda & Lee, 2010), versione giornaliera.

Il pairs trading lavora su poche coppie scelte una volta per semestre. Qui invece, OGNI
giorno e per OGNI titolo:

1. si stimano i fattori comuni sugli ultimi giorni:
   * "pca":    i primi k "eigenportfolio" della matrice di correlazione (252 giorni);
   * "sector": il mercato (media equipesata) e il settore del titolo (media degli ALTRI
               titoli dello stesso settore, così il titolo non spiega sé stesso);
2. si regrediscono i rendimenti del titolo sui fattori (finestra di `window` giorni):
       r_i = alpha_i + sum_f beta_if F_f + eps_i
3. il residuo cumulato X_i = cumsum(eps_i) si modella come un Ornstein-Uhlenbeck
   (AR(1) sui livelli): velocità kappa, media m, deviazione di equilibrio sigma_eq;
4. s-score = -(m_i - media cross-section di m) / sigma_eq_i
   (con l'intercetta, i residui OLS sommano a zero, quindi X_i a fine finestra è 0 e lo
   scostamento dalla media è -m_i);
5. segnali (solo per titoli con kappa > kappa_min, cioè ritorno alla media abbastanza
   veloce): long se s < -entry, short se s > +entry; si chiude quando |s| torna sotto exit;
6. ogni posizione è COPERTA dai fattori: long 1 € del titolo, short beta_if € di ogni
   fattore. Il portafoglio risultante è (quasi) neutrale al mercato e al settore.

I pesi decisi alla chiusura di t usano solo rendimenti fino a t; il backtest li esegue a
t+1 come per il pairs trading (stesso motore, stessi costi).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from statarb.backtest import BacktestResult, run_backtest

FactorModel = Literal["pca", "sector"]


@dataclass(frozen=True)
class ResidualParams:
    model: FactorModel = "pca"
    n_factors: int = 3  # solo per "pca"
    window: int = 60  # giorni per regressione fattoriale e fit OU
    corr_window: int = 252  # giorni per la matrice di correlazione (PCA)
    entry: float = 1.25
    exit: float = 0.5
    kappa_min: float = 252 / 30  # ritorno alla media in meno di ~30 giorni (per anno)
    gross: float = 1.0  # esposizione lorda quando ci sono posizioni
    cost_bps: float = 5.0
    borrow_bps_annual: float = 50.0
    execution_lag: int = 1


@dataclass
class ResidualResult:
    backtest: BacktestResult
    target_weights: pd.DataFrame
    positions: pd.DataFrame  # +1 long titolo, -1 short titolo, 0 flat
    sscores: pd.DataFrame  # NaN dove il titolo non è stimabile


@dataclass(frozen=True)
class DayModel:
    """Stima di un giorno: s-score e copertura fattoriale per i titoli validi."""

    tickers: list[str]
    s: np.ndarray  # (n,)
    kappa: np.ndarray  # (n,) annualizzato; nan se non mean-reverting
    hedge: np.ndarray  # (n, n): riga i = pesi del portafoglio "1 € di i coperto dai fattori"


def _ou_scores(eps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(s-score, kappa annuo) dai residui (finestra x titoli), vettoriale sui titoli."""
    X = np.cumsum(eps, axis=0)
    prev, nxt = X[:-1], X[1:]
    mp, mn = prev.mean(axis=0), nxt.mean(axis=0)
    vp = ((prev - mp) ** 2).mean(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        b = ((prev - mp) * (nxt - mn)).mean(axis=0) / vp
        a = mn - b * mp
        zeta = nxt - (a + b * prev)
        var_z = zeta.var(axis=0, ddof=2)
        ok = (b > 0) & (b < 1) & (vp > 0)
        kappa = np.where(ok, -np.log(np.where(ok, b, 0.5)) * 252, np.nan)
        m = np.where(ok, a / (1 - b), np.nan)
        sig_eq = np.where(ok, np.sqrt(var_z / (1 - b**2)), np.nan)
        m_c = m - np.nanmean(m) if ok.any() else m
        s = -m_c / sig_eq
    return s, kappa


def _fit_day(
    R_win: np.ndarray, R_corr: np.ndarray | None, sector_ids: np.ndarray, p: ResidualParams
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Regressione fattoriale -> (s, kappa, hedge). R_win: window x n rendimenti."""
    w, n = R_win.shape
    eye = np.eye(n)
    if p.model == "pca":
        assert R_corr is not None
        sd = R_corr.std(axis=0, ddof=1)
        Z = (R_corr - R_corr.mean(axis=0)) / sd
        C = (Z.T @ Z) / (len(Z) - 1)
        vals, vecs = np.linalg.eigh(C)
        V = vecs[:, ::-1][:, : p.n_factors]  # autovettori principali
        Q = V / sd[:, None]  # pesi degli eigenportfolio (n x k)
        F = R_win @ Q  # rendimenti dei fattori (w x k)
        X = np.column_stack([np.ones(w), F])
        coef, *_ = np.linalg.lstsq(X, R_win, rcond=None)  # (k+1) x n
        eps = R_win - X @ coef
        betas = coef[1:]  # k x n
        hedge = eye - betas.T @ Q.T  # riga i: e_i - sum_f beta_if q_f
    else:
        # Mercato equipesato + settore "leave-one-out" (gli altri titoli del settore).
        mkt_w = np.full(n, 1.0 / n)
        M = R_win @ mkt_w
        same = sector_ids[:, None] == sector_ids[None, :]
        np.fill_diagonal(same, False)
        cnt = same.sum(axis=1)
        S_w = np.where(cnt[:, None] > 0, same / np.maximum(cnt, 1)[:, None], 0.0)  # n x n
        S = R_win @ S_w.T  # w x n: fattore di settore per ciascun titolo
        # Regressione per titolo [1, M, S_i] con equazioni normali in batch.
        ones = np.ones(w)
        Xb = np.stack([np.broadcast_to(ones, (n, w)), np.broadcast_to(M, (n, w)), S.T], axis=2)
        has_sec = cnt > 0
        Xb[~has_sec, :, 2] = 0.0
        XtX = np.einsum("nwk,nwj->nkj", Xb, Xb)
        XtX[~has_sec, 2, 2] = 1.0  # niente settore: coefficiente fissato a 0
        Xty = np.einsum("nwk,wn->nk", Xb, R_win)
        coef = np.linalg.solve(XtX, Xty[..., None])[..., 0]  # n x 3
        fitted = np.einsum("nwk,nk->wn", Xb, coef)
        eps = R_win - fitted
        b_m, b_s = coef[:, 1], np.where(has_sec, coef[:, 2], 0.0)
        hedge = eye - b_m[:, None] * mkt_w[None, :] - b_s[:, None] * S_w
    s, kappa = _ou_scores(eps)
    return s, kappa, hedge


def day_model(
    returns: pd.DataFrame, t: int, sectors: dict[str, str], p: ResidualParams
) -> DayModel | None:
    """Stima del giorno t (posizione nell'indice) usando solo rendimenti fino a t incluso."""
    L = max(p.window, p.corr_window if p.model == "pca" else 0)
    if t + 1 < L:
        return None
    hist = returns.iloc[t + 1 - L : t + 1]
    valid = [c for c in hist.columns[hist.notna().all().to_numpy()]]
    if p.model == "sector":
        valid = [c for c in valid if c in sectors]
    if len(valid) < max(5, p.n_factors + 3):
        return None
    H = hist[valid].to_numpy(dtype=float)
    R_win = H[-p.window :]
    R_corr = H[-p.corr_window :] if p.model == "pca" else None
    codes = pd.Index(sorted({sectors.get(c, c) for c in valid}))
    sector_ids = np.array([codes.get_loc(sectors.get(c, c)) for c in valid])
    s, kappa, hedge = _fit_day(R_win, R_corr, sector_ids, p)
    return DayModel([str(c) for c in valid], s, kappa, hedge)


def run_residual_strategy(
    prices: pd.DataFrame, sectors: dict[str, str], params: ResidualParams | None = None
) -> ResidualResult:
    p = params or ResidualParams()
    if not 0 <= p.exit < p.entry:
        raise ValueError("serve 0 <= exit < entry")
    prices = prices.sort_index()
    returns = prices.pct_change(fill_method=None)
    tickers = list(prices.columns)
    col = {t: i for i, t in enumerate(tickers)}
    T, N = len(prices), len(tickers)

    W = np.zeros((T, N))
    P = np.zeros((T, N))
    Sc = np.full((T, N), np.nan)
    pos = np.zeros(N)
    for t in range(T):
        dm = day_model(returns, t, sectors, p)
        new = np.zeros(N)
        if dm is not None:
            idx = np.array([col[c] for c in dm.tickers])
            s = dm.s
            Sc[t, idx] = s
            eligible = np.isfinite(s) & (dm.kappa > p.kappa_min)
            cur = pos[idx]
            nxt = cur.copy()
            # chiusure: lo s-score è rientrato, o il titolo non è più stimabile
            close_long = (cur > 0) & (~np.isfinite(s) | (s > -p.exit))
            close_short = (cur < 0) & (~np.isfinite(s) | (s < p.exit))
            nxt[close_long | close_short] = 0.0
            # aperture
            flat = nxt == 0
            nxt[flat & eligible & (s < -p.entry)] = 1.0
            nxt[flat & eligible & (s > p.entry)] = -1.0
            new[idx] = nxt
            if np.any(nxt != 0):
                w_valid = nxt @ dm.hedge  # somma delle posizioni coperte dai fattori
                g = np.abs(w_valid).sum()
                if g > 0:
                    W[t, idx] = w_valid * (p.gross / g)
        pos = new  # titoli non stimabili oggi: posizione chiusa
        P[t] = pos

    dates = prices.index
    weights = pd.DataFrame(W, index=dates, columns=tickers)
    bt = run_backtest(
        prices,
        weights,
        cost_bps=p.cost_bps,
        borrow_bps_annual=p.borrow_bps_annual,
        execution_lag=p.execution_lag,
    )
    start = max(p.window, p.corr_window if p.model == "pca" else 0)
    first = dates[min(start, T - 1)]
    bt = BacktestResult(
        returns=bt.returns.loc[first:],
        gross_returns=bt.gross_returns.loc[first:],
        weights=bt.weights.loc[first:],
        turnover=bt.turnover.loc[first:],
        costs=bt.costs.loc[first:],
    )
    return ResidualResult(
        backtest=bt,
        target_weights=weights,
        positions=pd.DataFrame(P, index=dates, columns=tickers),
        sscores=pd.DataFrame(Sc, index=dates, columns=tickers),
    )
