"""Hedge ratio dinamico con filtro di Kalman.

Modello a spazio degli stati (stato = [alpha_t, beta_t], random walk):

    osservazione:  y_t = alpha_t + beta_t * x_t + eps_t,       eps_t ~ N(0, R)
    transizione:   [alpha, beta]_t = [alpha, beta]_{t-1} + w_t,  w_t ~ N(0, Q)
    Q = diag(q_alpha, q_beta)

Una scelta di modellazione importante: lo spread di una coppia cointegrata è PERSISTENTE
(un OU con half-life di giorni o settimane), mentre il filtro assume eps_t i.i.d. Se si
lascia muovere liberamente alpha (q_alpha > 0, come nella formulazione "di libro" con
Q = delta/(1-delta) * I), il filtro attribuisce ogni scostamento persistente a un cambio
di alpha e "insegue" lo spread: il segnale di mean reversion sparisce. Per questo il
default è q_alpha = 0 (alpha fisso dopo l'inizializzazione) e solo beta può variare.

Nessun look-ahead: lo spread al giorno t è l'errore di PREVISIONE
    e_t = y_t - (alpha_{t|t-1} + beta_{t|t-1} * x_t)
calcolato con lo stato stimato usando solo i dati fino a t-1; la sua varianza prevista
F_t standardizza lo spread (z_t = e_t / sqrt(F_t)) senza finestre mobili.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def kalman_hedge(
    y: pd.Series,
    x: pd.Series,
    q_beta: float = 1e-6,
    q_alpha: float = 0.0,
    obs_var: float | None = None,
    init_state: tuple[float, float] | None = None,
    init_cov: np.ndarray | None = None,
    warmup: int = 60,
) -> pd.DataFrame:
    """Filtro di Kalman su due serie (di solito log-prezzi) allineate, senza NaN.

    Args:
        q_beta, q_alpha: varianza giornaliera del random walk di beta e alpha.
        obs_var: varianza R del rumore di osservazione. Se None: varianza dei residui OLS
            sulle prime `warmup` osservazioni.
        init_state: (alpha, beta) iniziali. Se None: OLS sulle prime `warmup` osservazioni.
        init_cov: covarianza iniziale dello stato (2x2). Se None: R * (X'X)^-1 dell'OLS
            sulle prime `warmup` osservazioni, cioè l'incertezza effettiva della stima.

    Returns:
        DataFrame con alpha, beta (stime filtrate a fine giornata t, usabili per decidere
        a t), spread (e_t), spread_var (F_t), z (e_t / sqrt(F_t)).
    """
    if q_beta < 0 or q_alpha < 0:
        raise ValueError("le varianze di transizione devono essere >= 0")
    df = pd.concat({"y": y, "x": x}, axis=1)
    if df.isna().any().any():
        raise ValueError("le serie non devono contenere NaN")
    yv = df["y"].to_numpy(dtype=float)
    xv = df["x"].to_numpy(dtype=float)
    n = yv.size

    w = max(3, min(warmup, n))
    X0 = np.column_stack([np.ones(w), xv[:w]])
    coef, *_ = np.linalg.lstsq(X0, yv[:w], rcond=None)
    if obs_var is None:
        obs_var = float(np.var(yv[:w] - X0 @ coef, ddof=2))
    obs_var = max(float(obs_var), 1e-10)
    theta = np.asarray(init_state if init_state is not None else coef, dtype=float)
    if init_cov is None:
        init_cov = obs_var * np.linalg.pinv(X0.T @ X0)
    P = np.asarray(init_cov, dtype=float).copy()
    Q = np.diag([q_alpha, q_beta])

    out = np.empty((n, 5))
    for t in range(n):
        H = np.array([1.0, xv[t]])
        P = P + Q  # predizione: lo stato è un random walk
        e = yv[t] - H @ theta
        F = float(H @ P @ H + obs_var)
        K = P @ H / F
        theta = theta + K * e
        P = P - np.outer(K, H) @ P
        out[t] = (theta[0], theta[1], e, F, e / np.sqrt(F))

    return pd.DataFrame(out, index=df.index, columns=["alpha", "beta", "spread", "spread_var", "z"])
