"""Stima di un processo di Ornstein-Uhlenbeck sullo spread.

    dS = theta * (mu - S) dt + sigma dW

In tempo discreto (dt = 1 giorno) è un AR(1):  S_t = a + b * S_{t-1} + e_t, con
    b = exp(-theta),  mu = a / (1 - b),  half-life = ln(2) / theta.

La half-life è il numero di giorni attesi perché uno scostamento dalla media si dimezzi:
dice quanto a lungo si resterà in posizione.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class OUFit:
    theta: float  # velocità di ritorno alla media (per giorno); nan se non mean-reverting
    mu: float  # livello di equilibrio
    sigma: float  # volatilità istantanea
    sigma_eq: float  # deviazione standard stazionaria = sigma / sqrt(2*theta)
    half_life: float  # giorni; inf se lo spread non torna alla media


def fit_ou(spread: np.ndarray) -> OUFit:
    """Fit OLS dell'AR(1) e conversione nei parametri OU."""
    s = np.asarray(spread, dtype=float)
    s = s[~np.isnan(s)]
    if s.size < 10:
        raise ValueError("servono almeno 10 osservazioni")

    lag, cur = s[:-1], s[1:]
    X = np.column_stack([np.ones_like(lag), lag])
    (a, b), *_ = np.linalg.lstsq(X, cur, rcond=None)
    resid = cur - (a + b * lag)
    sd_e = float(np.std(resid, ddof=2))

    if not 0 < b < 1:
        # b >= 1: random walk o esplosivo; b <= 0: oscillazione, non un OU sensato.
        return OUFit(theta=np.nan, mu=np.nan, sigma=np.nan, sigma_eq=np.nan, half_life=np.inf)

    theta = -np.log(b)
    mu = a / (1 - b)
    # Varianza esatta della discretizzazione: Var(e) = sigma^2 (1 - b^2) / (2 theta)
    sigma = sd_e * np.sqrt(2 * theta / (1 - b**2))
    sigma_eq = sigma / np.sqrt(2 * theta)
    return OUFit(
        theta=float(theta),
        mu=float(mu),
        sigma=float(sigma),
        sigma_eq=float(sigma_eq),
        half_life=float(np.log(2) / theta),
    )
