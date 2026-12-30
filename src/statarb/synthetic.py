"""Dati sintetici con proprietà note: per i test e per le demo senza internet."""

from __future__ import annotations

import numpy as np
import pandas as pd


def cointegrated_pair(
    n: int = 1000,
    beta: float = 1.2,
    alpha: float = 0.3,
    half_life: float = 10.0,
    spread_sd: float = 0.03,
    x_vol: float = 0.015,
    seed: int = 0,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """log y = alpha + beta*log x + S, con S processo OU di half-life e dev. std. note.

    Restituisce (prezzi y, prezzi x, spread vero S) su un indice di giorni lavorativi.
    """
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n, name="date")
    log_x = np.log(50.0) + np.cumsum(rng.normal(0.0002, x_vol, n))
    b = np.exp(-np.log(2) / half_life)
    eps_sd = spread_sd * np.sqrt(1 - b**2)
    s = np.empty(n)
    s[0] = rng.normal(0, spread_sd)
    for t in range(1, n):
        s[t] = b * s[t - 1] + rng.normal(0, eps_sd)
    log_y = alpha + beta * log_x + s
    return (
        pd.Series(np.exp(log_y), idx, name="Y"),
        pd.Series(np.exp(log_x), idx, name="X"),
        pd.Series(s, idx, name="spread"),
    )


def random_walks(n: int = 1000, k: int = 2, vol: float = 0.015, seed: int = 0) -> pd.DataFrame:
    """k random walk indipendenti (NON cointegrati) come prezzi."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n, name="date")
    logp = np.log(50.0) + np.cumsum(rng.normal(0, vol, (n, k)), axis=0)
    return pd.DataFrame(np.exp(logp), index=idx, columns=[f"RW{i}" for i in range(k)])


def demo_universe(
    n: int = 1500, n_sectors: int = 4, noise_per_sector: int = 2, seed: int = 42
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Universo finto diviso in settori: in ognuno una coppia cointegrata + random walk.

    Restituisce (prezzi, mappa ticker -> settore), da passare a `run_strategy`.
    """
    cols: dict[str, np.ndarray] = {}
    sectors: dict[str, str] = {}
    for i in range(n_sectors):
        sec = f"S{i}"
        y, x, _ = cointegrated_pair(
            n=n, beta=0.8 + 0.2 * i, half_life=4 + 3 * i, spread_sd=0.025, seed=seed + i
        )
        cols[f"{sec}_A"], cols[f"{sec}_B"] = y.to_numpy(), x.to_numpy()
        rw = random_walks(n=n, k=noise_per_sector, seed=seed + 100 + i)
        for j, c in enumerate(rw.columns):
            cols[f"{sec}_N{j}"] = rw[c].to_numpy()
        for t in [f"{sec}_A", f"{sec}_B"] + [f"{sec}_N{j}" for j in range(noise_per_sector)]:
            sectors[t] = sec
    idx = pd.bdate_range("2015-01-01", periods=n, name="date")
    return pd.DataFrame(cols, index=idx), sectors


def factor_universe(
    n: int = 1200,
    n_sectors: int = 4,
    per_sector: int = 5,
    n_reverting: int = 6,
    half_life: float = 5.0,
    idio_sd: float = 0.04,
    seed: int = 0,
) -> tuple[pd.DataFrame, dict[str, str], list[str]]:
    """Universo con struttura fattoriale (mercato + settore) per la strategia sui residui.

    I primi `n_reverting` titoli hanno una componente idiosincratica che torna alla media
    (OU sul livello del log-prezzo, half-life nota); gli altri hanno rumore i.i.d.
    Restituisce (prezzi, settori, titoli mean-reverting).
    """
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2012-01-02", periods=n, name="date")
    mkt = rng.normal(0.0003, 0.011, n)
    sec = rng.normal(0, 0.007, (n, n_sectors))
    b = np.exp(-np.log(2) / half_life)
    cols, sectors, reverting = {}, {}, []
    k = 0
    for j in range(n_sectors):
        for i in range(per_sector):
            name = f"S{j}_{i}"
            beta_m = rng.uniform(0.7, 1.3)
            beta_s = rng.uniform(0.6, 1.2)
            if k < n_reverting:
                lvl = np.zeros(n)
                for t in range(1, n):
                    lvl[t] = b * lvl[t - 1] + rng.normal(0, idio_sd * np.sqrt(1 - b**2))
                idio = np.diff(lvl, prepend=0.0)
                reverting.append(name)
            else:
                idio = rng.normal(0, 0.008, n)
            r = beta_m * mkt + beta_s * sec[:, j] + idio
            cols[name] = 50.0 * np.exp(np.cumsum(r))
            sectors[name] = f"S{j}"
            k += 1
    return pd.DataFrame(cols, index=idx), sectors, reverting
