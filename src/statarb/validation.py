"""Validazione statistica di uno Sharpe ottenuto dopo MOLTI tentativi.

Quando si provano N configurazioni e si tiene la migliore, il suo Sharpe è distorto verso
l'alto: anche se nessuna avesse un vero vantaggio, la migliore di N avrebbe uno Sharpe
positivo per puro caso. Gli strumenti qui sotto misurano quanto.

* Probabilistic Sharpe Ratio (Bailey & López de Prado, 2012): probabilità che lo Sharpe
  vero superi una soglia, tenendo conto di lunghezza del campione, asimmetria e code.
* Deflated Sharpe Ratio (Bailey & López de Prado, 2014): PSR con soglia pari allo Sharpe
  massimo ATTESO tra N tentativi senza alcun vantaggio.
* Probability of Backtest Overfitting con CSCV (Bailey, Borwein, López de Prado & Zhu, 2017):
  quante volte la configurazione migliore "in sample" finisce sotto la mediana "out of sample".
* Bootstrap a blocchi circolari: intervallo di confidenza dello Sharpe che rispetta
  l'autocorrelazione dei rendimenti.

Convenzione: dove non indicato, gli Sharpe sono PER PERIODO (giornalieri), non annualizzati.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

EULER_GAMMA = 0.5772156649015329


def sharpe_per_period(r: np.ndarray) -> float:
    r = np.asarray(r, dtype=float)
    sd = r.std(ddof=1)
    return float(r.mean() / sd) if sd > 0 else np.nan


def probabilistic_sharpe(
    sr: float, n_obs: int, skew: float = 0.0, kurtosis: float = 3.0, sr_benchmark: float = 0.0
) -> float:
    """PSR = P(Sharpe vero > sr_benchmark | Sharpe stimato `sr` su `n_obs` periodi).

    `kurtosis` è la kurtosi "piena" (3 per la normale).
    """
    var = 1 - skew * sr + (kurtosis - 1) / 4 * sr**2
    if n_obs < 2 or var <= 0:
        return np.nan
    z = (sr - sr_benchmark) * np.sqrt(n_obs - 1) / np.sqrt(var)
    return float(stats.norm.cdf(z))


def expected_max_sharpe(n_trials: float, sr_variance: float) -> float:
    """Sharpe massimo atteso tra `n_trials` strategie indipendenti con Sharpe vero nullo.

    E[max] ≈ sqrt(V) * ((1 - γ) Φ⁻¹(1 - 1/N) + γ Φ⁻¹(1 - 1/(N e)))
    """
    if n_trials <= 1:
        return 0.0
    n = float(n_trials)
    q1 = stats.norm.ppf(1 - 1 / n)
    q2 = stats.norm.ppf(1 - 1 / (n * np.e))
    return float(np.sqrt(sr_variance) * ((1 - EULER_GAMMA) * q1 + EULER_GAMMA * q2))


def effective_trials(returns: pd.DataFrame) -> float:
    """Numero "effettivo" di tentativi indipendenti dalla correlazione media tra le strategie.

    N_eff = ρ̄ + (1 - ρ̄) N: con correlazione 1 tutte le prove sono la stessa (N_eff = 1),
    con correlazione 0 sono N prove indipendenti.
    """
    r = returns.loc[:, returns.std() > 0]
    n = r.shape[1]
    if n <= 1:
        return float(n)
    c = np.corrcoef(r.to_numpy().T)
    rho = float((c.sum() - n) / (n * (n - 1)))
    rho = min(max(rho, 0.0), 1.0)
    return rho + (1 - rho) * n


@dataclass(frozen=True)
class DeflatedSharpe:
    best: str
    sr: float  # Sharpe per periodo della migliore
    sr_annual: float
    n_obs: int
    skew: float
    kurtosis: float
    n_trials: float
    sr_variance: float  # varianza degli Sharpe (per periodo) tra i tentativi
    sr_expected_max: float  # soglia "deflazionata", per periodo
    sr_expected_max_annual: float
    psr_zero: float  # P(SR vero > 0), senza correggere per i tentativi
    dsr: float  # P(SR vero > max atteso da N tentativi nulli)


def deflated_sharpe(
    returns: pd.DataFrame, n_trials: float | None = None, periods_per_year: int = 252
) -> DeflatedSharpe:
    """DSR della colonna con lo Sharpe più alto. `returns`: date x configurazioni."""
    r = returns.loc[:, returns.std() > 0]
    srs = r.apply(lambda c: sharpe_per_period(c.to_numpy()))
    best = str(srs.idxmax())
    x = r[best].to_numpy()
    n = len(x)
    sk = float(stats.skew(x))
    ku = float(stats.kurtosis(x, fisher=False))
    sr = float(srs[best])
    N = float(n_trials if n_trials is not None else r.shape[1])
    v = float(srs.var(ddof=1))
    sr0 = expected_max_sharpe(N, v)
    ann = np.sqrt(periods_per_year)
    return DeflatedSharpe(
        best=best,
        sr=sr,
        sr_annual=sr * ann,
        n_obs=n,
        skew=sk,
        kurtosis=ku,
        n_trials=N,
        sr_variance=v,
        sr_expected_max=sr0,
        sr_expected_max_annual=sr0 * ann,
        psr_zero=probabilistic_sharpe(sr, n, sk, ku, 0.0),
        dsr=probabilistic_sharpe(sr, n, sk, ku, sr0),
    )


@dataclass(frozen=True)
class PBOResult:
    pbo: float  # quota di split in cui il migliore IS finisce sotto la mediana OOS
    n_splits: int
    logits: np.ndarray  # logit del rango relativo OOS del migliore IS, per split
    is_sharpe: np.ndarray  # Sharpe IS del migliore IS, per split (annualizzato)
    oos_sharpe: np.ndarray  # Sharpe OOS dello stesso, per split (annualizzato)
    degradation_slope: float  # pendenza OLS di OOS su IS: < 0 = più bello IS, peggio OOS
    prob_oos_loss: float  # quota di split con Sharpe OOS < 0


def pbo_cscv(returns: pd.DataFrame, n_blocks: int = 16, periods_per_year: int = 252) -> PBOResult:
    """Probability of Backtest Overfitting con Combinatorially Symmetric Cross-Validation.

    Il periodo è diviso in `n_blocks` blocchi contigui; per ognuna delle C(S, S/2)
    combinazioni metà blocchi fanno da in-sample (IS) e l'altra metà da out-of-sample (OOS).
    Per ogni split si sceglie la configurazione migliore IS e si guarda il suo rango OOS.
    """
    if n_blocks % 2 or n_blocks < 4:
        raise ValueError("n_blocks deve essere pari e >= 4")
    r = returns.loc[:, returns.std() > 0].to_numpy(dtype=float)
    T, n = r.shape
    if n < 2:
        raise ValueError("servono almeno 2 configurazioni con rendimenti non costanti")
    edges = np.linspace(0, T, n_blocks + 1).astype(int)
    blocks = [np.arange(edges[i], edges[i + 1]) for i in range(n_blocks)]
    # Somme e somme dei quadrati per blocco: ogni split si calcola senza ripassare i dati.
    s1 = np.array([r[b].sum(axis=0) for b in blocks])
    s2 = np.array([(r[b] ** 2).sum(axis=0) for b in blocks])
    cnt = np.array([len(b) for b in blocks], dtype=float)

    def _sharpe(idx: list[int]) -> np.ndarray:
        m = cnt[idx].sum()
        mu = s1[idx].sum(axis=0) / m
        var = (s2[idx].sum(axis=0) - m * mu**2) / (m - 1)
        sd = np.sqrt(np.maximum(var, 0))
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.where(sd > 0, mu / sd, -np.inf)
        return out

    half = n_blocks // 2
    all_idx = set(range(n_blocks))
    logits, is_sr, oos_sr = [], [], []
    for is_idx in combinations(range(n_blocks), half):
        oos_idx = sorted(all_idx - set(is_idx))
        sr_is = _sharpe(list(is_idx))
        sr_oos = _sharpe(oos_idx)
        star = int(np.argmax(sr_is))
        # Rango relativo OOS in (0, 1): 1 = migliore anche fuori campione.
        rank = stats.rankdata(sr_oos)[star]
        w = rank / (n + 1)
        logits.append(np.log(w / (1 - w)))
        is_sr.append(sr_is[star])
        oos_sr.append(sr_oos[star])

    lg = np.array(logits)
    ann = np.sqrt(periods_per_year)
    is_a, oos_a = np.array(is_sr) * ann, np.array(oos_sr) * ann
    ok = np.isfinite(is_a) & np.isfinite(oos_a)
    slope = float(np.polyfit(is_a[ok], oos_a[ok], 1)[0]) if ok.sum() > 2 else np.nan
    return PBOResult(
        pbo=float((lg <= 0).mean()),
        n_splits=len(lg),
        logits=lg,
        is_sharpe=is_a,
        oos_sharpe=oos_a,
        degradation_slope=slope,
        prob_oos_loss=float((oos_a[ok] < 0).mean()) if ok.any() else np.nan,
    )


@dataclass(frozen=True)
class BootstrapCI:
    sharpe_annual: float
    ci_low: float
    ci_high: float
    p_value: float  # P(Sharpe <= 0) sotto il bootstrap, una coda
    block_length: int
    n_boot: int


def block_bootstrap_sharpe(
    returns: np.ndarray | pd.Series,
    block_length: int = 20,
    n_boot: int = 2000,
    alpha: float = 0.05,
    periods_per_year: int = 252,
    seed: int = 0,
) -> BootstrapCI:
    """Intervallo di confidenza dello Sharpe annualizzato con bootstrap a blocchi circolari.

    Ricampionare blocchi di `block_length` giorni consecutivi conserva l'autocorrelazione
    (le posizioni restano aperte per giorni: i rendimenti non sono indipendenti).
    """
    x = np.asarray(returns, dtype=float)
    n_obs = x.size
    if n_obs < 2 * block_length:
        raise ValueError("serie troppo corta per la lunghezza di blocco scelta")
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n_obs / block_length))
    starts = rng.integers(0, n_obs, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block_length)[None, None, :]) % n_obs
    samples = x[idx.reshape(n_boot, -1)[:, :n_obs]]
    sd = samples.std(axis=1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        srs = np.where(sd > 0, samples.mean(axis=1) / sd, 0.0) * np.sqrt(periods_per_year)
    point = sharpe_per_period(x) * np.sqrt(periods_per_year)
    lo, hi = np.quantile(srs, [alpha / 2, 1 - alpha / 2])
    return BootstrapCI(
        sharpe_annual=float(point),
        ci_low=float(lo),
        ci_high=float(hi),
        p_value=float((srs <= 0).mean()),
        block_length=block_length,
        n_boot=n_boot,
    )


def validate_grid(returns: pd.DataFrame, n_blocks: int = 16) -> dict[str, Any]:
    """Tutte le misure di validazione su una matrice date x configurazioni."""
    ann = np.sqrt(252)
    n_cfg = int((returns.std() > 0).sum())
    n_eff = effective_trials(returns)
    dsr_all = deflated_sharpe(returns)
    dsr_eff = deflated_sharpe(returns, n_trials=n_eff)
    pbo = pbo_cscv(returns, n_blocks=n_blocks)
    boot = block_bootstrap_sharpe(returns[dsr_all.best].to_numpy())

    per_cfg = []
    for cid in returns.columns:
        x = returns[cid].to_numpy()
        sr = sharpe_per_period(x)
        per_cfg.append(
            {
                "config_id": cid,
                "sharpe_annual": sr * ann,
                "psr_zero": probabilistic_sharpe(
                    sr, len(x), float(stats.skew(x)), float(stats.kurtosis(x, fisher=False))
                )
                if np.isfinite(sr)
                else np.nan,
            }
        )
    configs = pd.DataFrame(per_cfg)

    metrics = {
        "n_configs": n_cfg,
        "n_effective_trials": n_eff,
        "best_config": dsr_all.best,
        "best_sharpe_annual": dsr_all.sr_annual,
        "best_psr_zero": dsr_all.psr_zero,
        "expected_max_sharpe_annual_N": dsr_all.sr_expected_max_annual,
        "dsr_N": dsr_all.dsr,
        "expected_max_sharpe_annual_Neff": dsr_eff.sr_expected_max_annual,
        "dsr_Neff": dsr_eff.dsr,
        "best_skew": dsr_all.skew,
        "best_kurtosis": dsr_all.kurtosis,
        "pbo": pbo.pbo,
        "pbo_n_splits": pbo.n_splits,
        "pbo_degradation_slope": pbo.degradation_slope,
        "pbo_prob_oos_loss": pbo.prob_oos_loss,
        "pbo_median_is_sharpe": float(np.nanmedian(pbo.is_sharpe)),
        "pbo_median_oos_sharpe": float(np.nanmedian(pbo.oos_sharpe)),
        "boot_ci_low": boot.ci_low,
        "boot_ci_high": boot.ci_high,
        "boot_p_value": boot.p_value,
        "share_configs_psr_gt_95": float((configs["psr_zero"] > 0.95).mean()),
        "share_configs_sharpe_gt_0": float((configs["sharpe_annual"] > 0).mean()),
    }
    splits = pd.DataFrame(
        {
            "split": np.arange(pbo.n_splits),
            "logit": pbo.logits,
            "is_sharpe": pbo.is_sharpe,
            "oos_sharpe": pbo.oos_sharpe,
        }
    )
    return {"metrics": metrics, "configs": configs, "splits": splits, "bootstrap": asdict(boot)}
