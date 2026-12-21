import numpy as np
import pandas as pd
import pytest
from scipy import stats

from statarb.validation import (
    block_bootstrap_sharpe,
    deflated_sharpe,
    effective_trials,
    expected_max_sharpe,
    pbo_cscv,
    probabilistic_sharpe,
)


def _noise(T=2000, n=50, seed=0, sd=0.01):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(0, sd, (T, n)), columns=[f"c{i}" for i in range(n)])


def test_psr_basic():
    # Sharpe stimato = benchmark -> 50%
    assert probabilistic_sharpe(0.05, 1000, sr_benchmark=0.05) == pytest.approx(0.5)
    # Caso normale: z = SR * sqrt(T-1) / sqrt(1 + SR^2/2)
    sr, T = 0.05, 1000
    z = sr * np.sqrt(T - 1) / np.sqrt(1 + sr**2 / 2)
    assert probabilistic_sharpe(sr, T) == pytest.approx(stats.norm.cdf(z))
    # Asimmetria negativa e code grasse riducono la fiducia
    assert probabilistic_sharpe(sr, T, skew=-1, kurtosis=8) < probabilistic_sharpe(sr, T)


def test_expected_max_sharpe_matches_simulation():
    rng = np.random.default_rng(1)
    N, sd = 100, 0.02
    sims = rng.normal(0, sd, (20000, N)).max(axis=1).mean()
    assert expected_max_sharpe(N, sd**2) == pytest.approx(sims, rel=0.05)
    assert expected_max_sharpe(1, sd**2) == 0.0


def test_effective_trials():
    r = _noise(n=20)
    assert effective_trials(r) == pytest.approx(20, rel=0.05)  # indipendenti
    same = pd.concat([r["c0"]] * 10, axis=1, keys=range(10))
    assert effective_trials(same) == pytest.approx(1.0)  # tutte uguali


def test_dsr_on_pure_noise_is_not_significant():
    r = _noise(T=3000, n=100, seed=2)
    d = deflated_sharpe(r)
    # La migliore di 100 strategie nulle sembra buona senza correzione...
    assert d.sr_annual > 0.4
    # ...ma non supera il massimo atteso per caso.
    assert d.dsr < 0.9
    assert d.sr_expected_max > 0


def test_dsr_detects_real_edge():
    r = _noise(T=3000, n=100, seed=3)
    r["edge"] = np.random.default_rng(4).normal(0.0015, 0.01, 3000)  # Sharpe ~2.4
    d = deflated_sharpe(r)
    assert d.best == "edge"
    assert d.dsr > 0.95


def test_pbo_noise_about_half():
    res = pbo_cscv(_noise(T=1600, n=30, seed=5), n_blocks=10)
    assert res.n_splits == 252
    assert 0.25 < res.pbo < 0.75


def test_pbo_low_with_real_edge():
    r = _noise(T=1600, n=30, seed=6)
    r["edge"] = np.random.default_rng(7).normal(0.002, 0.01, 1600)
    res = pbo_cscv(r, n_blocks=10)
    assert res.pbo < 0.1
    assert res.prob_oos_loss < 0.1


def test_pbo_validation():
    with pytest.raises(ValueError):
        pbo_cscv(_noise(n=3), n_blocks=7)


def test_block_bootstrap():
    x = np.random.default_rng(8).normal(0.001, 0.01, 4000)  # Sharpe annuo vero ~1.59
    ci = block_bootstrap_sharpe(x, n_boot=1000)
    assert ci.ci_low < 0.001 / 0.01 * np.sqrt(252) < ci.ci_high
    assert ci.p_value < 0.05
    zero = block_bootstrap_sharpe(np.random.default_rng(9).normal(0, 0.01, 4000), n_boot=1000)
    assert zero.ci_low < 0 < zero.ci_high
