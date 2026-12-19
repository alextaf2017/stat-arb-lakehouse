import numpy as np
import pytest

from statarb.ou import fit_ou


def _simulate_ou(half_life, sd, n, seed=0):
    rng = np.random.default_rng(seed)
    b = np.exp(-np.log(2) / half_life)
    s = np.zeros(n)
    for t in range(1, n):
        s[t] = b * s[t - 1] + rng.normal(0, sd * np.sqrt(1 - b**2))
    return s


@pytest.mark.parametrize("half_life", [5.0, 20.0])
def test_recovers_half_life_and_sd(half_life):
    s = _simulate_ou(half_life, sd=0.05, n=20_000)
    fit = fit_ou(s)
    assert fit.half_life == pytest.approx(half_life, rel=0.15)
    assert fit.sigma_eq == pytest.approx(0.05, rel=0.1)
    assert fit.mu == pytest.approx(0.0, abs=0.01)


def test_random_walk_is_not_mean_reverting():
    rng = np.random.default_rng(3)
    rw = np.cumsum(rng.normal(size=5000)) + 1000  # trend forte: b stimato ~ 1
    fit = fit_ou(rw)
    assert fit.half_life > 200 or np.isinf(fit.half_life)


def test_too_short():
    with pytest.raises(ValueError):
        fit_ou(np.arange(5.0))
