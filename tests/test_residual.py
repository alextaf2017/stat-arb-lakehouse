import numpy as np
import pandas as pd
import pytest

from statarb.residual import ResidualParams, _ou_scores, day_model, run_residual_strategy
from statarb.synthetic import factor_universe


@pytest.fixture(scope="module")
def universe():
    return factor_universe(n=900, seed=4)


def test_sscore_sign():
    """Titolo salito molto rispetto ai fattori negli ultimi giorni -> s-score positivo
    (da vendere); sceso -> negativo (da comprare)."""
    rng = np.random.default_rng(0)
    eps = rng.normal(0, 0.01, (60, 3))
    eps[-5:, 0] += 0.02  # sale negli ultimi 5 giorni
    eps[-5:, 1] -= 0.02  # scende
    eps -= eps.mean(axis=0)  # come i residui OLS con intercetta
    s, kappa = _ou_scores(eps)
    assert s[0] > 0 > s[1]
    assert np.isfinite(kappa).all()


@pytest.mark.parametrize("model", ["pca", "sector"])
def test_profitable_on_mean_reverting_idio(universe, model):
    prices, sectors, _ = universe
    p = ResidualParams(model=model, n_factors=2, corr_window=252, cost_bps=0, borrow_bps_annual=0)
    res = run_residual_strategy(prices, sectors, p)
    r = res.backtest.gross_returns
    assert r.mean() / r.std() * np.sqrt(252) > 0.8
    # Controprova: stessa struttura fattoriale ma senza componenti mean-reverting.
    noise, sec2, _ = factor_universe(n=900, seed=4, n_reverting=0)
    r0 = run_residual_strategy(noise, sec2, p).backtest.gross_returns
    assert abs(r0.mean() / r0.std() * np.sqrt(252)) < 0.5


@pytest.mark.parametrize("model", ["pca", "sector"])
def test_factor_neutral(universe, model):
    prices, sectors, _ = universe
    res = run_residual_strategy(prices, sectors, ResidualParams(model=model, n_factors=2))
    mkt = prices.pct_change().mean(axis=1).loc[res.backtest.returns.index]
    invested = res.backtest.gross_exposure > 0
    corr = np.corrcoef(res.backtest.gross_returns[invested], mkt[invested])[0, 1]
    assert abs(corr) < 0.2
    gross = res.target_weights.abs().sum(axis=1)
    assert np.allclose(gross[gross > 0], 1.0)


def test_no_look_ahead(universe):
    prices, sectors, _ = universe
    cut = prices.index[600]
    shocked = prices.copy()
    shocked.loc[cut:] *= np.exp(np.random.default_rng(1).normal(0, 0.05, shocked.loc[cut:].shape))
    p = ResidualParams(model="sector", window=60)
    a = run_residual_strategy(prices, sectors, p).target_weights
    b = run_residual_strategy(shocked, sectors, p).target_weights
    before = a.index < cut
    pd.testing.assert_frame_equal(a[before], b[before])


def test_missing_data_excluded(universe):
    prices, sectors, _ = universe
    px = prices.copy()
    px.iloc[400:410, 0] = np.nan
    t = px.index.get_loc(px.index[420])
    dm = day_model(px.pct_change(fill_method=None), t, sectors, ResidualParams(model="sector"))
    assert dm is not None and px.columns[0] not in dm.tickers


def test_bad_thresholds(universe):
    prices, sectors, _ = universe
    with pytest.raises(ValueError):
        run_residual_strategy(prices, sectors, ResidualParams(entry=0.5, exit=1.0))
