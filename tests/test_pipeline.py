import numpy as np
import pandas as pd
import pytest

from statarb.config import StrategyParams
from statarb.data import from_long, to_long
from statarb.pipeline import run_strategy
from statarb.synthetic import demo_universe


@pytest.fixture(scope="module")
def universe():
    return demo_universe(n=900, n_sectors=2, noise_per_sector=2, seed=5)


@pytest.mark.parametrize("hedge", ["static", "kalman"])
def test_finds_true_pairs_and_makes_money(universe, hedge):
    prices, sectors = universe
    res = run_strategy(prices, StrategyParams(cost_bps=2), sectors=sectors, hedge=hedge)
    traded = {p for period in res.periods for p in period.pairs}
    assert traded, "nessuna coppia selezionata"
    # Solo coppie vere (A/B dello stesso settore), mai rumore.
    assert all(y.split("_")[0] == x.split("_")[0] and "N" not in y + x for y, x in traded)
    assert res.backtest.returns.sum() > 0
    # Market-neutral per costruzione: esposizione netta piccola rispetto alla lorda.
    bt = res.backtest
    invested = bt.gross_exposure > 0
    assert (bt.net_exposure[invested].abs() < bt.gross_exposure[invested]).all()


def test_positions_closed_at_end_of_each_period(universe):
    prices, sectors = universe
    params = StrategyParams()
    res = run_strategy(prices, params, sectors=sectors)
    for period in res.periods:
        n_days = len(prices.loc[period.trading_start : period.trading_end])
        if n_days == params.trading_days:  # l'ultima finestra può essere ancora in corso
            assert (res.target_weights.loc[period.trading_end] == 0).all()


def test_no_look_ahead(universe):
    """Alterare i prezzi da una certa data in poi non cambia i pesi decisi prima."""
    prices, sectors = universe
    cut = prices.index[600]
    shocked = prices.copy()
    shocked.loc[cut:] *= np.exp(np.random.default_rng(0).normal(0, 0.05, shocked.loc[cut:].shape))
    a = run_strategy(prices, sectors=sectors).target_weights
    b = run_strategy(shocked, sectors=sectors).target_weights
    before = a.index < cut
    pd.testing.assert_frame_equal(a[before], b[before])


def test_too_short_history(universe):
    prices, sectors = universe
    with pytest.raises(ValueError):
        run_strategy(prices.iloc[:100], sectors=sectors)


def test_long_wide_roundtrip(universe):
    prices, _ = universe
    p = prices.iloc[:50].copy()
    p.iloc[3, 1] = np.nan
    back = from_long(to_long(p))
    pd.testing.assert_frame_equal(back[p.columns], p, check_freq=False)
