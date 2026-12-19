import numpy as np
import pandas as pd
import pytest

from statarb.backtest import run_backtest
from statarb.metrics import cagr, max_drawdown, sharpe, summary


@pytest.fixture
def prices():
    idx = pd.bdate_range("2020-01-01", periods=6)
    return pd.DataFrame(
        {"A": [100, 110, 121, 121, 121, 121], "B": [100, 100, 100, 90, 90, 90]},
        index=idx,
        dtype=float,
    )


def test_execution_lag(prices):
    # Decisione a fine giorno 0: long A. Con lag 1 si esegue a fine giorno 1, quindi si
    # guadagna solo il rendimento del giorno 2 (+10%), non quello del giorno 1.
    w = pd.DataFrame(0.0, index=prices.index, columns=["A", "B"])
    w.iloc[0, 0] = 1.0
    w.iloc[1:, 0] = 0.0
    w.iloc[1, 0] = 1.0  # tenuta anche a fine giorno 1, poi chiusa
    bt = run_backtest(prices, w, cost_bps=0, borrow_bps_annual=0, execution_lag=1)
    assert bt.gross_returns.tolist() == pytest.approx([0, 0, 0.10, 0, 0, 0])

    bt0 = run_backtest(prices, w, cost_bps=0, borrow_bps_annual=0, execution_lag=0)
    assert bt0.gross_returns.tolist() == pytest.approx([0, 0.10, 0.10, 0, 0, 0])


def test_short_and_costs(prices):
    w = pd.DataFrame(0.0, index=prices.index, columns=["A", "B"])
    w.loc[:, "B"] = -0.5  # short B tutto il periodo
    bt = run_backtest(prices, w, cost_bps=10, borrow_bps_annual=252, execution_lag=0)
    # Giorno 3: B -10% => short 0.5 guadagna +5%
    assert bt.gross_returns.iloc[3] == pytest.approx(0.05)
    # Ingresso al giorno 1: turnover 0.5 => 5 bps; prestito 0.5 * 252bps/252 = 0.5 bps al giorno
    assert bt.costs.iloc[1] == pytest.approx(0.5 * 10 / 1e4 + 0.5 * 1 / 1e4)
    assert bt.costs.iloc[2] == pytest.approx(0.5 * 1 / 1e4)
    assert (bt.returns <= bt.gross_returns + 1e-15).all()


def test_flat_is_zero(prices):
    w = pd.DataFrame(0.0, index=prices.index, columns=["A", "B"])
    bt = run_backtest(prices, w)
    assert (bt.returns == 0).all()


def test_validation(prices):
    w = pd.DataFrame(0.0, index=prices.index, columns=["A", "Z"])
    with pytest.raises(ValueError):
        run_backtest(prices, w)
    with pytest.raises(ValueError):
        run_backtest(prices, w[["A"]], execution_lag=-1)


def test_metrics():
    r = pd.Series([0.01] * 252)
    assert cagr(r) == pytest.approx(1.01**252 - 1)
    assert np.isnan(sharpe(r))  # volatilità nulla
    r2 = pd.Series([0.1, -0.5, 0.2])
    assert max_drawdown(r2) == pytest.approx(-0.5)
    s = summary(r2, turnover=pd.Series([0.1, 0, 0]), exposure=pd.Series([1, 0, 1]))
    assert s["Tempo investito"] == pytest.approx(2 / 3)
