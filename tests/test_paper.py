import numpy as np
import pandas as pd
import pytest

from statarb.paper import LIVE_PARAMS, compute_signal, paper_pnl
from statarb.pipeline import run_strategy
from statarb.synthetic import demo_universe


@pytest.fixture(scope="module")
def universe():
    return demo_universe(n=800, n_sectors=2, noise_per_sector=1, seed=21)


def test_signal_equals_full_history_decision(universe):
    """La decisione presa "oggi" con i dati fino a oggi è identica a quella del backtest
    sull'intera storia: niente look-ahead, e la finestra in corso non viene chiusa."""
    prices, sectors = universe
    full = run_strategy(prices, LIVE_PARAMS, sectors=sectors, hedge="static")
    gross = full.target_weights.abs().sum(axis=1)
    open_days = gross[gross > 0].index
    # Un giorno con posizioni aperte che NON sia l'ultimo della sua finestra.
    ends = {p.trading_end for p in full.periods}
    day = next(d for d in open_days[::-1] if d not in ends)
    sig = compute_signal(prices.loc[:day], sectors)
    assert sig.as_of == day
    expected = full.target_weights.loc[day]
    expected = expected[expected.abs() > 1e-12]
    pd.testing.assert_series_equal(
        sig.weights.sort_index(), expected.sort_index(), check_names=False
    )
    assert len(sig.pairs) >= 1 and set(sig.pairs["side"]) <= {"long spread", "short spread"}
    assert np.isfinite(sig.pairs["z"]).all()


def test_paper_pnl_uses_only_logged_signals():
    idx = pd.bdate_range("2027-01-04", periods=6)
    prices = pd.DataFrame({"A": [100, 100, 110, 121, 121, 121.0]}, index=idx)
    log = pd.DataFrame({"as_of_date": idx[:2]})  # registrati solo i primi due giorni
    signals = pd.DataFrame({"as_of_date": [idx[0]], "ticker": ["A"], "target_weight": [1.0]})
    bt = paper_pnl(prices, log, signals)
    assert bt is not None
    # Deciso il giorno 0, eseguito alla chiusura del giorno 1 -> primo rendimento il giorno 2.
    # Il giorno 1 è registrato senza pesi: target 0 => si chiude, eseguito alla chiusura del 2.
    assert bt.gross_returns.tolist() == pytest.approx([0, 0, 0.10, 0, 0, 0])


def test_paper_pnl_holds_when_a_day_is_missing():
    idx = pd.bdate_range("2027-01-04", periods=5)
    prices = pd.DataFrame({"A": [100, 100, 110, 121, 133.1]}, index=idx)
    log = pd.DataFrame({"as_of_date": [idx[0]]})  # poi il job non è più partito
    signals = pd.DataFrame({"as_of_date": [idx[0]], "ticker": ["A"], "target_weight": [0.5]})
    bt = paper_pnl(prices, log, signals)
    assert bt is not None
    assert bt.gross_returns.tolist() == pytest.approx([0, 0, 0.05, 0.05, 0.05])


def test_paper_pnl_empty():
    idx = pd.bdate_range("2027-01-04", periods=3)
    prices = pd.DataFrame({"A": [1.0, 2.0, 3.0]}, index=idx)
    assert paper_pnl(prices, pd.DataFrame(), pd.DataFrame()) is None
    bt = paper_pnl(prices, pd.DataFrame({"as_of_date": idx}), pd.DataFrame())
    assert bt is not None and (bt.returns == 0).all()
