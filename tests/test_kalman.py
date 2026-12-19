import numpy as np
import pandas as pd
import pytest

from statarb.kalman import kalman_hedge


def test_beta_converges(coint_pair):
    y, x, _ = coint_pair
    kf = kalman_hedge(np.log(y), np.log(x), q_beta=1e-6)
    assert kf["beta"].iloc[-250:].mean() == pytest.approx(1.2, abs=0.1)


def test_tracks_time_varying_beta():
    rng = np.random.default_rng(0)
    n = 2000
    x = pd.Series(np.cumsum(rng.normal(0, 0.01, n)))
    beta = np.linspace(0.5, 1.5, n)
    y = beta * x + rng.normal(0, 0.002, n)
    kf = kalman_hedge(y, x, q_beta=1e-4)
    assert kf["beta"].iloc[-1] == pytest.approx(1.5, abs=0.15)
    assert kf["beta"].iloc[n // 2] == pytest.approx(1.0, abs=0.15)


def test_spread_matches_true_spread(coint_pair):
    y, x, s = coint_pair
    kf = kalman_hedge(np.log(y), np.log(x), q_beta=1e-7)
    corr = np.corrcoef(kf["spread"].iloc[100:], s.iloc[100:])[0, 1]
    assert corr > 0.8


def test_no_look_ahead(coint_pair):
    """Cambiare i dati dopo il giorno t non cambia nulla fino a t."""
    y, x, _ = coint_pair
    ly, lx = np.log(y), np.log(x)
    base = kalman_hedge(ly, lx, init_state=(0.3, 1.2), obs_var=1e-3)
    ly2 = ly.copy()
    ly2.iloc[600:] += 0.5
    shocked = kalman_hedge(ly2, lx, init_state=(0.3, 1.2), obs_var=1e-3)
    pd.testing.assert_frame_equal(base.iloc[:600], shocked.iloc[:600])
    assert not np.allclose(base["z"].iloc[600], shocked["z"].iloc[600])


def test_rejects_nan_and_bad_q(coint_pair):
    y, x, _ = coint_pair
    with pytest.raises(ValueError):
        kalman_hedge(np.log(y), np.log(x), q_beta=-1)
    y2 = y.copy()
    y2.iloc[3] = np.nan
    with pytest.raises(ValueError):
        kalman_hedge(np.log(y2), np.log(x))
