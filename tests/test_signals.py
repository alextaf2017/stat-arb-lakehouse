import numpy as np
import pandas as pd
import pytest

from statarb.signals import pair_weights, zscore_positions


def _z(values):
    return pd.Series(values, index=pd.RangeIndex(len(values)), dtype=float)


def test_entry_and_exit():
    z = _z([0, 1, 2.1, 1.5, 0.8, 0.4, 0, -2.2, -1, 0.1])
    pos = zscore_positions(z, entry_z=2, exit_z=0.5, stop_z=4).tolist()
    # z alto -> short spread fino a |z| <= 0.5; z basso -> long fino al cambio di segno
    assert pos == [0, 0, -1, -1, -1, 0, 0, 1, 1, 0]


def test_stop_and_cooldown():
    z = _z([2.5, 4.5, 3.0, 2.5, 1.0, 2.2])
    pos = zscore_positions(z, entry_z=2, exit_z=0.5, stop_z=4).tolist()
    # stop a 4.5, niente rientro finché |z| non torna sotto 2, poi nuova entrata a 2.2
    assert pos == [-1, 0, 0, 0, 0, -1]


def test_no_entry_beyond_stop():
    assert zscore_positions(_z([5.0, 4.2])).tolist() == [0, 0]


def test_nan_means_flat():
    assert zscore_positions(_z([2.5, np.nan, 2.5])).tolist() == [-1, 0, -1]


def test_bad_thresholds():
    with pytest.raises(ValueError):
        zscore_positions(_z([0.0]), entry_z=1, exit_z=2, stop_z=3)


def test_pair_weights_gross_exposure():
    pos = _z([1, -1, 0])
    beta = _z([1.5, 0.5, 1.0])
    w = pair_weights(pos, beta, "Y", "X")
    assert w.abs().sum(axis=1).tolist() == pytest.approx([1, 1, 0])
    assert w.loc[0, "Y"] > 0 > w.loc[0, "X"]
    assert w.loc[0, "X"] / w.loc[0, "Y"] == pytest.approx(-1.5)
