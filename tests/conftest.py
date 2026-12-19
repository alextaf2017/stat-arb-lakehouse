import warnings

import pytest

from statarb.synthetic import cointegrated_pair


@pytest.fixture(autouse=True)
def _quiet_statsmodels():
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", module="statsmodels")
        yield


@pytest.fixture
def coint_pair():
    """Coppia cointegrata: beta = 1.2, half-life = 10 giorni, 1000 osservazioni."""
    return cointegrated_pair(n=1000, beta=1.2, alpha=0.3, half_life=10.0, seed=1)
