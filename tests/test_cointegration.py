import numpy as np
import pytest

from statarb.cointegration import (
    benjamini_hochberg,
    candidate_pairs,
    screen_pairs,
    select_pairs,
)
from statarb.cointegration import (
    test_pair as run_pair_test,  # alias: pytest raccoglierebbe "test_pair" come test
)
from statarb.synthetic import random_walks


def test_detects_cointegrated_pair(coint_pair):
    y, x, _ = coint_pair
    res = run_pair_test("Y", "X", np.log(y.to_numpy()), np.log(x.to_numpy()))
    assert res.eg_pvalue < 0.01
    assert res.johansen_trace > res.johansen_crit95
    assert res.beta == pytest.approx(1.2, abs=0.05)
    assert res.half_life == pytest.approx(10, rel=0.3)


def test_independent_random_walks_rarely_cointegrated():
    rejections = 0
    for seed in range(40):
        rw = np.log(random_walks(n=500, k=2, seed=seed))
        res = run_pair_test("A", "B", rw["RW0"].to_numpy(), rw["RW1"].to_numpy())
        rejections += res.eg_pvalue < 0.05
    # Al 5% ci si aspettano ~2 rifiuti su 40; tolleranza larga per non avere test fragili.
    assert rejections <= 6


def test_benjamini_hochberg():
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216])
    # Esempio classico: a FDR 5% si rifiutano solo le prime due.
    assert benjamini_hochberg(p, 0.05).tolist() == [True, True] + [False] * 8
    assert benjamini_hochberg(np.array([]), 0.05).size == 0
    # L'ordine di input non conta.
    perm = np.random.default_rng(0).permutation(p.size)
    assert benjamini_hochberg(p[perm], 0.05).sum() == 2


def test_candidate_pairs_within_sector():
    sectors = {"A": "s1", "B": "s1", "C": "s2", "D": "s2", "E": "s3"}
    assert candidate_pairs(list(sectors), sectors) == [("A", "B"), ("C", "D")]
    assert len(candidate_pairs(list(sectors))) == 10


def test_screen_and_select(coint_pair):
    y, x, _ = coint_pair
    noise = random_walks(n=1000, k=3, seed=7)
    noise.index = y.index
    prices = noise.assign(Y=y, X=x)
    screen = screen_pairs(prices)
    assert len(screen) == 10
    top = screen.iloc[0]
    assert {top.y, top.x} == {"X", "Y"} and top.selected
    assert set(select_pairs(screen, max_pairs=5)[0]) == {"X", "Y"}


def test_select_pairs_does_not_reuse_tickers():
    import pandas as pd

    screen = pd.DataFrame(
        {"y": ["A", "A", "C"], "x": ["B", "C", "D"], "selected": [True, True, True]}
    )
    assert select_pairs(screen, max_pairs=3) == [("A", "B"), ("C", "D")]
