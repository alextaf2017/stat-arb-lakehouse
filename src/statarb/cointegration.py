"""Test di cointegrazione e selezione delle coppie.

Tutto lavora su LOG-prezzi: lo spread log(y) - beta*log(x) è (circa) il rendimento di una
posizione long 1 € su y e short beta € su x, quindi è direttamente tradabile.

`test_pair` è volutamente una funzione pura su due array: è l'unità di lavoro che su
Databricks viene distribuita con Spark (una riga per coppia, `applyInPandas`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen

from statarb.ou import fit_ou


@dataclass(frozen=True)
class PairTest:
    """Esito del test su una coppia (y = gamba "dipendente", x = gamba di copertura)."""

    y: str
    x: str
    n_obs: int
    beta: float  # hedge ratio OLS: log(y) = alpha + beta*log(x) + spread
    alpha: float
    eg_stat: float  # statistica ADF (Engle-Granger) sui residui
    eg_pvalue: float  # p-value MacKinnon
    johansen_trace: float  # statistica traccia per r = 0
    johansen_crit95: float  # valore critico al 95%
    half_life: float  # giorni, dal fit Ornstein-Uhlenbeck dello spread
    corr_returns: float  # correlazione dei rendimenti giornalieri

    def as_dict(self) -> dict[str, float | int | str]:
        return asdict(self)


def log_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Logaritmo dei prezzi, sempre come DataFrame (anche per il type checker)."""
    return pd.DataFrame(
        np.log(prices.to_numpy(dtype=float)), index=prices.index, columns=prices.columns
    )


def ols_hedge_ratio(log_y: np.ndarray, log_x: np.ndarray) -> tuple[float, float]:
    """Regressione OLS log(y) = alpha + beta*log(x). Restituisce (alpha, beta)."""
    X = np.column_stack([np.ones_like(log_x), log_x])
    coef, *_ = np.linalg.lstsq(X, log_y, rcond=None)
    return float(coef[0]), float(coef[1])


def test_pair(y_name: str, x_name: str, log_y: np.ndarray, log_x: np.ndarray) -> PairTest:
    """Engle-Granger + Johansen + half-life su una coppia di serie di log-prezzi allineate."""
    log_y = np.asarray(log_y, dtype=float)
    log_x = np.asarray(log_x, dtype=float)
    if log_y.shape != log_x.shape:
        raise ValueError("le due serie devono avere la stessa lunghezza")
    if np.isnan(log_y).any() or np.isnan(log_x).any():
        raise ValueError("le serie non devono contenere NaN")

    alpha, beta = ols_hedge_ratio(log_y, log_x)
    spread = log_y - alpha - beta * log_x

    # Engle-Granger con p-value MacKinnon (tiene conto che beta è stimato).
    eg_stat, eg_pvalue, _ = coint(log_y, log_x, trend="c", autolag="AIC")

    # Johansen: test di traccia per "nessuna relazione di cointegrazione" (r = 0).
    joh = coint_johansen(np.column_stack([log_y, log_x]), det_order=0, k_ar_diff=1)

    ou = fit_ou(spread)
    r_y, r_x = np.diff(log_y), np.diff(log_x)
    corr = float(np.corrcoef(r_y, r_x)[0, 1]) if r_y.std() > 0 and r_x.std() > 0 else np.nan

    return PairTest(
        y=y_name,
        x=x_name,
        n_obs=int(log_y.size),
        beta=beta,
        alpha=alpha,
        eg_stat=float(eg_stat),
        eg_pvalue=float(eg_pvalue),
        johansen_trace=float(joh.lr1[0]),
        johansen_crit95=float(joh.cvt[0, 1]),
        half_life=ou.half_life,
        corr_returns=corr,
    )


def benjamini_hochberg(pvalues: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """Maschera booleana delle ipotesi rifiutate controllando il False Discovery Rate.

    Con m coppie testate al 5% ci si aspettano ~0.05*m "coppie cointegrate" per puro caso:
    BH limita la quota attesa di falsi positivi tra quelle selezionate.
    """
    p = np.asarray(pvalues, dtype=float)
    m = p.size
    if m == 0:
        return np.zeros(0, dtype=bool)
    order = np.argsort(p)
    thresholds = alpha * np.arange(1, m + 1) / m
    below = p[order] <= thresholds
    reject = np.zeros(m, dtype=bool)
    if below.any():
        k = int(np.max(np.nonzero(below)[0]))
        reject[order[: k + 1]] = True
    return reject


def candidate_pairs(
    tickers: list[str], sectors: dict[str, str] | None = None
) -> list[tuple[str, str]]:
    """Coppie (y, x) da testare: tutte, oppure solo quelle nello stesso settore."""
    pairs = []
    for a, b in combinations(sorted(tickers), 2):
        if sectors is None or (sectors.get(a) is not None and sectors.get(a) == sectors.get(b)):
            pairs.append((a, b))
    return pairs


TEST_COLUMNS = list(PairTest.__dataclass_fields__)


def test_all_pairs(
    prices: pd.DataFrame,
    sectors: dict[str, str] | None = None,
    min_obs: int = 200,
) -> pd.DataFrame:
    """Esegue `test_pair` su tutte le coppie candidate di `prices` (wide, prezzi).

    È la parte costosa dello screening e non dipende da nessuna soglia: per questo si può
    calcolare una volta (anche in parallelo con Spark) e riusare per molte configurazioni.
    """
    log_p = log_prices(prices)
    rows = []
    for y, x in candidate_pairs(list(prices.columns), sectors):
        pair = log_p[[y, x]].dropna()
        if len(pair) < min_obs:
            continue
        rows.append(test_pair(y, x, pair[y].to_numpy(), pair[x].to_numpy()).as_dict())
    return pd.DataFrame(rows, columns=TEST_COLUMNS)


def apply_selection(
    tests: pd.DataFrame,
    fdr_alpha: float | None = 0.05,
    require_johansen: bool = True,
    min_half_life: float = 2.0,
    max_half_life: float = 60.0,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Aggiunge le colonne `fdr_reject` e `selected` ai risultati di `test_all_pairs`.

    Una coppia è selezionata se:
      * supera Engle-Granger: con `fdr_alpha` dopo la correzione Benjamini-Hochberg su TUTTE
        le coppie di `tests`; con `fdr_alpha=None` senza correzione, a p < `alpha`;
      * (se `require_johansen`) conferma con Johansen (traccia > valore critico 95%);
      * ha half-life in [min_half_life, max_half_life] e beta > 0.

    Ordina per p-value crescente.
    """
    res = tests.copy()
    if res.empty:
        return res.assign(fdr_reject=pd.Series(dtype=bool), selected=pd.Series(dtype=bool))
    p = res["eg_pvalue"].to_numpy(dtype=float)
    res["fdr_reject"] = benjamini_hochberg(p, fdr_alpha) if fdr_alpha is not None else p < alpha
    ok = res["fdr_reject"] & res["half_life"].between(min_half_life, max_half_life)
    ok &= res["beta"] > 0
    if require_johansen:
        ok &= res["johansen_trace"] > res["johansen_crit95"]
    res["selected"] = ok.astype(bool)
    return res.sort_values(["eg_pvalue", "y", "x"]).reset_index(drop=True)


def screen_pairs(
    prices: pd.DataFrame,
    sectors: dict[str, str] | None = None,
    fdr_alpha: float | None = 0.05,
    min_half_life: float = 2.0,
    max_half_life: float = 60.0,
    min_obs: int = 200,
    require_johansen: bool = True,
) -> pd.DataFrame:
    """`test_all_pairs` + `apply_selection` in un colpo solo."""
    return apply_selection(
        test_all_pairs(prices, sectors, min_obs),
        fdr_alpha=fdr_alpha,
        require_johansen=require_johansen,
        min_half_life=min_half_life,
        max_half_life=max_half_life,
    )


def select_pairs(screen: pd.DataFrame, max_pairs: int) -> list[tuple[str, str]]:
    """Le migliori `max_pairs` coppie selezionate, senza riusare lo stesso titolo due volte.

    Evitare titoli ripetuti limita la concentrazione: altrimenti un singolo titolo
    "anomalo" può comparire in molte coppie e dominare il rischio del portafoglio.
    """
    chosen: list[tuple[str, str]] = []
    used: set[str] = set()
    sel = screen[screen["selected"]]
    for y, x in zip(sel["y"].astype(str), sel["x"].astype(str), strict=True):
        if y in used or x in used:
            continue
        chosen.append((y, x))
        used.update((y, x))
        if len(chosen) >= max_pairs:
            break
    return chosen
