"""Screening delle coppie distribuito con Spark.

Lo screening è la parte costosa: per ogni finestra di formazione (~33 su 15 anni) e ogni
coppia dello stesso settore (~175) servono Engle-Granger, Johansen e il fit OU, cioè
migliaia di test, e il doppio con due lunghezze di formazione. Sono tutti indipendenti:

    prezzi (long) ⨝ calendario delle finestre
        -> groupBy(formation_days, trading_start, sector)
        -> applyInPandas(test di tutte le coppie del settore nella finestra)

Ogni gruppo è piccolo (un settore, una finestra) e i gruppi girano in parallelo sugli
executor. Il risultato è identico a `statarb.pipeline.screen_all_windows` (verificato nei
test), che fa la stessa cosa in sequenza.
"""

from __future__ import annotations

import pandas as pd
from pyspark.sql import DataFrame, SparkSession

from statarb.cointegration import TEST_COLUMNS, test_all_pairs
from statarb.pipeline import walk_forward_windows

TESTS_SCHEMA = (
    "formation_days int, trading_start string, sector string, "
    "y string, x string, n_obs long, beta double, alpha double, eg_stat double, "
    "eg_pvalue double, johansen_trace double, johansen_crit95 double, half_life double, "
    "corr_returns double"
)


def window_calendar(
    dates: pd.DatetimeIndex, formation_days_list: list[int], trading_days: int
) -> pd.DataFrame:
    """Una riga per (giorno di formazione, finestra): serve a "esplodere" i prezzi.

    Le date viaggiano come stringhe ISO: un timestamp "naive" passato a Spark viene
    interpretato nel fuso orario della macchina e può spostarsi, rompendo le chiavi.
    """
    rows = []
    for F in formation_days_list:
        for w in walk_forward_windows(dates, F, trading_days):
            n = len(w.formation_idx)
            rows.append(
                pd.DataFrame(
                    {
                        "date": w.formation_idx.strftime("%Y-%m-%d"),
                        "formation_days": F,
                        "trading_start": w.trading_start.strftime("%Y-%m-%d"),
                        "n_days": n,
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)


def _test_group(pdf: pd.DataFrame) -> pd.DataFrame:
    """Test di tutte le coppie di un settore in una finestra (gira sugli executor)."""
    import warnings

    warnings.filterwarnings("ignore", module="statsmodels")
    F = int(pdf["formation_days"].iloc[0])
    n_days = int(pdf["n_days"].iloc[0])
    wide = pdf.pivot(index="date", columns="ticker", values="close").sort_index()
    # Come nella versione pandas: solo titoli con storia completa nella formazione.
    wide = wide.loc[:, wide.notna().sum() == n_days]
    tests = test_all_pairs(wide, sectors=None, min_obs=int(0.8 * F))
    tests.insert(0, "sector", pdf["sector"].iloc[0])
    tests.insert(0, "trading_start", str(pdf["trading_start"].iloc[0]))
    tests.insert(0, "formation_days", F)
    return tests[["formation_days", "trading_start", "sector", *TEST_COLUMNS]]


def screen_distributed(
    spark: SparkSession,
    prices: pd.DataFrame,
    sectors: dict[str, str],
    formation_days_list: list[int],
    trading_days: int,
) -> DataFrame:
    """Test di cointegrazione per tutte le finestre e lunghezze di formazione, in parallelo.

    `prices` è il DataFrame wide già pulito (lo stesso usato dai backtest), così screening
    e trading vedono esattamente gli stessi dati.
    """
    prices = prices.sort_index()
    long = prices.rename_axis("date").reset_index().melt("date", var_name="ticker")
    long = long.rename(columns={"value": "close"}).dropna(subset=["close"])
    long = long[long["ticker"].isin(list(sectors))]
    long["sector"] = long["ticker"].map(sectors)
    long["date"] = pd.DatetimeIndex(long["date"]).strftime("%Y-%m-%d")
    calendar = window_calendar(pd.DatetimeIndex(prices.index), formation_days_list, trading_days)

    px = spark.createDataFrame(long[["date", "ticker", "sector", "close"]])
    cal = spark.createDataFrame(calendar)
    return (
        px.join(cal, on="date")
        .groupBy("formation_days", "trading_start", "sector")
        .applyInPandas(_test_group, schema=TESTS_SCHEMA)
    )
