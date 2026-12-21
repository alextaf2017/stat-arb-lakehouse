"""Gold: risultati della strategia come tabelle interrogabili (SQL, dashboard).

La strategia gira con la libreria pandas sul driver: ~65 titoli x ~4.000 giorni sono
qualche centinaio di migliaia di righe, che stanno comodamente in memoria. Lo screening
distribuito delle coppie con Spark arriva nella milestone 3.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

import pandas as pd
from pyspark.sql import SparkSession

from statarb.config import StrategyParams
from statarb.data import clean_prices, from_long
from statarb.metrics import drawdown, summary
from statarb.pipeline import HedgeMethod, StrategyResult, run_strategy

HEDGES: tuple[HedgeMethod, ...] = ("static", "kalman")


def load_prices(spark: SparkSession, silver_table: str) -> pd.DataFrame:
    long = spark.table(silver_table).select("date", "ticker", "close").toPandas()
    long["date"] = pd.to_datetime(long["date"])
    return from_long(long)


def daily_frame(res: StrategyResult, hedge: str) -> pd.DataFrame:
    bt = res.backtest
    out = pd.DataFrame(
        {
            "returns": bt.returns,
            "gross_returns": bt.gross_returns,
            "costs": bt.costs,
            "turnover": bt.turnover,
            "gross_exposure": bt.gross_exposure,
            "net_exposure": bt.net_exposure,
            "equity": bt.equity,
            "drawdown": drawdown(bt.returns),
            "n_open_pairs": (res.pair_positions != 0).sum(axis=1)
            if not res.pair_positions.empty
            else 0,
        }
    )
    return out.rename_axis("date").reset_index().assign(hedge=hedge)


def summary_frame(res: StrategyResult, hedge: str) -> pd.DataFrame:
    bt = res.backtest
    s = summary(bt.returns, bt.turnover, bt.gross_exposure)
    return pd.DataFrame({"hedge": hedge, "metric": s.index, "value": s.to_numpy(dtype=float)})


def selection_frame(res: StrategyResult) -> pd.DataFrame:
    rows = [
        {
            "formation_start": p.formation_start,
            "trading_start": p.trading_start,
            "trading_end": p.trading_end,
            "rank": i + 1,
            "y": y,
            "x": x,
            "n_tested": p.n_tested,
            "n_selected": p.n_selected,
        }
        for p in res.periods
        for i, (y, x) in enumerate(p.pairs)
    ]
    cols = ["formation_start", "trading_start", "trading_end", "rank", "y", "x"]
    return pd.DataFrame(rows, columns=cols + ["n_tested", "n_selected"])


def positions_frame(res: StrategyResult, hedge: str) -> pd.DataFrame:
    if res.pair_positions.empty:
        return pd.DataFrame(columns=["date", "pair", "position", "hedge"])
    long = res.pair_positions.rename_axis("date").reset_index().melt("date", var_name="pair")
    long = long.rename(columns={"value": "position"})
    return long[long["position"] != 0].assign(hedge=hedge)


def build(
    spark: SparkSession,
    silver_table: str,
    gold_prefix: str,
    sectors: dict[str, str],
    params: StrategyParams | None = None,
) -> dict[str, object]:
    """Esegue la strategia (hedge statico e Kalman) e scrive le tabelle gold.

    `gold_prefix` è "<catalog>.<schema>.gold": le tabelle diventano gold_strategy_daily, ecc.
    """
    params = params or StrategyParams()
    prices = clean_prices(load_prices(spark, silver_table))
    sectors = {t: s for t, s in sectors.items() if t in prices.columns}

    results = {h: run_strategy(prices, params, sectors=sectors, hedge=h) for h in HEDGES}

    run_id = uuid.uuid4().hex[:12]
    run_ts = datetime.now(UTC).replace(tzinfo=None)
    tables = {
        "strategy_daily": pd.concat([daily_frame(r, h) for h, r in results.items()]),
        "strategy_summary": pd.concat([summary_frame(r, h) for h, r in results.items()]),
        # Screening e selezione non dipendono dall'hedge: si salvano una volta sola.
        "pair_screen": results["static"].screens,
        "pair_selection": selection_frame(results["static"]),
        "pair_positions": pd.concat([positions_frame(r, h) for h, r in results.items()]),
    }
    for name, pdf in tables.items():
        write_pandas(spark, pdf.assign(run_id=run_id, run_ts=run_ts), f"{gold_prefix}_{name}")

    return {
        "run_id": run_id,
        "n_tickers": prices.shape[1],
        "first_date": str(prices.index[0].date()),
        "last_date": str(prices.index[-1].date()),
        **{f"sharpe_{h}": float(summary(r.backtest.returns)["Sharpe"]) for h, r in results.items()},
    }


DATE_COLUMNS = {"date", "formation_start", "trading_start", "trading_end", "as_of_date"}


def write_pandas(
    spark: SparkSession, pdf: pd.DataFrame, table: str, mode: str = "overwrite"
) -> None:
    """Scrive un DataFrame pandas come tabella (Delta su Databricks): overwrite o append."""
    pdf = pdf.reset_index(drop=True).copy()
    if pdf.empty:
        # Senza righe Spark non può dedurre lo schema: si lascia la tabella com'era.
        print(f"{table}: nessuna riga, tabella non aggiornata")
        return
    types = pd.api.types
    for col in pdf.columns:
        s = pdf[col]
        if col in DATE_COLUMNS:
            # datetime.date -> DateType direttamente, senza passare da timestamp e fusi orari
            pdf[col] = pd.to_datetime(s).dt.date
        elif types.is_datetime64_any_dtype(s):
            pdf[col] = pd.to_datetime(s).astype("datetime64[ns]")
        elif types.is_bool_dtype(s):
            pdf[col] = s.astype(bool)
        elif types.is_integer_dtype(s):
            pdf[col] = s.astype("int64")
        elif types.is_float_dtype(s):
            pdf[col] = s.astype("float64")
        else:  # stringhe (anche lo StringDtype di pandas 3) e oggetti
            pdf[col] = s.astype(object).where(s.notna(), None)
    df = spark.createDataFrame(pdf)
    writer = df.write.mode(mode)
    if mode == "overwrite":
        writer = writer.option("overwriteSchema", "true")
    writer.saveAsTable(table)
