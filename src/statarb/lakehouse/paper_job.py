"""Task giornaliero di paper trading.

Tabelle:
  gold_paper_log        append-only: una riga per giorno di decisione (con ora di generazione)
  gold_paper_signals    append-only: pesi target != 0 decisi in ogni giorno
  gold_paper_positions  coppie aperte all'ultima decisione (sovrascritta)
  gold_paper_pnl        P&L dai soli segnali registrati (ricalcolata ogni giorno)
  gold_paper_backtest   storico della stessa configurazione, per confronto (sovrascritta)
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from typing import Any

import pandas as pd
from pyspark.sql import SparkSession

from statarb.data import clean_prices
from statarb.lakehouse.gold import load_prices, write_pandas
from statarb.metrics import drawdown
from statarb.paper import LIVE_CONFIG_ID, LIVE_HEDGE, LIVE_PARAMS, PAPER_START, compute_signal
from statarb.paper import paper_pnl as compute_pnl


def _read(spark: SparkSession, table: str) -> pd.DataFrame:
    if not spark.catalog.tableExists(table):
        return pd.DataFrame()
    return spark.table(table).toPandas()


def run_paper(
    spark: SparkSession,
    silver_table: str,
    prefix: str,
    sectors: dict[str, str],
    paper_start: date = PAPER_START,
) -> dict[str, Any]:
    prices = clean_prices(load_prices(spark, silver_table))
    sectors = {t: s for t, s in sectors.items() if t in prices.columns}
    sig = compute_signal(prices, sectors)
    now = datetime.now(UTC).replace(tzinfo=None)
    as_of = sig.as_of.date()

    log_t, sig_t = f"{prefix}_paper_log", f"{prefix}_paper_signals"
    log = _read(spark, log_t)
    already = not log.empty and as_of in set(pd.to_datetime(log["as_of_date"]).dt.date)
    logged = False
    if as_of >= paper_start and not already:
        # Prima i segnali, poi il log: se il job cade a metà, il giorno non risulta
        # registrato e al run successivo viene scritto (i segnali sono deterministici).
        if not sig.weights.empty:
            rows = pd.DataFrame(
                {
                    "as_of_date": as_of,
                    "ticker": sig.weights.index.astype(str),
                    "target_weight": sig.weights.to_numpy(dtype=float),
                    "config_id": LIVE_CONFIG_ID,
                    "generated_at": now,
                }
            )
            write_pandas(spark, rows, sig_t, mode="append")
        entry = pd.DataFrame(
            [
                {
                    "as_of_date": as_of,
                    "generated_at": now,
                    "config_id": LIVE_CONFIG_ID,
                    "n_open_pairs": len(sig.pairs),
                    "gross_exposure": float(sig.weights.abs().sum()),
                    "pairs": json.dumps(sig.pairs["pair"].tolist()),
                }
            ]
        )
        write_pandas(spark, entry, log_t, mode="append")
        logged = True
        log = _read(spark, log_t)

    pos = sig.pairs.assign(as_of_date=as_of, config_id=LIVE_CONFIG_ID, generated_at=now)
    if pos.empty:  # tabella comunque presente, con una riga "nessuna posizione"
        pos = pd.DataFrame(
            [
                {
                    "pair": "(nessuna)",
                    "side": "flat",
                    "position": 0.0,
                    "z": float("nan"),
                    "weight_y": 0.0,
                    "weight_x": 0.0,
                    "as_of_date": as_of,
                    "config_id": LIVE_CONFIG_ID,
                    "generated_at": now,
                }
            ]
        )
    write_pandas(spark, pos, f"{prefix}_paper_positions")

    pnl = compute_pnl(prices, log, _read(spark, sig_t), LIVE_PARAMS)
    n_days = 0
    if pnl is not None:
        out = pd.DataFrame(
            {
                "date": pnl.returns.index,
                "returns": pnl.returns.to_numpy(),
                "gross_returns": pnl.gross_returns.to_numpy(),
                "costs": pnl.costs.to_numpy(),
                "equity": pnl.equity.to_numpy(),
                "drawdown": drawdown(pnl.returns).to_numpy(),
                "gross_exposure": pnl.gross_exposure.reindex(pnl.returns.index)
                .fillna(0.0)
                .to_numpy(),
            }
        )
        write_pandas(spark, out.assign(config_id=LIVE_CONFIG_ID), f"{prefix}_paper_pnl")
        n_days = len(out)

    bt = sig.result.backtest
    hist = pd.DataFrame(
        {
            "date": bt.returns.index,
            "returns": bt.returns.to_numpy(),
            "equity": bt.equity.to_numpy(),
            "drawdown": drawdown(bt.returns).to_numpy(),
            "n_open_pairs": (sig.result.pair_positions != 0)
            .sum(axis=1)
            .reindex(bt.returns.index)
            .fillna(0)
            .astype("int64")
            .to_numpy()
            if not sig.result.pair_positions.empty
            else 0,
        }
    )
    write_pandas(
        spark, hist.assign(config_id=LIVE_CONFIG_ID, hedge=LIVE_HEDGE), f"{prefix}_paper_backtest"
    )

    return {
        "as_of": str(as_of),
        "logged_today": logged,
        "already_logged": already,
        "open_pairs": sig.pairs["pair"].tolist(),
        "gross_exposure": float(sig.weights.abs().sum()),
        "paper_days": n_days,
    }
