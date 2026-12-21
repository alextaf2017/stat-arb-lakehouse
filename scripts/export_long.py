"""Converte data/prices.parquet (wide) nel formato long caricato nel Volume Databricks.

    python scripts/export_long.py --out dist_data/prices_2026-12-21.parquet

Il formato long (date, ticker, close) evita colonne con il punto nel nome (es. "BNP.PA"),
scomode in Spark, e permette di accodare file nuovi senza cambiare schema.
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

from statarb.data import DEFAULT_PATH, load_prices, to_long


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prices", default=str(DEFAULT_PATH))
    ap.add_argument("--out", default=f"dist_data/prices_{date.today():%Y-%m-%d}.parquet")
    args = ap.parse_args()

    long = to_long(load_prices(args.prices))
    long["date"] = long["date"].dt.date
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    long.to_parquet(out, index=False)
    print(f"{len(long)} righe, {long['ticker'].nunique()} titoli -> {out}")


if __name__ == "__main__":
    main()
