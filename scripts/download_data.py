"""Scarica i prezzi dell'universo in data/prices.parquet.

python scripts/download_data.py [--start 2010-01-01] [--out data/prices.parquet]
"""

from __future__ import annotations

import argparse

from statarb.config import universe_tickers
from statarb.data import DEFAULT_PATH, download_prices, save_prices


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", default="2010-01-01")
    ap.add_argument("--out", default=str(DEFAULT_PATH))
    args = ap.parse_args()

    tickers = universe_tickers()
    prices = download_prices(tickers, start=args.start)
    missing = sorted(set(tickers) - set(prices.columns))
    path = save_prices(prices, args.out)
    print(
        f"{prices.shape[1]} titoli, {len(prices)} giorni "
        f"({prices.index[0]:%Y-%m-%d} -> {prices.index[-1]:%Y-%m-%d}) salvati in {path}"
    )
    if missing:
        print(f"Attenzione, nessun dato per: {', '.join(missing)}")


if __name__ == "__main__":
    main()
