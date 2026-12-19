"""Walk-forward + backtest e tabella di confronto tra hedge statico e Kalman.

python scripts/run_backtest.py              # dati reali da data/prices.parquet
python scripts/run_backtest.py --synthetic  # universo sintetico, senza internet
"""

from __future__ import annotations

import argparse
import warnings

import pandas as pd

from statarb.config import StrategyParams, sector_of
from statarb.data import DEFAULT_PATH, clean_prices, load_prices
from statarb.metrics import summary
from statarb.pipeline import run_strategy
from statarb.synthetic import demo_universe


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--prices", default=str(DEFAULT_PATH))
    ap.add_argument("--cost-bps", type=float, default=StrategyParams.cost_bps)
    args = ap.parse_args()

    # statsmodels avvisa quando un test è al limite delle tabelle di MacKinnon: rumore qui.
    warnings.filterwarnings("ignore", module="statsmodels")

    if args.synthetic:
        prices, sectors = demo_universe()
    else:
        prices, sectors = clean_prices(load_prices(args.prices)), sector_of()

    params = StrategyParams(cost_bps=args.cost_bps)
    rows, periods = {}, None
    for hedge in ("static", "kalman"):
        res = run_strategy(prices, params, sectors=sectors, hedge=hedge)
        bt = res.backtest
        rows[hedge] = summary(bt.returns, bt.turnover, bt.gross_exposure)
        periods = res.periods

    pd.set_option("display.float_format", "{:.3f}".format)
    print(pd.DataFrame(rows))
    print("\nCoppie per periodo di trading (Kalman):")
    for p in periods or []:
        pairs = ", ".join(f"{y}/{x}" for y, x in p.pairs) or "-"
        print(
            f"  {p.trading_start:%Y-%m-%d}  testate {p.n_tested:4d}  "
            f"selezionate {p.n_selected:3d}  tradate: {pairs}"
        )


if __name__ == "__main__":
    main()
