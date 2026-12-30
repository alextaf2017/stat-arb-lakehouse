"""Report dei risultati (milestone 6): rifà tutta l'analisi in locale, senza Databricks.

    python scripts/make_report.py [--prices data/prices.parquet] [--out docs/results]

Produce in `docs/results/`:
  results.json   tutti i numeri citati nel README
  RESULTS.md     tabelle generate automaticamente
  *.png          i grafici

Stesso codice del job Databricks (screening, griglia, validazione), eseguito con pandas
e multiprocessing: lo gira la GitHub Action "Report" senza consumare la quota di
Databricks Free Edition.
"""

from __future__ import annotations

import argparse
import json
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from statarb.config import StrategyParams, sector_of  # noqa: E402
from statarb.data import DEFAULT_PATH, clean_prices, load_prices  # noqa: E402
from statarb.grid import GRID, config_metrics, make_configs, run_config  # noqa: E402
from statarb.metrics import summary  # noqa: E402
from statarb.paper import LIVE_HEDGE, LIVE_PARAMS  # noqa: E402
from statarb.pipeline import run_from_screens, screen_all_windows  # noqa: E402
from statarb.residual import ResidualParams  # noqa: E402
from statarb.residual_grid import (  # noqa: E402
    make_residual_configs,
    run_residual_config,
)
from statarb.synthetic import demo_universe  # noqa: E402
from statarb.validation import validate_grid  # noqa: E402

# Palette di riferimento (skill dataviz), modalità chiara: primi tre slot categoriali,
# validati anche "all pairs" (scatter). Testi e griglia in inchiostri neutri.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID_INK = "#191919", "#666666", "#e5e5e5"

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "font.size": 10,
        "axes.edgecolor": GRID_INK,
        "axes.labelcolor": INK2,
        "axes.titlecolor": INK,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID_INK,
        "grid.linewidth": 0.8,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "legend.frameon": False,
    }
)

# Stato condiviso con i processi figli (fork): evita di serializzare i dati per ogni task.
_PRICES: pd.DataFrame | None = None
_SCREENS: dict[int, pd.DataFrame] = {}
_SECTORS: dict[str, str] = {}
_BASE = StrategyParams()


def _screen(F: int) -> tuple[int, pd.DataFrame]:
    warnings.filterwarnings("ignore")
    assert _PRICES is not None
    return F, screen_all_windows(_PRICES, _SECTORS, F, _BASE.trading_days)


def _run(cfg: dict[str, Any]) -> pd.DataFrame:
    warnings.filterwarnings("ignore")
    assert _PRICES is not None
    return run_config(_PRICES, _SCREENS[int(cfg["formation_days"])], cfg, _BASE)


def _run_res(cfg: dict[str, Any]) -> pd.DataFrame:
    warnings.filterwarnings("ignore")
    assert _PRICES is not None
    return run_residual_config(_PRICES, _SECTORS, cfg, ResidualParams())


def _fmt(x: float, nd: int = 2) -> str:
    return "–" if x is None or not np.isfinite(x) else f"{x:.{nd}f}".replace(".", ",")


def main() -> None:
    global _PRICES
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prices", default=str(DEFAULT_PATH))
    ap.add_argument("--out", default="docs/results")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--synthetic", action="store_true", help="prova su dati sintetici")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore")

    if args.synthetic:
        prices, sectors = demo_universe(n=1600, n_sectors=4, noise_per_sector=3)
    else:
        prices = clean_prices(load_prices(args.prices))
        sectors = {t: s for t, s in sector_of().items() if t in prices.columns}
    _SECTORS.update(sectors)
    _PRICES = prices = prices[list(sectors)]
    formations = sorted({int(f) for f in GRID["formation_days"]})

    # 1. Screening (una volta per lunghezza di formazione) e griglia, in parallelo.
    with ProcessPoolExecutor(args.workers) as ex:
        _SCREENS.update(dict(ex.map(_screen, formations)))
    configs = make_configs()
    with ProcessPoolExecutor(args.workers) as ex:
        daily = pd.concat(list(ex.map(_run, configs.to_dict("records"), chunksize=4)))
    daily["date"] = pd.to_datetime(daily["date"])
    metrics = daily.groupby("config_id").apply(config_metrics, include_groups=False)
    results = configs.set_index("config_id").join(metrics).reset_index()
    returns = daily.pivot(index="date", columns="config_id", values="returns").fillna(0.0)

    # 2. Validazione.
    val = validate_grid(returns)
    vm = val["metrics"]

    # 2b. Strategia sui residui: griglia, validazione propria e validazione su TUTTI i
    #     tentativi del progetto (coppie + residui), perché sono stati provati tutti.
    rconfigs = make_residual_configs()
    with ProcessPoolExecutor(args.workers) as ex:
        rdaily = pd.concat(list(ex.map(_run_res, rconfigs.to_dict("records"))))
    rdaily["date"] = pd.to_datetime(rdaily["date"])
    rmetrics = rdaily.groupby("config_id").apply(config_metrics, include_groups=False)
    rresults = rconfigs.set_index("config_id").join(rmetrics).reset_index()
    rreturns = rdaily.pivot(index="date", columns="config_id", values="returns").fillna(0.0)
    rval = validate_grid(rreturns)
    all_returns = pd.concat([returns, rreturns], axis=1).fillna(0.0)
    aval = validate_grid(all_returns)
    central_id = "resid-factors=pca3-window=60-entry=1.25-kappa_filter=True"
    central = rdaily[rdaily["config_id"] == central_id].set_index("date")

    # 3. Strategie di riferimento: baseline M2 (statico e Kalman) e configurazione live.
    s252 = _SCREENS[252]
    base_static = run_from_screens(prices, s252, StrategyParams(), "static")
    base_kalman = run_from_screens(prices, s252, StrategyParams(), "kalman")
    live = run_from_screens(prices, s252, LIVE_PARAMS, LIVE_HEDGE)
    refs = {
        "M2 baseline, statico": base_static,
        "M2 baseline, Kalman": base_kalman,
        "Config. live (pre-registrata)": live,
    }
    ref_summary = {
        k: {
            **summary(r.backtest.returns, r.backtest.turnover, r.backtest.gross_exposure).to_dict(),
            "Sharpe lordo": float(summary(r.backtest.gross_returns)["Sharpe"]),
            "Coppie-periodo": sum(len(p.pairs) for p in r.periods),
            "Periodi con coppie": sum(1 for p in r.periods if p.pairs),
            "Periodi": len(r.periods),
        }
        for k, r in refs.items()
    }

    # Contributo dei giorni migliori alla configurazione live.
    lr = live.backtest.returns
    total = float(np.log1p(lr).sum())
    top10 = float(np.log1p(lr.nlargest(10)).sum())

    families = (
        results.assign(
            fdr=results["fdr_alpha"].map(lambda v: "nessuna" if pd.isna(v) else f"{v:g}")
        )
        .groupby(["formation_days", "fdr", "require_johansen"])
        .agg(
            sharpe=("sharpe", "mean"),
            sharpe_gross=("sharpe_gross", "mean"),
            pair_periods=("n_pair_periods", "mean"),
            n=("sharpe", "size"),
        )
        .reset_index()
        .sort_values("sharpe", ascending=False)
    )

    # 4. Grafici.
    _fig_equity(refs, out / "equity.png")
    _fig_sharpe_dist(results, vm, out / "sharpe_distribution.png")
    _fig_families(families, out / "families.png")
    _fig_pbo(val["splits"], vm, out / "pbo_is_oos.png")
    _fig_pairs(refs, out / "pairs_per_period.png")
    _fig_residual_configs(rresults, out / "residual_configs.png")
    _fig_residual_equity(central, live, out / "residual_equity.png")

    # 5. Numeri e tabelle.
    payload = {
        "generated": str(date.today()),
        "data": {
            "first_date": str(prices.index[0].date()),
            "last_date": str(prices.index[-1].date()),
            "n_tickers": int(prices.shape[1]),
            "n_days": int(len(prices)),
        },
        "grid": {
            "n_configs": len(results),
            "median_sharpe": float(results["sharpe"].median()),
            "median_sharpe_gross": float(results["sharpe_gross"].median()),
            "share_sharpe_gt_0": float((results["sharpe"] > 0).mean()),
            "best": results.sort_values("sharpe").iloc[-1][["config_id", "sharpe"]].to_dict(),
            "n_tests": int(sum(len(s) for s in _SCREENS.values())),
        },
        "validation": vm,
        "bootstrap": val["bootstrap"],
        "references": ref_summary,
        "live_top10_days_share_of_log_return": top10 / total if total else None,
        "live_params": asdict(LIVE_PARAMS) | {"hedge": LIVE_HEDGE},
        "residual": {
            "n_configs": len(rresults),
            "median_sharpe": float(rresults["sharpe"].median()),
            "median_sharpe_gross": float(rresults["sharpe_gross"].median()),
            "max_sharpe_gross": float(rresults["sharpe_gross"].max()),
            "share_sharpe_gt_0": float((rresults["sharpe"] > 0).mean()),
            "share_sharpe_gross_gt_0": float((rresults["sharpe_gross"] > 0).mean()),
            "median_turnover": float(rresults["turnover"].median()),
            "central_config": central_id,
            "central": rresults.set_index("config_id").loc[central_id].to_dict(),
            "validation": rval["metrics"],
            "by_factors": rresults.groupby("factors")[["sharpe", "sharpe_gross", "turnover"]]
            .mean()
            .to_dict("index"),
        },
        "all_trials_validation": aval["metrics"],
    }
    (out / "results.json").write_text(
        json.dumps(payload, indent=2, default=str, ensure_ascii=False)
    )
    (out / "RESULTS.md").write_text(
        _markdown(payload, families, results) + _markdown_residual(payload, rresults)
    )
    print(json.dumps(payload, indent=2, default=str, ensure_ascii=False))


# ---------------------------------------------------------------- grafici


def _spread_labels(ys: list[float], min_gap: float) -> list[float]:
    """Sposta in verticale le etichette di fine linea quanto basta perché non si tocchino."""
    order = np.argsort(ys)
    out = list(ys)
    for k in range(1, len(order)):
        i, j = order[k], order[k - 1]
        out[i] = max(out[i], out[j] + min_gap)
    return out


def _fig_equity(refs: dict[str, Any], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.6))
    colors = [ORANGE, AQUA, BLUE]
    ends: list[tuple[str, pd.Timestamp, float, str]] = []
    for (name, r), c in zip(refs.items(), colors, strict=True):
        eq = r.backtest.equity
        ax.plot(eq.index, eq.to_numpy(), color=c, lw=2 if c == BLUE else 1.6)
        ends.append((name, eq.index[-1], float(eq.iloc[-1]), c))
    ax.axhline(1, color=INK2, lw=0.8, ls=":")
    lo, hi = ax.get_ylim()
    ys = _spread_labels([e[2] for e in ends], 0.06 * (hi - lo))
    for (name, x, y_end, c), y in zip(ends, ys, strict=True):
        ax.annotate(
            name,
            (x, y),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            color=INK,
            fontsize=9,
            annotation_clip=False,
        )
        ax.scatter(pd.DatetimeIndex([x]), [y_end], color=c, s=16, zorder=3)
    ax.set_title("Equity dei backtest, netto dei costi (capitale iniziale = 1)")
    ax.set_ylabel("Equity")
    ax.margins(x=0.01)
    fig.subplots_adjust(right=0.78)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _fig_sharpe_dist(results: pd.DataFrame, vm: dict[str, Any], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.hist(results["sharpe"], bins=24, color=BLUE, edgecolor="white", linewidth=2)
    lines = [
        (float(results["sharpe"].median()), "mediana", INK2, "--"),
        (vm["expected_max_sharpe_annual_N"], "massimo atteso per caso (144 prove)", ORANGE, "-"),
        (vm["best_sharpe_annual"], "migliore osservato", INK, ":"),
    ]
    for x, label, c, ls in lines:
        ax.axvline(x, color=c, lw=2, ls=ls, label=f"{label}: {_fmt(x)}")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.18), ncol=1, fontsize=9)
    ax.set_title("Sharpe netto delle 144 configurazioni")
    ax.set_xlabel("Sharpe annualizzato (netto)")
    ax.set_ylabel("Configurazioni")
    ax.grid(axis="x", visible=False)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _fig_families(fam: pd.DataFrame, path: Path) -> None:
    fam = fam.sort_values("sharpe")
    labels = [
        f"{int(r['formation_days'])}g · FDR {r['fdr']} · "
        f"Johansen {'sì' if r['require_johansen'] else 'no'}"
        f"  ({int(round(r['pair_periods']))} coppie-periodo)"
        for r in fam.to_dict("records")
    ]
    y = np.arange(len(fam))
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hlines(y, fam["sharpe"], fam["sharpe_gross"], color=GRID_INK, lw=2)
    ax.scatter(
        fam["sharpe_gross"],
        y,
        s=60,
        color=AQUA,
        label="lordo",
        zorder=3,
        edgecolor="white",
        linewidth=1.5,
    )
    ax.scatter(
        fam["sharpe"],
        y,
        s=60,
        color=BLUE,
        label="netto dei costi",
        zorder=3,
        edgecolor="white",
        linewidth=1.5,
    )
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(y, labels, fontsize=8.5)
    ax.set_xlabel("Sharpe medio (12 configurazioni per famiglia)")
    ax.set_title("Effetto delle scelte di selezione: lordo vs netto")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _fig_pbo(splits: pd.DataFrame, vm: dict[str, Any], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ok = np.isfinite(splits["is_sharpe"]) & np.isfinite(splits["oos_sharpe"])
    s = splits[ok]
    ax.scatter(s["is_sharpe"], s["oos_sharpe"], s=8, color=BLUE, alpha=0.15, linewidths=0)
    b, a = np.polyfit(s["is_sharpe"], s["oos_sharpe"], 1)
    xs = np.linspace(s["is_sharpe"].min(), s["is_sharpe"].max(), 50)
    ax.plot(xs, a + b * xs, color=ORANGE, lw=2)
    ax.text(xs[-1], a + b * xs[-1], f"  pendenza {_fmt(b)}", color=INK, va="center", fontsize=9)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlabel("Sharpe in-sample del migliore IS")
    ax.set_ylabel("Sharpe out-of-sample dello stesso")
    ax.set_title(
        f"CSCV: {len(splits):,} split".replace(",", ".") + f" · PBO = {_fmt(100 * vm['pbo'], 0)}%"
    )
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _fig_pairs(refs: dict[str, Any], path: Path) -> None:
    base = list(refs.values())[0]
    live = list(refs.values())[2]
    starts = [p.trading_start for p in base.periods]
    nb = [len(p.pairs) for p in base.periods]
    nl = [len(p.pairs) for p in live.periods]
    x = np.arange(len(starts))
    w = 0.4
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.bar(x - w / 2 - 0.02, nb, w, color=ORANGE, label="M2 baseline (BH 5%)")
    ax.bar(x + w / 2 + 0.02, nl, w, color=BLUE, label="Config. live (senza FDR)")
    ax.set_xticks(x[::4], [d.strftime("%Y") for d in starts][::4])
    ax.set_ylabel("Coppie tradate")
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_title("Coppie selezionate per periodo di trading (semestrale)")
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- tabelle


def _markdown(p: dict[str, Any], fam: pd.DataFrame, results: pd.DataFrame) -> str:
    v, d = p["validation"], p["data"]
    lines = [
        "# Risultati (generati automaticamente)",
        "",
        f"Generato il {p['generated']} da `scripts/make_report.py` su {d['n_tickers']} titoli, "
        f"{d['first_date']} → {d['last_date']} ({d['n_days']} giorni). Non modificare a mano.",
        "",
        "## Strategie di riferimento",
        "",
        "| | Sharpe | Sharpe lordo | CAGR | Max DD | Tempo investito | Coppie-periodo |",
        "|---|---|---|---|---|---|---|",
    ]
    for k, s in p["references"].items():
        lines.append(
            f"| {k} | {_fmt(s['Sharpe'])} | {_fmt(s['Sharpe lordo'])} | "
            f"{_fmt(100 * s['CAGR'], 1)}% | {_fmt(100 * s['Max Drawdown'], 1)}% | "
            f"{_fmt(100 * s['Tempo investito'], 0)}% | {s['Coppie-periodo']} |"
        )
    lines += [
        "",
        "## Validazione del migliore dei 144",
        "",
        "| Misura | Valore |",
        "|---|---|",
        f"| Configurazione migliore | `{v['best_config']}` |",
        f"| Sharpe | {_fmt(v['best_sharpe_annual'])} |",
        f"| PSR (Sharpe vero > 0) | {_fmt(v['best_psr_zero'])} |",
        "| Sharpe massimo atteso per caso "
        f"(N = 144 / N eff. = {_fmt(v['n_effective_trials'], 0)}) | "
        f"{_fmt(v['expected_max_sharpe_annual_N'])} / "
        f"{_fmt(v['expected_max_sharpe_annual_Neff'])} |",
        f"| Deflated Sharpe Ratio | {_fmt(v['dsr_N'])} / {_fmt(v['dsr_Neff'])} |",
        f"| PBO (CSCV, {v['pbo_n_splits']} split) | {_fmt(100 * v['pbo'], 0)}% |",
        f"| Sharpe mediano del migliore IS: in-sample → out-of-sample | "
        f"{_fmt(v['pbo_median_is_sharpe'])} → {_fmt(v['pbo_median_oos_sharpe'])} |",
        f"| Pendenza IS → OOS | {_fmt(v['pbo_degradation_slope'])} |",
        f"| Bootstrap a blocchi, IC 95% | [{_fmt(v['boot_ci_low'])}; {_fmt(v['boot_ci_high'])}] |",
        f"| Configurazioni con Sharpe > 0 | {_fmt(100 * v['share_configs_sharpe_gt_0'], 0)}% |",
        "",
        "## Famiglie di selezione (media su 12 configurazioni)",
        "",
        "| Formazione | FDR | Johansen | Sharpe | Sharpe lordo | Coppie-periodo |",
        "|---|---|---|---|---|---|",
    ]
    for r in fam.to_dict("records"):
        lines.append(
            f"| {int(r['formation_days'])} | {r['fdr']} | "
            f"{'sì' if r['require_johansen'] else 'no'} | {_fmt(r['sharpe'])} | "
            f"{_fmt(r['sharpe_gross'])} | {int(round(r['pair_periods']))} |"
        )
    lines += [
        "",
        "## Le 10 configurazioni migliori",
        "",
        "| Configurazione | Sharpe | Lordo | Coppie-periodo |",
        "|---|---|---|---|",
    ]
    for r in results.sort_values("sharpe", ascending=False).head(10).to_dict("records"):
        lines.append(
            f"| `{r['config_id']}` | {_fmt(r['sharpe'])} | {_fmt(r['sharpe_gross'])} | "
            f"{int(r['n_pair_periods'])} |"
        )
    return "\n".join(lines) + "\n"


def _fig_residual_configs(res: pd.DataFrame, path: Path) -> None:
    res = res.sort_values("sharpe")
    labels = [
        f"{r['factors']} · finestra {int(r['window'])} · entrata {r['entry']:g} · "
        f"filtro κ {'sì' if r['kappa_filter'] else 'no'}"
        for r in res.to_dict("records")
    ]
    y = np.arange(len(res))
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.hlines(y, res["sharpe"], res["sharpe_gross"], color=GRID_INK, lw=2)
    ax.scatter(
        res["sharpe_gross"],
        y,
        s=40,
        color=AQUA,
        label="lordo",
        zorder=3,
        edgecolor="white",
        linewidth=1.2,
    )
    ax.scatter(
        res["sharpe"],
        y,
        s=40,
        color=BLUE,
        label="netto dei costi",
        zorder=3,
        edgecolor="white",
        linewidth=1.2,
    )
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(y, labels, fontsize=7.5)
    ax.set_xlabel("Sharpe annualizzato")
    ax.set_title("Strategia sui residui: le 32 configurazioni, lordo vs netto")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _fig_residual_equity(central: pd.DataFrame, live: Any, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.6))
    series = {
        "Residui PCA3, lordo": ((1 + central["gross_returns"]).cumprod(), AQUA, 1.6),
        "Residui PCA3, netto": ((1 + central["returns"]).cumprod(), BLUE, 2.0),
        "Coppie, config. live (netto)": (live.backtest.equity, ORANGE, 1.6),
    }
    ends = []
    for name, (eq, c, lw) in series.items():
        ax.plot(eq.index, eq.to_numpy(), color=c, lw=lw)
        ends.append((name, eq.index[-1], float(eq.iloc[-1]), c))
    ax.axhline(1, color=INK2, lw=0.8, ls=":")
    lo, hi = ax.get_ylim()
    ys = _spread_labels([e[2] for e in ends], 0.06 * (hi - lo))
    for (name, x, y_end, c), y in zip(ends, ys, strict=True):
        ax.annotate(
            name,
            (x, y),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            color=INK,
            fontsize=9,
            annotation_clip=False,
        )
        ax.scatter(pd.DatetimeIndex([x]), [y_end], color=c, s=16, zorder=3)
    ax.set_title("Strategia sui residui (configurazione centrale): l'effetto dei costi")
    ax.set_ylabel("Equity")
    ax.margins(x=0.01)
    fig.subplots_adjust(right=0.78)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _markdown_residual(p: dict[str, Any], res: pd.DataFrame) -> str:
    r, v, a = p["residual"], p["residual"]["validation"], p["all_trials_validation"]
    c = r["central"]
    lines = [
        "",
        "## Strategia sui residui (Avellaneda-Lee)",
        "",
        f"{r['n_configs']} configurazioni. Sharpe netto mediano {_fmt(r['median_sharpe'])}, "
        f"lordo mediano {_fmt(r['median_sharpe_gross'])}; turnover annuo mediano "
        f"{_fmt(r['median_turnover'], 0)}x.",
        "",
        f"Configurazione centrale (`{r['central_config']}`): Sharpe {_fmt(c['sharpe'])}, "
        f"lordo {_fmt(c['sharpe_gross'])}, turnover {_fmt(c['turnover'], 0)}x, "
        f"tempo investito {_fmt(100 * c['time_invested'], 0)}%.",
        "",
        "| Validazione | Solo residui (32) | Tutto il progetto (176) |",
        "|---|---|---|",
        f"| Migliore | `{v['best_config']}` | `{a['best_config']}` |",
        f"| Sharpe del migliore | {_fmt(v['best_sharpe_annual'])} | "
        f"{_fmt(a['best_sharpe_annual'])} |",
        f"| Sharpe massimo atteso per caso | {_fmt(v['expected_max_sharpe_annual_N'])} | "
        f"{_fmt(a['expected_max_sharpe_annual_N'])} |",
        f"| Deflated Sharpe Ratio | {_fmt(v['dsr_N'])} | {_fmt(a['dsr_N'])} |",
        f"| PBO | {_fmt(100 * v['pbo'], 0)}% | {_fmt(100 * a['pbo'], 0)}% |",
        "",
        "| Configurazione | Sharpe | Lordo | Turnover | Operazioni |",
        "|---|---|---|---|---|",
    ]
    for row in res.sort_values("sharpe", ascending=False).to_dict("records"):
        lines.append(
            f"| `{row['config_id']}` | {_fmt(row['sharpe'])} | {_fmt(row['sharpe_gross'])} | "
            f"{_fmt(row['turnover'], 0)}x | {int(row['n_pair_periods'])} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
