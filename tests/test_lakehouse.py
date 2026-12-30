"""Bronze -> silver -> gold su uno Spark locale, con il catalogo `spark_catalog`."""

from __future__ import annotations

import shutil
from datetime import date

import numpy as np
import pandas as pd
import pytest

pyspark = pytest.importorskip("pyspark")

from statarb.config import StrategyParams  # noqa: E402
from statarb.data import to_long  # noqa: E402
from statarb.lakehouse import bronze, gold, silver  # noqa: E402
from statarb.lakehouse.jobs import Names  # noqa: E402
from statarb.synthetic import demo_universe  # noqa: E402

pytestmark = pytest.mark.spark

JAVA_OPTS = "-Dio.netty.tryReflectionSetAccessible=true --add-opens=java.base/java.nio=ALL-UNNAMED"


@pytest.fixture(scope="module")
def spark(tmp_path_factory):
    from pyspark.sql import SparkSession

    if shutil.which("java") is None:
        pytest.skip("Java non disponibile")
    wh = tmp_path_factory.mktemp("warehouse")
    session = (
        SparkSession.builder.master("local[2]")
        .appName("statarb-tests")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.sql.warehouse.dir", str(wh))
        .config("spark.sql.session.timeZone", "UTC")
        # Arrow (pandas UDF) su Java 17+: servono questi flag con Spark 3.5.
        .config("spark.driver.extraJavaOptions", JAVA_OPTS)
        .getOrCreate()
    )
    session.sql("CREATE DATABASE IF NOT EXISTS lake")
    yield session
    session.stop()


@pytest.fixture(scope="module")
def names():
    return Names("spark_catalog", "lake")


@pytest.fixture(scope="module")
def universe():
    return demo_universe(n=800, n_sectors=2, noise_per_sector=1, seed=3)


def _write_file(df: pd.DataFrame, path) -> None:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.date
    out.to_parquet(path, index=False)


@pytest.fixture(scope="module")
def landed(tmp_path_factory, universe):
    """Due file nel "Volume": il secondo riscrive gli ultimi giorni e aggiunge righe sporche."""
    prices, _ = universe
    src = tmp_path_factory.mktemp("volume") / "prices"
    src.mkdir()
    long = to_long(prices)
    first = long[long["date"] < prices.index[700]]
    _write_file(first, src / "prices_1.parquet")

    second = long[long["date"] >= prices.index[690]].copy()
    second.loc[second["date"] == prices.index[695], "close"] *= 1.01  # revisione dei prezzi
    dirty = pd.DataFrame(
        {
            "date": [prices.index[100], prices.index[101], pd.Timestamp("2099-01-01")],
            "ticker": ["S0_A", "ZZZ", "S0_B"],
            "close": [-5.0, 10.0, 10.0],
        }
    )
    _write_file(pd.concat([second, dirty]), src / "prices_2.parquet")
    return str(src)


def test_bronze_is_idempotent(spark, names, landed):
    table = names.table("bronze_prices")
    n1 = bronze.ingest(spark, landed, table)
    n2 = bronze.ingest(spark, landed, table)
    assert n1 > 0 and n2 == 0
    assert spark.table(table).count() == n1
    assert spark.table(table).select("source_file").distinct().count() == 2


def test_silver(spark, names, universe):
    prices, sectors = universe
    counts = silver.build(
        spark,
        names.table("bronze_prices"),
        names.table("silver_prices"),
        names.table("silver_quarantine"),
        names.table("silver_tickers"),
        sectors,
    )
    s = spark.table(names.table("silver_prices")).toPandas()
    # Una riga per (ticker, data) e niente righe sporche.
    assert not s.duplicated(["ticker", "date"]).any()
    assert len(s) == prices.notna().sum().sum() - 1  # S0_A del giorno 100 è in quarantena
    assert counts["quarantine_rows"] == 3
    reasons = set(spark.table(names.table("silver_quarantine")).toPandas()["reject_reason"])
    assert reasons == {"prezzo non positivo", "ticker fuori universo", "data nel futuro"}
    # Per i giorni sovrapposti vince l'ingestion più recente (prezzo rivisto +1%).
    d = prices.index[695].date()
    row = s[(s["ticker"] == "S0_A") & (s["date"] == d)]
    assert row["close"].iloc[0] == pytest.approx(prices.loc[prices.index[695], "S0_A"] * 1.01)
    # Log-rendimenti coerenti con i prezzi.
    a = s[s["ticker"] == "S1_B"].sort_values("date")
    np.testing.assert_allclose(
        a["log_return"].iloc[1:].to_numpy(), np.diff(np.log(a["close"].to_numpy())), rtol=1e-9
    )
    assert set(s["sector"]) == {"S0", "S1"}
    assert counts["tickers_in_data"] == len(sectors)


def test_gold(spark, names, universe):
    _, sectors = universe
    params = StrategyParams(formation_days=252, trading_days=126)
    info = gold.build(spark, names.table("silver_prices"), names.table("gold"), sectors, params)
    daily = spark.table(names.table("gold_strategy_daily")).toPandas()
    assert set(daily["hedge"]) == {"static", "kalman"}
    assert daily["date"].iloc[0] >= date(2015, 1, 1)
    assert daily.groupby("hedge")["equity"].last().gt(0).all()
    summ = spark.table(names.table("gold_strategy_summary")).toPandas()
    assert {"Sharpe", "CAGR", "Max Drawdown"} <= set(summ["metric"])
    sel = spark.table(names.table("gold_pair_selection")).toPandas()
    assert len(sel) > 0
    assert (sel["y"].str[:2] == sel["x"].str[:2]).all()  # coppie dello stesso settore
    screen = spark.table(names.table("gold_pair_screen")).toPandas()
    assert screen["eg_pvalue"].between(0, 1).all()
    pos = spark.table(names.table("gold_pair_positions")).toPandas()
    assert set(pos["position"].unique()) <= {-1.0, 1.0}
    assert (
        len(spark.table(names.table("gold_strategy_daily")).select("run_id").distinct().collect())
        == 1
    )
    assert info["n_tickers"] == len(sectors)


def test_paper_is_append_only_and_idempotent(spark, names, universe):
    from statarb.lakehouse.paper_job import run_paper

    _, sectors = universe
    kw = dict(silver_table=names.table("silver_prices"), prefix=names.table("gold"))
    first = run_paper(spark, sectors=sectors, paper_start=date(2000, 1, 1), **kw)
    second = run_paper(spark, sectors=sectors, paper_start=date(2000, 1, 1), **kw)
    assert first["logged_today"] and not second["logged_today"] and second["already_logged"]
    log = spark.table(names.table("gold_paper_log")).toPandas()
    assert len(log) == 1  # stesso giorno: una sola decisione registrata
    assert spark.table(names.table("gold_paper_positions")).count() >= 1
    pnl = spark.table(names.table("gold_paper_pnl")).toPandas()
    assert len(pnl) == 1 and pnl["returns"].iloc[0] == 0  # appena partito: nessun rendimento
    hist = spark.table(names.table("gold_paper_backtest")).toPandas()
    assert len(hist) > 0 and set(hist["hedge"]) == {"static"}
    # Prima della data di partenza non si registra nulla.
    late = run_paper(spark, sectors=sectors, **kw)
    assert not late["logged_today"]


def test_bronze_appends_only_new_or_changed_rows(spark, names, landed, tmp_path):
    """Dopo silver, un nuovo snapshot completo aggiunge solo righe nuove o cambiate."""
    import pandas as pd

    src = pd.read_parquet(f"{landed}/prices_2.parquet")
    src = src[src["ticker"].isin(["S0_A", "S0_B", "S1_A", "S1_B", "S0_N0", "S1_N0"])]
    src = src[(src["close"] > 0) & (pd.to_datetime(src["date"]) < pd.Timestamp("2050-01-01"))]
    src["date"] = pd.to_datetime(src["date"])
    last = src["date"].max()
    changed = src.copy()
    changed.loc[(changed["ticker"] == "S1_B") & (changed["date"] == last), "close"] *= 1.02
    new_day = changed[changed["date"] == last].assign(date=last + pd.Timedelta(days=1))
    snap = tmp_path / "snap"
    snap.mkdir()
    _write_file(pd.concat([changed, new_day]), snap / "prices_3.parquet")

    table = names.table("bronze_prices")
    before = spark.table(table).count()
    n = bronze.ingest(spark, str(snap), table, current_table=names.table("silver_prices"))
    # 1 prezzo rivisto + 1 giorno nuovo per i 6 titoli
    assert len(new_day) == 6
    assert n == 1 + 6
    assert spark.table(table).count() == before + n
