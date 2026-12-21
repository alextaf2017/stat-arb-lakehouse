"""Screening distribuito e griglia su Spark locale: stessi risultati della versione pandas."""

from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyspark")

from statarb.config import StrategyParams  # noqa: E402
from statarb.data import to_long  # noqa: E402
from statarb.lakehouse import research  # noqa: E402
from statarb.lakehouse.screening import screen_distributed  # noqa: E402
from statarb.pipeline import run_from_screens, screen_all_windows  # noqa: E402
from statarb.synthetic import demo_universe  # noqa: E402

pytestmark = pytest.mark.spark

JAVA_OPTS = "-Dio.netty.tryReflectionSetAccessible=true --add-opens=java.base/java.nio=ALL-UNNAMED"


@pytest.fixture(scope="module")
def spark(tmp_path_factory):
    from pyspark.sql import SparkSession

    if shutil.which("java") is None:
        pytest.skip("Java non disponibile")
    session = (
        SparkSession.builder.master("local[2]")
        .appName("statarb-research-tests")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.sql.warehouse.dir", str(tmp_path_factory.mktemp("wh")))
        .config("spark.sql.session.timeZone", "UTC")
        # Arrow (pandas UDF) su Java 17+: servono questi flag con Spark 3.5.
        .config("spark.driver.extraJavaOptions", JAVA_OPTS)
        .getOrCreate()
    )
    session.sql("CREATE DATABASE IF NOT EXISTS lab")
    yield session
    session.stop()


@pytest.fixture(scope="module")
def universe():
    prices, sectors = demo_universe(n=900, n_sectors=3, noise_per_sector=2, seed=11)
    prices.iloc[300:320, 2] = np.nan  # un buco: quel titolo va escluso dalle finestre coinvolte
    return prices, sectors


def _key(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["trading_start", "y", "x", "beta", "eg_pvalue", "johansen_trace", "half_life"]
    out = df[cols].copy()
    out["trading_start"] = pd.to_datetime(out["trading_start"]).astype("datetime64[ns]")
    return out.sort_values(["trading_start", "y", "x"]).reset_index(drop=True)


@pytest.mark.parametrize("F", [252, 400])
def test_distributed_screening_matches_pandas(spark, universe, F):
    prices, sectors = universe
    local = screen_all_windows(prices, sectors, F, 126)
    dist = screen_distributed(spark, prices, sectors, [F], 126).toPandas()
    assert len(dist) == len(local) > 0
    pd.testing.assert_frame_equal(_key(dist), _key(local), check_exact=False, rtol=1e-9)


def test_make_configs():
    cfg = research.make_configs()
    assert len(cfg) == 2 * 3 * 2 * 3 * 2 * 2
    assert cfg["config_id"].is_unique
    assert cfg["config_id"].str.contains("fdr_alpha=None").sum() == len(cfg) // 3


def _cid(fdr: str, hedge: str, capital: str) -> str:
    return (
        f"formation_days=252-fdr_alpha={fdr}-require_johansen=True-entry_z=2.0"
        f"-hedge={hedge}-capital={capital}"
    )


def test_run_grid(spark, universe):
    prices, sectors = universe
    table = "spark_catalog.lab.silver_prices"
    long = to_long(prices)
    long["date"] = long["date"].dt.date  # come la colonna DateType di silver
    spark.createDataFrame(long).write.mode("overwrite").saveAsTable(table)

    grid = {
        "formation_days": [252],
        "fdr_alpha": [0.05, None],
        "require_johansen": [True],
        "entry_z": [2.0],
        "hedge": ["static", "kalman"],
        "capital": ["slots", "selected"],
    }
    info = research.run_grid(spark, table, "spark_catalog.lab.gold", sectors, grid=grid)
    assert info["n_configs"] == 8

    results = spark.table("spark_catalog.lab.gold_grid_results").toPandas()
    returns = spark.table("spark_catalog.lab.gold_grid_returns").toPandas()
    tests = spark.table("spark_catalog.lab.gold_pair_tests").toPandas()
    assert len(results) == 8 and results["config_id"].is_unique
    assert returns.groupby("config_id").size().nunique() == 1  # stesse date per tutte
    assert (results["n_pair_periods"] > 0).all()
    # Senza correzione per test multipli si selezionano almeno tante coppie quante con BH.
    by = results.set_index("config_id")
    for hedge in ("static", "kalman"):
        for cap in ("slots", "selected"):
            bh = by.loc[
                f"formation_days=252-fdr_alpha=0.05-require_johansen=True-entry_z=2.0-hedge={hedge}-capital={cap}"
            ]
            raw = by.loc[
                f"formation_days=252-fdr_alpha=None-require_johansen=True-entry_z=2.0-hedge={hedge}-capital={cap}"
            ]
            assert raw["n_pair_periods"] >= bh["n_pair_periods"]
    # "selected" mette più capitale al lavoro di "slots".
    sel = results[results["capital"] == "selected"]["avg_gross_exposure"].mean()
    slo = results[results["capital"] == "slots"]["avg_gross_exposure"].mean()
    assert sel > slo

    # La griglia distribuita riproduce il backtest locale di una configurazione.
    cid = _cid("0.05", "kalman", "slots")
    screens = screen_all_windows(prices.sort_index(), sectors, 252, 126)
    local = run_from_screens(prices, screens, StrategyParams(), hedge="kalman").backtest.returns
    dist = returns[returns["config_id"] == cid].sort_values("date")["returns"].to_numpy()
    np.testing.assert_allclose(dist, local.to_numpy(), rtol=1e-9, atol=1e-12)
    assert len(tests) == len(screens)


def test_validation_on_grid(spark):
    """Dopo test_run_grid: la validazione legge la griglia e scrive le sue tabelle."""
    from statarb.lakehouse.validate import run_validation

    info = run_validation(spark, "spark_catalog.lab.gold")
    assert info["n_configs"] >= 2
    assert 0 <= info["pbo"] <= 1 and 0 <= info["dsr_N"] <= 1
    v = spark.table("spark_catalog.lab.gold_validation").toPandas()
    assert {"dsr_N", "pbo", "boot_ci_low"} <= set(v["metric"])
    assert v.loc[v["metric"] == "best_config", "text"].iloc[0] == info["best_config"]
    pbo = spark.table("spark_catalog.lab.gold_validation_pbo").toPandas()
    assert len(pbo) == 12870  # C(16, 8)
