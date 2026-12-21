"""Lakehouse su Databricks: tabelle Delta bronze -> silver -> gold.

    Volume  /Volumes/<catalog>/<schema>/raw/prices/*.parquet   (date, ticker, close)
       |
    bronze_prices          copia fedele dei file + metadati di ingestion (append-only)
       |
    silver_prices          una riga per (ticker, data), controlli di qualità, rendimenti
    silver_quarantine      righe scartate con il motivo
    silver_tickers         anagrafica: ticker, settore, presenza nei dati
       |
    gold_strategy_daily    rendimenti, costi, esposizioni, equity e drawdown per strategia
    gold_strategy_summary  metriche di sintesi
    gold_pair_screen       tutti i test di cointegrazione, per periodo di formazione
    gold_pair_selection    coppie tradate in ogni periodo
    gold_pair_positions    posizioni giornaliere per coppia

Il codice usa solo l'API DataFrame di PySpark, quindi gira sia su Databricks serverless
(Spark Connect) sia su uno Spark locale nei test.
"""
