# Stat-Arb Lakehouse

Statistical arbitrage (pairs trading) su grandi titoli europei: selezione delle coppie con
test di **cointegrazione** e correzione per **test multipli**, spread modellato come
processo di **Ornstein-Uhlenbeck**, hedge ratio dinamico con **filtro di Kalman** e
backtest **long/short** walk-forward con costi di transazione e di prestito titoli.

L'obiettivo è portare la pipeline su un **lakehouse Databricks** (Delta Lake, Unity
Catalog, MLflow, Jobs), con lo screening delle coppie distribuito con Spark.

> Progetto di studio e portfolio. Non è una raccomandazione di investimento.

| Milestone | Contenuto | Stato |
|---|---|---|
| 1 | Libreria core: cointegrazione, OU, Kalman, segnali, backtest long/short, test | ✅ completata |
| 2 | Lakehouse su Databricks Free: Volume, tabelle Delta bronze/silver/gold, Asset Bundle, deploy da GitHub Actions | ✅ completata |
| 3 | Screening distribuito delle coppie con Spark + griglia di 144 configurazioni tracciata con MLflow | ✅ completata |
| 4 | Validazione: Deflated Sharpe Ratio, Probability of Backtest Overfitting (CSCV), bootstrap a blocchi | ✅ completata |
| 5 | Job giornaliero (paper trading) + dashboard | ⏳ prossima |
| 6 | Analisi dei risultati e conclusioni | pianificata |

## Metodo

### 1. Selezione delle coppie (periodo di formazione, 252 giorni)

Per ogni coppia di titoli **dello stesso settore** (banche con banche, utility con utility…):

1. regressione OLS sui log-prezzi `log y = α + β log x + spread`;
2. **Engle-Granger**: test ADF sui residui, con p-value di MacKinnon;
3. **Benjamini-Hochberg** sui p-value di *tutte* le coppie testate (FDR 5%). Con centinaia
   di test al 5%, decine di coppie risulterebbero "cointegrate" per puro caso;
4. conferma con il test di traccia di **Johansen**;
5. **half-life** dello spread tra 2 e 60 giorni (fit OU / AR(1)).

Si tradano al massimo 10 coppie, in ordine di p-value, senza usare due volte lo stesso titolo.

### 2. Trading (126 giorni successivi), poi si riseleziona

- **Hedge ratio**: statico (OLS della formazione) oppure **Kalman**, che aggiorna β ogni giorno.
  Il filtro tiene fisso α: se α potesse variare, il filtro "inseguirebbe" lo spread, che è
  persistente, e cancellerebbe il segnale di mean reversion (dettagli in `kalman.py`).
- **Segnale**: z-score dello spread. Si entra a |z| ≥ 2, si esce a |z| ≤ 0,5 o al cambio di
  segno, stop loss a |z| ≥ 4 (con cooldown). Tutto si chiude a fine periodo.
- **Pesi**: long y / short β·x, esposizione lorda 1 per coppia, 1/10 del capitale per coppia.

### 3. Backtest

- decisione alla chiusura di *t*, esecuzione alla chiusura di *t+1* (nessun look-ahead,
  verificato da test che alterano i prezzi futuri e controllano che i pesi passati non cambino);
- costi di transazione di 5 bps per lato e costo del prestito titoli di 50 bps annui sulla gamba short.

## Lakehouse su Databricks

```
GitHub Actions (internet)                Databricks Free Edition (serverless)
──────────────────────────               ─────────────────────────────────────────────
download Yahoo Finance                   Volume  workspace.stat_arb.raw/prices/*.parquet
  -> parquet long (date,ticker,close) ──>        │
bundle deploy (schema, volume, job)              ▼  task bronze   (append idempotente)
bundle run stat_arb_etl ───────────────>  bronze_prices
                                                 ▼  task silver   (dedup, qualità, quarantena)
                                          silver_prices · silver_quarantine · silver_tickers
                                                 ▼  task gold     (walk-forward static + Kalman)
                                          gold_strategy_daily · gold_strategy_summary
                                          gold_pair_screen · gold_pair_selection · gold_pair_positions
```

- **Perché i dati arrivano da GitHub**: in Free Edition l'accesso a internet dal compute è
  limitato a pochi domini, quindi il download avviene nella GitHub Action e su Databricks
  arriva solo il file.
- **Asset Bundle** (`databricks.yml`, `resources/`): schema, volume e job sono codice. Il
  job usa il wheel di questo repo; i tre task sono gli entry point `statarb-bronze`,
  `statarb-silver` e `statarb-gold`.
- **Bronze** è append-only e idempotente: un file già caricato non viene ricaricato.
- **Silver** tiene una riga per (ticker, data) prendendo l'ingestion più recente (i prezzi
  aggiustati cambiano retroattivamente). Le righe non valide finiscono in `silver_quarantine`
  con il motivo, invece di sparire.
- **Gold** salva ogni run con `run_id` e `run_ts`.
- Il workflow **Databricks (deploy + ETL)** parte a ogni push sul codice, ogni lunedì o a
  mano, e richiede i secret `DATABRICKS_HOST` e `DATABRICKS_TOKEN`.

Esempio di query (SQL editor di Databricks):

```sql
SELECT hedge, metric, round(value, 3) AS value
FROM workspace.stat_arb.gold_strategy_summary
ORDER BY metric, hedge;
```

## Ricerca: screening distribuito e griglia (milestone 3)

Il primo backtest su dati reali operava pochissimo: con formazione di un anno, correzione
Benjamini-Hochberg e Johansen, solo 8 periodi su ~33 avevano almeno una coppia. Il job
`stat_arb_research` esplora sistematicamente come cambiano i risultati allentando la
selezione:

| Parametro | Valori |
|---|---|
| Formazione | 252, 504 giorni |
| FDR (Benjamini-Hochberg) | 5%, 20%, nessuna correzione (p < 0,05) |
| Conferma Johansen | sì, no |
| Soglia di entrata \|z\| | 1,5 · 2 · 2,5 |
| Hedge | statico, Kalman |
| Capitale | slot fissi (1/10 per coppia), diviso tra le coppie selezionate |

Come funziona:

1. **Screening distribuito**: i prezzi vengono uniti al calendario delle finestre e
   raggruppati per (formazione, finestra, settore); ogni gruppo testa le sue coppie con
   `applyInPandas`. Sono circa 33 + 30 finestre × 11 settori; i risultati sono identici
   alla versione pandas sequenziale, e c'è un test che lo verifica. Lo screening non
   dipende dalle soglie, quindi si calcola una volta per tutte le 144 configurazioni.
2. **Backtest distribuiti**: un gruppo Spark per configurazione.
3. **MLflow**: una run "grid" con 144 run figlie (parametri e metriche) nell'esperimento
   `/Users/<utente>/stat_arb_grid`.
4. **Tabelle**: `gold_pair_tests` (tutti i test), `gold_grid_results` (una riga per
   configurazione), `gold_grid_returns` (rendimenti giornalieri, per la milestone 4).

Oltre allo Sharpe netto e lordo, ogni configurazione registra il **numero di coppie-periodo
tradate**: uno Sharpe ottenuto con poche decine di operazioni non è credibile.

```sql
SELECT config_id, round(sharpe, 2) AS sharpe, round(sharpe_gross, 2) AS sharpe_lordo,
       n_pair_periods, n_active_periods, round(time_invested, 2) AS tempo_investito
FROM workspace.stat_arb.gold_grid_results
ORDER BY sharpe DESC;
```

## Validazione: quanto è credibile il migliore? (milestone 4)

Provare 144 configurazioni e tenere la migliore gonfia il risultato: anche se nessuna
avesse un vantaggio reale, la migliore di 144 avrebbe uno Sharpe positivo per puro caso.
Il task `validation` del job di ricerca (`statarb/validation.py`) misura questo effetto
sui rendimenti giornalieri di tutte le configurazioni (`gold_grid_returns`):

- **Probabilistic Sharpe Ratio (PSR)**: probabilità che lo Sharpe vero sia > 0, tenendo
  conto della lunghezza del campione, dell'asimmetria e delle code dei rendimenti.
- **Deflated Sharpe Ratio (DSR)**: come il PSR, ma la soglia da battere è lo Sharpe
  massimo *atteso* tra N tentativi senza alcun vantaggio. N è calcolato sia come 144 sia
  come numero "effettivo" di prove indipendenti, stimato dalla correlazione media tra le
  configurazioni (molte sono quasi uguali tra loro).
- **Probability of Backtest Overfitting (PBO)** con *Combinatorially Symmetric
  Cross-Validation*: il periodo viene diviso in 16 blocchi. In ciascuna delle 12.870 divisioni
  metà/metà si sceglie la configurazione migliore in-sample e si guarda dove si piazza
  out-of-sample. Il PBO è la quota di casi in cui finisce sotto la mediana.
- **Bootstrap a blocchi circolari** (blocchi da 20 giorni): intervallo di confidenza dello
  Sharpe della migliore, rispettando l'autocorrelazione dei rendimenti.

Le funzioni sono testate su casi con risposta nota: sul puro rumore il DSR non scatta e il
PBO è intorno al 50%; con un vantaggio vero il DSR supera 0,95 e il PBO va verso zero.

```sql
SELECT metric, round(value, 3) AS value, text
FROM workspace.stat_arb.gold_validation
ORDER BY metric;
```

## Struttura

```
src/statarb/
  config.py         universo (11 settori, 64 titoli) e parametri
  data.py           download (Yahoo Finance), pulizia, formato wide <-> long (Delta)
  cointegration.py  Engle-Granger, Johansen, Benjamini-Hochberg, screening
  ou.py             stima Ornstein-Uhlenbeck e half-life
  kalman.py         hedge ratio dinamico
  signals.py        z-score -> posizioni -> pesi
  backtest.py       motore long/short con costi
  pipeline.py       walk-forward formazione/trading
  metrics.py        CAGR, Sharpe, Sortino, drawdown, turnover…
  synthetic.py      dati sintetici con proprietà note (test e demo)
  validation.py     PSR, Deflated Sharpe, PBO (CSCV), bootstrap a blocchi
  lakehouse/        bronze.py, silver.py, gold.py, screening.py, research.py, validate.py, jobs.py
databricks.yml      Asset Bundle (target dev e prod)
resources/          schema, volume, job ETL e job di ricerca (serverless)
scripts/            download_data.py, export_long.py, run_backtest.py
tests/              49 test su dati sintetici, inclusa la pipeline su uno Spark locale
```

## Uso

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[data,dev,spark]"   # spark: serve anche Java per i test

python scripts/run_backtest.py --synthetic   # demo senza internet
python scripts/download_data.py              # prezzi reali in data/prices.parquet
python scripts/run_backtest.py               # backtest: hedge statico vs Kalman
pytest
```

Il workflow **Backtest su dati reali** (scheda *Actions* → *Run workflow*) scarica i prezzi
ed esegue il backtest su GitHub; prezzi e report si scaricano come artifact.

## Limiti noti

- **Survivorship bias**: l'universo contiene titoli quotati oggi. Le banche e le aziende
  fallite o delistate nel periodo non ci sono, e questo rende il backtest ottimista.
- **Dati Yahoo Finance**: gratuiti ma non di qualità istituzionale (aggiustamenti, buchi).
- **Esecuzione alla chiusura**, senza impatto di mercato. Il prestito titoli è a costo
  fisso, quando nella realtà alcuni titoli sono difficili o costosi da prendere a prestito.
- **Scelte dei parametri** (soglie, finestre): ogni combinazione provata aumenta il rischio
  di overfitting. Per questo la milestone 4 le registra tutte e corregge lo Sharpe
  (Deflated Sharpe Ratio).
