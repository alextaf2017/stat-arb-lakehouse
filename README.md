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
| 5 | Paper trading giornaliero (configurazione pre-registrata) + dashboard AI/BI | ✅ completata |
| 6 | Risultati e conclusioni, report riproducibile (`scripts/make_report.py`) | ✅ completata |
| 7 | Seconda strategia: stat arb sui residui (Avellaneda-Lee), 32 configurazioni, validazione su tutti i 176 tentativi | ✅ completata |

## In breve

**Su 64 grandi titoli europei, dal 2010 al 2026, il pairs trading basato sulla cointegrazione
non mostra un vantaggio sfruttabile.** Delle 144 varianti provate, la mediana ha uno Sharpe
netto di −0,11. La migliore arriva a 0,38, meno dello 0,41 che ci si aspetta dalla migliore
di 144 strategie *senza alcun vantaggio* (Deflated Sharpe 0,45; PBO 57%). Il valore del
progetto sta nel percorso: una pipeline completa su Databricks e una validazione che
smaschera un risultato che una ricerca meno attenta avrebbe presentato come positivo.
Dettagli in [Risultati e conclusioni](#risultati-e-conclusioni-milestone-6).

La seconda strategia, **stat arb sui residui** (Avellaneda & Lee, 2010), trova un segnale
di ritorno alla media *prima dei costi*: Sharpe lordo positivo in 30 configurazioni su 32,
con mediana 0,24. Però scambia il portafoglio 40–70 volte l'anno, e con 5 bps per lato
nessuna configurazione resta positiva (mediana netta −0,40). Il pareggio richiederebbe costi
di circa 2 bps per lato, un livello da operatore istituzionale.
Dettagli in [Seconda strategia](#seconda-strategia-stat-arb-sui-residui-milestone-7).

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
- Il workflow **Databricks (deploy + ETL)** richiede i secret `DATABRICKS_HOST` e
  `DATABRICKS_TOKEN` e ha tre livelli di costo:
  - **ogni giorno lavorativo**: job leggero `stat_arb_daily` (bronze, silver, paper trading);
  - **a ogni push sul codice o avvio manuale**: deploy del bundle + job completo `stat_arb_etl`;
  - **solo avvio manuale con `research` = true**: griglia di ricerca e validazione, che è
    di gran lunga la parte più costosa.
- Scarica sempre la storia completa: i prezzi aggiustati per dividendi cambiano
  all'indietro, e attaccare giorni nuovi a uno storico vecchio creerebbe salti finti.
  Bronze però accoda solo le righe **nuove o cambiate** rispetto a silver, quindi cresce
  di poche migliaia di righe al giorno invece che di 280.000.
- **Lezione imparata**: Free Edition ha una quota di compute. Quando la si supera, il
  workspace blocca i nuovi run ("Triggering new runs … is currently disabled
  temporarily") per il resto del giorno o, nei casi estremi, del mese. Nella prima
  settimana la griglia girava a ogni push e ogni lunedì, e ha esaurito la quota. Da qui la
  separazione in tre livelli.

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

## Paper trading e dashboard (milestone 5)

Dopo quattro milestone passate a guardare il backtest, ogni scelta ne è in parte
"contaminata". L'unico test pulito è sui dati che arrivano **dopo** aver fissato la
strategia. Per questo la configurazione live è **pre-registrata il 21/12/2026** in
`statarb/paper.py`, e non si cambia: se la si modifica, il conteggio riparte.

La configurazione è formazione 1 anno, nessuna correzione FDR, conferma Johansen,
|z| ≥ 2, hedge statico e capitale diviso tra le coppie. Non è "la migliore della griglia":
la validazione dice che quella è frutto del caso. È la famiglia con lo Sharpe medio più
alto, con parametri centrali per il resto.

- **Ogni giorno lavorativo alle 18:37** (ora di Roma) la GitHub Action scarica i prezzi ed
  esegue l'ETL. Il task `paper` calcola i pesi target con i dati fino alla chiusura e li
  **registra** in `gold_paper_signals` / `gold_paper_log`. Sono tabelle append-only, con
  l'ora di generazione, e un giorno già registrato non viene mai riscritto.
- Il **P&L** (`gold_paper_pnl`) si calcola *solo* dai segnali registrati: pesi decisi a
  *t*, eseguiti alla chiusura di *t+1*, con gli stessi costi del backtest. Se un giorno il
  job non parte, le posizioni restano aperte com'erano.
- Un test verifica che la decisione presa "oggi" con i soli dati fino a oggi coincida con
  quella del backtest sull'intera storia: niente look-ahead.
- Se un giorno il job non parte (quota esaurita, GitHub in ritardo), quel giorno **non
  viene ricostruito a posteriori**: le posizioni restano quelle dell'ultima decisione
  registrata, come succederebbe nella realtà.

**Dashboard AI/BI** `Stat-Arb Lakehouse`, deployata dal bundle
(`resources/dashboard.yml`, generata da `scripts/build_dashboard.py`). Ha tre pagine:

1. **Paper trading**: giorni registrati, rendimento cumulato, coppie aperte, equity,
   posizioni correnti con z-score e registro delle decisioni;
2. **Backtest e griglia**: equity storiche, effetto medio delle scelte di selezione e
   tutte le 144 configurazioni;
3. **Validazione**: metriche (DSR, PBO, bootstrap) e scatter Sharpe in-sample vs
   out-of-sample sui 12.870 split.

## Risultati e conclusioni (milestone 6)

Numeri e grafici di questa sezione sono generati da `scripts/make_report.py`, che rifà
l'intera analisi in pandas sul runner di GitHub (workflow **Report risultati**). Le tabelle
complete sono in [`docs/results/RESULTS.md`](docs/results/RESULTS.md) e i numeri grezzi in
[`results.json`](docs/results/results.json). Coincidono con quelli calcolati su Databricks
con Spark: due implementazioni indipendenti dello stesso esperimento, stessi risultati.

Dati: 64 titoli in 11 settori, 4.354 giorni (gennaio 2010 → dicembre 2026), 11.256 test di
cointegrazione, 144 configurazioni.

### 1. Con una selezione rigorosa la strategia quasi non opera

La versione "da manuale" (formazione 1 anno, Benjamini-Hochberg al 5%, Johansen) seleziona
**14 coppie-periodo in 16 anni** ed è investita l'**8%** del tempo. Uno Sharpe di 0,12
(statico) o −0,18 (Kalman) su così poche operazioni non dice nulla. Il problema non è che
"non funziona", ma che non opera abbastanza da poterlo giudicare.

![Coppie selezionate per periodo](docs/results/pairs_per_period.png)

Con circa 175 coppie testate per periodo, la correzione BH chiede alla migliore un p-value
di circa 0,0003. Su un anno di dati l'Engle-Granger raramente ha questa potenza, anche per
coppie realmente cointegrate.

### 2. Allentando la selezione non emerge un vantaggio

![Effetto delle scelte di selezione](docs/results/families.png)

- **Anche lordo dei costi il segnale è debole.** Lo Sharpe lordo mediano delle 144
  configurazioni è −0,04, il massimo per famiglia 0,22. I costi (5 bps per lato più 50 bps
  annui di prestito titoli) tolgono poi da 0,04 a 0,14 di Sharpe.
- **Formazione di un anno meglio di due in cinque combinazioni su sei** (l'eccezione è senza
  FDR e senza Johansen: −0,14 contro −0,10). Le relazioni di cointegrazione tra grandi
  titoli sono instabili: una finestra lunga seleziona coppie che *erano* legate e spesso non
  lo sono più.
- **Johansen funziona da filtro di qualità.** Senza correzione FDR, con formazione di un
  anno, aggiungere Johansen porta lo Sharpe medio da −0,14 a +0,10 e scarta circa 80
  coppie-periodo che in media perdono.

### 3. Il migliore dei 144 è compatibile con il puro caso

![Distribuzione degli Sharpe](docs/results/sharpe_distribution.png)

| Misura | Valore |
|---|---|
| Sharpe della configurazione migliore | 0,38 |
| PSR (probabilità che lo Sharpe vero sia > 0), senza correggere per i tentativi | 0,94 |
| Sharpe massimo atteso tra 144 strategie nulle (107 prove effettive) | 0,41 (0,39) |
| **Deflated Sharpe Ratio** | **0,45** (0,47) |
| **Probability of Backtest Overfitting** (CSCV, 12.870 split) | **57%** |
| Sharpe mediano del migliore in-sample: in-sample → out-of-sample | 0,60 → −0,17 |
| Bootstrap a blocchi, IC 95% dello Sharpe | [−0,16; 0,85] |
| Configurazioni con Sharpe > 0 | 27% |

Preso da solo, il PSR di 0,94 farebbe pensare a un risultato quasi significativo: è
esattamente la trappola dei test multipli. Lo Sharpe migliore sta *sotto* quello che ci si
aspetta dal migliore di 144 tentativi casuali. Più della metà delle volte, la configurazione
che vince in-sample finisce sotto la mediana out-of-sample.

![Sharpe in-sample vs out-of-sample](docs/results/pbo_is_oos.png)

La pendenza negativa (−0,71) è la firma classica dell'overfitting: **più una configurazione
brilla in-sample, peggio va fuori campione.**

### 4. La configurazione live: pochi giorni fanno tutto

![Equity dei backtest](docs/results/equity.png)

La configurazione pre-registrata per il paper trading (la famiglia migliore *in media*, con
parametri centrali) ha nel backtest uno Sharpe netto di 0,13 (0,25 lordo) e un CAGR dello
0,4%. È investita l'81% del tempo, con un max drawdown del −12,4%. **I 10 giorni migliori su
16 anni valgono il 269% del suo rendimento logaritmico totale**: senza di loro sarebbe in
perdita. L'equity è quasi piatta fino al 2023, e gran parte del guadagno arriva da pochi
salti nel 2024–25. È un profilo che nessuno dovrebbe scambiare per un vantaggio stabile.

### Conclusione

Nel 2010–2026 il pairs trading con cointegrazione sulle grandi azioni europee non mostra
evidenza di un vantaggio sfruttabile. I risultati sono coerenti con la letteratura che
documenta il calo dei profitti del pairs trading con la diffusione della strategia (ad
esempio Do & Faff, *Does Simple Pairs Trading Still Work?*, Financial Analysts Journal,
2010). Il paper trading prosegue come unico test davvero fuori campione. Ci si aspetta che
confermi il quadro, ma è l'unico giudice che non abbiamo potuto influenzare.

Quello che il progetto mostra, in ordine di importanza:

1. **Metodo**: separare formazione e trading, verificare l'assenza di look-ahead con dei
   test, registrare *ogni* tentativo e correggere per il loro numero (DSR, PBO).
2. **Ingegneria**: una pipeline riproducibile da GitHub a Databricks (Asset Bundle, Delta,
   Spark distribuito, MLflow, job schedulati, dashboard), con i limiti reali di un account
   gratuito gestiti nel design.
3. **Onestà dei risultati**: un "Sharpe 0,38 su 16 anni" sarebbe stato facile da
   presentare. La validazione dice che non va creduto, e il README lo dice.

La strategia sui residui, valutata nella sezione successiva, arriva a una conclusione
diversa e più interessante: lì un segnale c'è, ma non sopravvive ai costi.

## Seconda strategia: stat arb sui residui (milestone 7)

Il pairs trading lavora su poche coppie scelte una volta per semestre. La strategia di
Avellaneda & Lee (*Statistical arbitrage in the U.S. equities market*, Quantitative
Finance, 2010) usa invece **tutto l'universo, ogni giorno** (`statarb/residual.py`):

1. **fattori comuni**:
   - **PCA**: i primi *k* "eigenportfolio" della matrice di correlazione su 252 giorni;
   - **settore**: mercato equipesato più la media degli *altri* titoli dello stesso settore;
2. regressione dei rendimenti di ogni titolo sui fattori (finestra di 60 o 120 giorni);
3. il **residuo cumulato** è modellato come un Ornstein-Uhlenbeck, da cui si ricavano la
   velocità di ritorno κ e lo **s-score** (distanza dalla media in deviazioni standard di
   equilibrio, centrata cross-section);
4. long se s < −entrata, short se s > +entrata, chiusura quando |s| torna sotto 0,5.
   Facoltativamente si tradano solo titoli con ritorno alla media abbastanza veloce
   (κ > 252/30);
5. ogni posizione è **coperta dai fattori**: long 1 € del titolo, short β € di ciascun
   fattore. Il portafoglio è neutrale rispetto a mercato e settori, con esposizione lorda 1.

Stesso motore di backtest e stessi costi del pairs trading (5 bps per lato, 50 bps annui di
prestito titoli, esecuzione a *t+1*). I test sono su dati sintetici a struttura fattoriale:
la strategia guadagna quando le componenti idiosincratiche tornano alla media e non guadagna
sul solo rumore. Altri test controllano l'assenza di look-ahead e la neutralità al mercato.

**Griglia** (`statarb/residual_grid.py`): fattori PCA1 / PCA3 / PCA5 / settore × finestra
60 / 120 × entrata 1,25 / 1,75 × filtro su κ sì / no = **32 configurazioni**.

### Risultati

![Le 32 configurazioni, lordo vs netto](docs/results/residual_configs.png)

| | Valore |
|---|---|
| Configurazioni con Sharpe **lordo** > 0 | **30 su 32** |
| Sharpe lordo mediano / massimo | 0,24 / 0,43 |
| Configurazioni con Sharpe **netto** > 0 | **0 su 32** |
| Sharpe netto mediano / migliore | −0,40 / −0,10 |
| Turnover annuo mediano | 55× (da 38× a 73×) |
| Fattori migliori (Sharpe lordo medio) | settore 0,38 · PCA5 0,17 · PCA3 0,16 · PCA1 0,12 |

![Equity della configurazione centrale, lorda e netta](docs/results/residual_equity.png)

Configurazione centrale (PCA3, finestra 60, entrata 1,25, filtro su κ, cioè i parametri
più vicini all'articolo originale): Sharpe lordo **0,34**, netto **−0,49**, volatilità del
4,3% annuo, turnover 68× l'anno, circa 8.600 operazioni in 16 anni.

- **Qui un segnale c'è.** A differenza del pairs trading, il ritorno alla media dei residui
  rende qualcosa prima dei costi, in modo coerente in quasi tutte le varianti. I fattori di
  settore funzionano meglio delle componenti principali. Il guadagno lordo cresce con
  regolarità dal 2011 al 2025, con una caduta marcata nel 2026.
- **Ma i costi lo cancellano.** Con circa 68 rotazioni del portafoglio l'anno, 5 bps per lato
  costano circa il 3,4% annuo, più del doppio del rendimento lordo (circa 1,5%). Il pareggio
  si avrebbe con costi intorno a **1,8 bps per lato**, accessibili solo a chi esegue in modo
  istituzionale (commissioni minime, spread stretti, esecuzione ottimizzata).
- **Il filtro su κ non cambia quasi nulla.** Con finestre di 60–120 giorni la stima di κ è
  quasi sempre sopra la soglia: è la distorsione nota dell'AR(1) su campioni corti.
- **Nessun Deflated Sharpe positivo.** Anche il migliore (Sharpe netto −0,10) è negativo. Contando
  **tutti i 176 tentativi del progetto** (144 + 32), il migliore in assoluto resta la
  configurazione di pairs trading con Sharpe 0,37. Il massimo atteso per caso sale però a
  0,55, e il Deflated Sharpe scende a **0,22**. Più tentativi si fanno, più la soglia da
  battere si alza.

### Conclusione complessiva

| | Segnale lordo | Dopo i costi | Verdetto |
|---|---|---|---|
| Pairs trading con cointegrazione | Debole e incoerente (mediana −0,04) | Mediana −0,11, migliore compatibile con il caso | **Nessun vantaggio** |
| Stat arb sui residui | Positivo in 30 configurazioni su 32 (mediana 0,24) | Tutte negative (mediana −0,40) | **Vantaggio lordo, mangiato dai costi** |

Sulle grandi azioni europee del 2010–2026 nessuna delle due strategie è sfruttabile per un
investitore con costi realistici. La seconda però mostra che il ritorno alla media dei
residui esiste. Il collo di bottiglia è l'esecuzione, non la statistica: con costi
istituzionali, o con regole che riducano il turnover (bande di non-intervento, segnali più
lenti, ribilanciamento meno frequente), varrebbe la pena riprovare. Andrebbero però contate
come nuovi tentativi, con la stessa validazione.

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
  paper.py          configurazione live pre-registrata, segnale giornaliero, P&L dai segnali
  grid.py           griglia di configurazioni (parte pura, usata da Spark e dal report)
  residual.py       stat arb sui residui (Avellaneda-Lee): fattori PCA/settore, s-score
  residual_grid.py  griglia della strategia sui residui
  lakehouse/        bronze.py, silver.py, gold.py, screening.py, research.py, validate.py,
                    paper_job.py, jobs.py
databricks.yml      Asset Bundle (target dev e prod)
resources/          schema, volume, job ETL (+ paper), job di ricerca, dashboard
dashboards/         dashboard AI/BI (JSON generato da scripts/build_dashboard.py)
scripts/            download_data.py, export_long.py, run_backtest.py, build_dashboard.py,
                    make_report.py
docs/results/       grafici, tabelle e numeri del report (generati, non modificare a mano)
tests/              63 test su dati sintetici, inclusa la pipeline su uno Spark locale
```

## Uso

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[data,dev,spark]"   # spark: serve anche Java per i test

python scripts/run_backtest.py --synthetic   # demo senza internet
python scripts/download_data.py              # prezzi reali in data/prices.parquet
python scripts/run_backtest.py               # backtest: hedge statico vs Kalman
pip install -e ".[report]" && python scripts/make_report.py   # report completo (~5 min)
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
