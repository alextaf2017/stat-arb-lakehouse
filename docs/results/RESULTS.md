# Risultati (generati automaticamente)

Generato il 2026-12-30 da `scripts/make_report.py` su 64 titoli, 2010-01-04 → 2026-12-30 (4354 giorni). Non modificare a mano.

## Strategie di riferimento

| | Sharpe | Sharpe lordo | CAGR | Max DD | Tempo investito | Coppie-periodo |
|---|---|---|---|---|---|---|
| M2 baseline, statico | 0,12 | 0,15 | 0,1% | -2,6% | 8% | 14 |
| M2 baseline, Kalman | -0,18 | -0,15 | -0,1% | -4,1% | 11% | 14 |
| Config. live (pre-registrata) | 0,13 | 0,25 | 0,4% | -12,4% | 81% | 169 |

## Validazione del migliore dei 144

| Misura | Valore |
|---|---|
| Configurazione migliore | `formation_days=252-fdr_alpha=None-require_johansen=True-entry_z=2.5-hedge=kalman-capital=selected` |
| Sharpe | 0,38 |
| PSR (Sharpe vero > 0) | 0,94 |
| Sharpe massimo atteso per caso (N = 144 / N eff. = 107) | 0,41 / 0,39 |
| Deflated Sharpe Ratio | 0,45 / 0,47 |
| PBO (CSCV, 12870 split) | 57% |
| Sharpe mediano del migliore IS: in-sample → out-of-sample | 0,60 → -0,17 |
| Pendenza IS → OOS | -0,71 |
| Bootstrap a blocchi, IC 95% | [-0,16; 0,85] |
| Configurazioni con Sharpe > 0 | 27% |

## Famiglie di selezione (media su 12 configurazioni)

| Formazione | FDR | Johansen | Sharpe | Sharpe lordo | Coppie-periodo |
|---|---|---|---|---|---|
| 252 | nessuna | sì | 0,10 | 0,22 | 169 |
| 252 | 0.2 | sì | 0,01 | 0,07 | 58 |
| 252 | 0.05 | sì | -0,04 | -0,00 | 14 |
| 252 | 0.05 | no | -0,08 | -0,04 | 15 |
| 252 | 0.2 | no | -0,09 | -0,03 | 63 |
| 504 | nessuna | sì | -0,09 | 0,02 | 164 |
| 504 | nessuna | no | -0,10 | 0,03 | 234 |
| 504 | 0.05 | no | -0,11 | -0,07 | 20 |
| 504 | 0.05 | sì | -0,11 | -0,07 | 20 |
| 252 | nessuna | no | -0,14 | 0,00 | 251 |
| 504 | 0.2 | sì | -0,19 | -0,13 | 54 |
| 504 | 0.2 | no | -0,23 | -0,17 | 58 |

## Le 10 configurazioni migliori

| Configurazione | Sharpe | Lordo | Coppie-periodo |
|---|---|---|---|
| `formation_days=252-fdr_alpha=None-require_johansen=True-entry_z=2.5-hedge=kalman-capital=selected` | 0,38 | 0,49 | 169 |
| `formation_days=252-fdr_alpha=0.2-require_johansen=False-entry_z=2.5-hedge=kalman-capital=selected` | 0,37 | 0,43 | 63 |
| `formation_days=252-fdr_alpha=None-require_johansen=True-entry_z=2.0-hedge=kalman-capital=selected` | 0,28 | 0,40 | 169 |
| `formation_days=252-fdr_alpha=0.2-require_johansen=True-entry_z=2.5-hedge=kalman-capital=selected` | 0,27 | 0,33 | 58 |
| `formation_days=504-fdr_alpha=None-require_johansen=True-entry_z=1.5-hedge=kalman-capital=slots` | 0,26 | 0,40 | 164 |
| `formation_days=252-fdr_alpha=None-require_johansen=True-entry_z=1.5-hedge=kalman-capital=selected` | 0,21 | 0,36 | 169 |
| `formation_days=252-fdr_alpha=0.2-require_johansen=True-entry_z=2.0-hedge=kalman-capital=selected` | 0,20 | 0,26 | 58 |
| `formation_days=252-fdr_alpha=0.05-require_johansen=True-entry_z=2.5-hedge=static-capital=slots` | 0,20 | 0,23 | 14 |
| `formation_days=504-fdr_alpha=None-require_johansen=False-entry_z=1.5-hedge=kalman-capital=slots` | 0,18 | 0,34 | 234 |
| `formation_days=252-fdr_alpha=0.2-require_johansen=True-entry_z=1.5-hedge=kalman-capital=selected` | 0,18 | 0,25 | 58 |

## Strategia sui residui (Avellaneda-Lee)

32 configurazioni. Sharpe netto mediano -0,40, lordo mediano 0,24; turnover annuo mediano 55x.

Configurazione centrale (`resid-factors=pca3-window=60-entry=1.25-kappa_filter=True`): Sharpe -0,49, lordo 0,34, turnover 68x, tempo investito 100%.

| Validazione | Solo residui (32) | Tutto il progetto (176) |
|---|---|---|
| Migliore | `resid-factors=sector-window=120-entry=1.75-kappa_filter=False` | `formation_days=252-fdr_alpha=None-require_johansen=True-entry_z=2.5-hedge=kalman-capital=selected` |
| Sharpe del migliore | -0,10 | 0,37 |
| Sharpe massimo atteso per caso | 0,38 | 0,55 |
| Deflated Sharpe Ratio | 0,02 | 0,22 |
| PBO | 53% | 48% |

| Configurazione | Sharpe | Lordo | Turnover | Operazioni |
|---|---|---|---|---|
| `resid-factors=sector-window=120-entry=1.75-kappa_filter=False` | -0,10 | 0,39 | 38x | 2504 |
| `resid-factors=sector-window=120-entry=1.75-kappa_filter=True` | -0,11 | 0,38 | 39x | 2425 |
| `resid-factors=pca1-window=60-entry=1.75-kappa_filter=True` | -0,19 | 0,29 | 67x | 4152 |
| `resid-factors=sector-window=120-entry=1.25-kappa_filter=True` | -0,22 | 0,39 | 40x | 4880 |
| `resid-factors=pca1-window=60-entry=1.75-kappa_filter=False` | -0,23 | 0,25 | 67x | 4159 |
| `resid-factors=sector-window=120-entry=1.25-kappa_filter=False` | -0,25 | 0,34 | 39x | 5023 |
| `resid-factors=pca1-window=120-entry=1.25-kappa_filter=False` | -0,28 | 0,06 | 38x | 4720 |
| `resid-factors=pca1-window=60-entry=1.25-kappa_filter=True` | -0,28 | 0,26 | 63x | 8380 |
| `resid-factors=pca1-window=60-entry=1.25-kappa_filter=False` | -0,30 | 0,25 | 63x | 8381 |
| `resid-factors=pca3-window=120-entry=1.75-kappa_filter=False` | -0,32 | 0,12 | 42x | 2413 |
| `resid-factors=pca1-window=120-entry=1.25-kappa_filter=True` | -0,33 | 0,02 | 40x | 4559 |
| `resid-factors=pca3-window=120-entry=1.75-kappa_filter=True` | -0,33 | 0,12 | 42x | 2329 |
| `resid-factors=sector-window=60-entry=1.75-kappa_filter=True` | -0,35 | 0,43 | 65x | 4387 |
| `resid-factors=sector-window=60-entry=1.75-kappa_filter=False` | -0,35 | 0,43 | 65x | 4398 |
| `resid-factors=pca1-window=120-entry=1.75-kappa_filter=False` | -0,36 | -0,06 | 39x | 2435 |
| `resid-factors=pca5-window=120-entry=1.25-kappa_filter=False` | -0,40 | 0,24 | 46x | 5020 |
| `resid-factors=pca1-window=120-entry=1.75-kappa_filter=True` | -0,41 | -0,11 | 40x | 2338 |
| `resid-factors=pca5-window=120-entry=1.75-kappa_filter=False` | -0,43 | 0,12 | 45x | 2470 |
| `resid-factors=pca3-window=120-entry=1.25-kappa_filter=False` | -0,44 | 0,08 | 42x | 4849 |
| `resid-factors=pca5-window=120-entry=1.75-kappa_filter=True` | -0,45 | 0,11 | 46x | 2405 |
| `resid-factors=pca5-window=120-entry=1.25-kappa_filter=True` | -0,45 | 0,20 | 47x | 4889 |
| `resid-factors=pca3-window=120-entry=1.25-kappa_filter=True` | -0,46 | 0,08 | 43x | 4704 |
| `resid-factors=pca3-window=60-entry=1.25-kappa_filter=True` | -0,49 | 0,34 | 68x | 8625 |
| `resid-factors=pca3-window=60-entry=1.25-kappa_filter=False` | -0,51 | 0,33 | 68x | 8627 |
| `resid-factors=sector-window=60-entry=1.25-kappa_filter=True` | -0,60 | 0,33 | 64x | 8879 |
| `resid-factors=sector-window=60-entry=1.25-kappa_filter=False` | -0,61 | 0,32 | 64x | 8877 |
| `resid-factors=pca5-window=60-entry=1.25-kappa_filter=True` | -0,64 | 0,32 | 71x | 8564 |
| `resid-factors=pca3-window=60-entry=1.75-kappa_filter=True` | -0,65 | 0,10 | 70x | 4130 |
| `resid-factors=pca3-window=60-entry=1.75-kappa_filter=False` | -0,66 | 0,09 | 70x | 4136 |
| `resid-factors=pca5-window=60-entry=1.25-kappa_filter=False` | -0,66 | 0,30 | 71x | 8559 |
| `resid-factors=pca5-window=60-entry=1.75-kappa_filter=True` | -0,83 | 0,05 | 73x | 4169 |
| `resid-factors=pca5-window=60-entry=1.75-kappa_filter=False` | -0,83 | 0,04 | 73x | 4169 |
