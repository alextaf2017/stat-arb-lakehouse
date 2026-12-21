"""Universo di titoli e parametri di default.

Le coppie si cercano solo DENTRO lo stesso settore: riduce il numero di test (e quindi i
falsi positivi) e dà alle coppie una giustificazione economica, non solo statistica.

Attenzione: l'universo è composto da grandi titoli europei quotati oggi. Usarlo su tutto
lo storico introduce survivorship bias (i titoli usciti dal mercato non ci sono): è un
limite noto, discusso nel README.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

SECTORS: dict[str, list[str]] = {
    "banche": [
        "BNP.PA",
        "GLE.PA",
        "ACA.PA",
        "ISP.MI",
        "UCG.MI",
        "SAN.MC",
        "BBVA.MC",
        "INGA.AS",
        "DBK.DE",
        "CBK.DE",
        "KBC.BR",
    ],
    "assicurazioni": ["ALV.DE", "MUV2.DE", "CS.PA", "G.MI", "AGS.BR", "HNR1.DE"],
    "energia": ["TTE.PA", "ENI.MI", "REP.MC", "GALP.LS"],
    "utility": ["ENEL.MI", "IBE.MC", "ENGI.PA", "EOAN.DE", "RWE.DE", "SRG.MI", "TRN.MI"],
    "auto": ["BMW.DE", "MBG.DE", "VOW3.DE", "STLAM.MI", "RNO.PA"],
    "lusso": ["MC.PA", "KER.PA", "RMS.PA", "CDI.PA", "MONC.MI"],
    "beni_di_consumo": ["OR.PA", "BN.PA", "RI.PA", "HEIA.AS", "ABI.BR", "BEI.DE", "HEN3.DE"],
    "telecomunicazioni": ["DTE.DE", "ORA.PA", "TEF.MC", "KPN.AS"],
    "industriali": ["SIE.DE", "SU.PA", "AIR.PA", "SAF.PA", "DG.PA", "SGO.PA", "PRY.MI"],
    "chimica": ["BAS.DE", "AI.PA", "AKZA.AS", "SY1.DE"],
    "semiconduttori": ["ASML.AS", "IFX.DE", "STMMI.MI", "ASM.AS"],
}


def universe_tickers() -> list[str]:
    """Tutti i ticker dell'universo, senza duplicati, in ordine stabile."""
    seen: dict[str, None] = {}
    for tickers in SECTORS.values():
        for t in tickers:
            seen[t] = None
    return list(seen)


def sector_of() -> dict[str, str]:
    """Mappa ticker -> settore."""
    return {t: s for s, tickers in SECTORS.items() for t in tickers}


@dataclass(frozen=True)
class StrategyParams:
    """Parametri della strategia (protocollo formazione/trading, Gatev et al. 2006)."""

    formation_days: int = 252  # finestra su cui si selezionano le coppie
    trading_days: int = 126  # finestra in cui si tradano, poi si riseleziona
    # Soglia Benjamini-Hochberg sui p-value di cointegrazione; None = nessuna correzione
    # per test multipli (p < 0.05 su ogni coppia, utile come termine di confronto).
    fdr_alpha: float | None = 0.05
    require_johansen: bool = True  # conferma con il test di Johansen
    min_half_life: float = 2.0  # giorni: sotto è quasi sempre rumore/microstruttura
    max_half_life: float = 60.0  # giorni: sopra il ritorno alla media è troppo lento
    max_pairs: int = 10  # coppie tradate contemporaneamente
    # Capitale per coppia: "slots" = 1/max_pairs (fisso, il resto resta liquido);
    # "selected" = 1/(coppie selezionate nel periodo), tutto il capitale sulle coppie.
    capital: Literal["slots", "selected"] = "slots"
    entry_z: float = 2.0
    exit_z: float = 0.5
    stop_z: float = 4.0
    kalman_q_beta: float = 1e-6  # varianza giornaliera del random walk di beta
    cost_bps: float = 5.0  # costo per unità scambiata, per lato
    borrow_bps_annual: float = 50.0  # costo annuo del prestito titoli sulla gamba short
    execution_lag: int = 1  # giorni tra decisione (chiusura t) ed esecuzione
