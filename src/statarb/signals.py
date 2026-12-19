"""Dallo z-score dello spread alla posizione (+1 long spread, -1 short spread, 0 flat).

Long spread  = long y, short beta*x  (si apre quando lo spread è troppo BASSO: z < -entry)
Short spread = short y, long beta*x  (si apre quando lo spread è troppo ALTO:  z > +entry)

Regole (macchina a stati, decisione alla chiusura del giorno t):
  * da flat: si entra se |z| >= entry_z (ma non oltre lo stop);
  * in posizione: si esce se lo spread è rientrato (|z| <= exit_z o ha cambiato segno)
    oppure se |z| >= stop_z (stop loss: la relazione potrebbe essersi rotta);
  * dopo uno stop si resta flat finché |z| non torna sotto entry_z, per non rientrare
    subito nella stessa divergenza.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def zscore_positions(
    z: pd.Series,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    stop_z: float = 4.0,
) -> pd.Series:
    """Posizione decisa a fine giornata t in funzione di z_t (e della posizione a t-1)."""
    if not 0 <= exit_z < entry_z < stop_z:
        raise ValueError("serve 0 <= exit_z < entry_z < stop_z")
    zv = z.to_numpy(dtype=float)
    pos = np.zeros(zv.size)
    current = 0.0
    cooldown = False
    for i, zi in enumerate(zv):
        if np.isnan(zi):
            current = 0.0
        elif current == 0.0:
            if cooldown and abs(zi) < entry_z:
                cooldown = False
            if not cooldown and entry_z <= abs(zi) < stop_z:
                current = -np.sign(zi)
        else:
            if abs(zi) >= stop_z:
                current, cooldown = 0.0, True
            elif abs(zi) <= exit_z or np.sign(zi) == current:
                # np.sign(zi) == current: z ha attraversato lo zero (es. long con z > 0)
                current = 0.0
        pos[i] = current
    return pd.Series(pos, index=z.index, name="position")


def pair_weights(position: pd.Series, beta: pd.Series, y: str, x: str) -> pd.DataFrame:
    """Pesi sulle due gambe con esposizione lorda = |position|.

    w_y = pos / (1 + |beta|),  w_x = -pos * beta / (1 + |beta|)
    """
    scale = 1.0 + beta.abs()
    return pd.DataFrame({y: position / scale, x: -position * beta / scale}, index=position.index)
