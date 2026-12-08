"""Cotes décimales -> probabilités implicites -> probabilités démarginées."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _validate_odds(odds: ArrayLike) -> NDArray[np.float64]:
    o = np.asarray(odds, dtype=np.float64)
    if o.ndim != 2 or o.shape[1] != 3:
        raise ValueError(f"odds doit être de forme (n, 3), reçu {o.shape}")
    if not np.isfinite(o).all():
        raise ValueError("odds contient NaN ou inf")
    if (o <= 1.0).any():
        raise ValueError("une cote décimale doit être > 1")
    return o


def implied_probabilities(odds: ArrayLike) -> NDArray[np.float64]:
    """1 / cote. Somme > 1 par ligne : l'excédent est la marge du bookmaker."""
    return 1.0 / _validate_odds(odds)


def overround(odds: ArrayLike) -> NDArray[np.float64]:
    """Marge par match : somme des probabilités implicites - 1 (ex. 0,028 = 2,8 %)."""
    return implied_probabilities(odds).sum(axis=1) - 1.0


def remove_margin_proportional(odds: ArrayLike) -> NDArray[np.float64]:
    """Démarginage proportionnel : divise chaque probabilité implicite par leur somme.

    Hypothèse (simpliste) : la marge est répartie proportionnellement sur les 3 issues.
    Elle ignore le biais favori/outsider, que Power et Shin corrigent (étape 2.1).
    """
    implied = implied_probabilities(odds)
    return implied / implied.sum(axis=1, keepdims=True)
