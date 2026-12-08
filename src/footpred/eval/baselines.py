"""Baselines sans modèle : le plancher que tout modèle doit battre."""

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from footpred.eval.metrics import N_CLASSES, RESULT_ORDER


def uniform_baseline(n: int) -> NDArray[np.float64]:
    """1/3 pour chaque issue."""
    return np.full((n, N_CLASSES), 1.0 / N_CLASSES)


def frequency_baseline(df: pd.DataFrame) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Fréquences historiques H/D/A de la ligue, calculées sur les saisons STRICTEMENT antérieures.

    Anti-fuite : un match de la saison s n'utilise jamais un résultat de la saison s ni d'une
    saison ultérieure. Les codes de saison ("1617" < "1718") se trient chronologiquement.

    Renvoie (probs, available). Pour la première saison de chaque ligue il n'y a pas
    d'historique : available = False et la ligne de probs est NaN, à exclure de l'évaluation.
    L'index de df doit être unique.
    """
    probs = np.full((len(df), N_CLASSES), np.nan)
    available = np.zeros(len(df), dtype=bool)
    positions = pd.Series(np.arange(len(df)), index=df.index)

    for _, league_df in df.groupby("league"):
        seasons = sorted(league_df["season"].unique())
        for i, season in enumerate(seasons):
            if i == 0:
                continue
            past = league_df[league_df["season"].isin(seasons[:i])]
            freq = past["result"].value_counts(normalize=True).reindex(RESULT_ORDER).fillna(0.0)
            rows = positions[league_df.index[league_df["season"] == season]].to_numpy()
            probs[rows] = freq.to_numpy()
            available[rows] = True
    return probs, available
