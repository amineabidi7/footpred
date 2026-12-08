"""Découpage walk-forward : on s'entraîne sur le passé, on teste sur le futur. Jamais l'inverse."""

from collections.abc import Iterator
from typing import NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray


class Fold(NamedTuple):
    test_season: str
    train_idx: NDArray[np.intp]  # positions (iloc) dans le DataFrame fourni
    test_idx: NDArray[np.intp]


def walk_forward_splits(
    df: pd.DataFrame,
    min_train_seasons: int = 3,
    window_seasons: int | None = None,
    embargo_days: int = 0,
) -> Iterator[Fold]:
    """Un pli par saison de test, à partir de la (min_train_seasons + 1)-ième saison.

    - Fenêtre croissante par défaut ; `window_seasons=N` ne garde que les N saisons précédentes.
    - `embargo_days=K` retire de l'entraînement les matchs des K derniers jours avant le
      début du test (utile si des features d'un match de test recouvrent la frontière).
    - Les deux ligues sont regroupées : une saison de test contient PL et Liga.

    Défense en profondeur : si une date d'entraînement atteint le premier jour du test
    (saison mal étiquetée, date erronée), on lève ValueError plutôt que de laisser fuiter.
    Les saisons se trient par leur code ("1617" < "1718"). Renvoie des positions (iloc).
    """
    if min_train_seasons < 1:
        raise ValueError("min_train_seasons doit être >= 1")
    if window_seasons is not None and window_seasons < 1:
        raise ValueError("window_seasons doit être >= 1")
    if embargo_days < 0:
        raise ValueError("embargo_days doit être >= 0")
    missing = {"season", "date"} - set(df.columns)
    if missing:
        raise ValueError(f"colonnes absentes : {sorted(missing)}")

    seasons = sorted(df["season"].unique())
    if len(seasons) <= min_train_seasons:
        raise ValueError(
            f"{len(seasons)} saisons : pas assez pour min_train_seasons={min_train_seasons}"
        )

    season_col = df["season"].to_numpy()
    dates = df["date"].to_numpy()

    for i in range(min_train_seasons, len(seasons)):
        test_season = seasons[i]
        first_train = 0 if window_seasons is None else max(0, i - window_seasons)
        train_mask = np.isin(season_col, seasons[first_train:i])
        test_mask = season_col == test_season

        test_start = pd.Timestamp(dates[test_mask].min())
        if embargo_days:
            train_mask &= dates < (test_start - pd.Timedelta(days=embargo_days)).to_datetime64()

        if train_mask.any() and pd.Timestamp(dates[train_mask].max()) >= test_start:
            raise ValueError(
                f"fuite temporelle : l'entraînement atteint {dates[train_mask].max()} "
                f"alors que le test {test_season} commence le {test_start.date()}"
            )
        yield Fold(test_season, np.flatnonzero(train_mask), np.flatnonzero(test_mask))
