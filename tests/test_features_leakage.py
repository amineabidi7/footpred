"""Les deux tests anti-fuite OBLIGATOIRES (CLAUDE.md 3.3) : une étape de features n'est pas
terminée tant qu'ils ne passent pas. Jeu synthétique : 2 ligues, 3 saisons, matchs d'un même
jour (dont des équipes en double), une équipe qui part et une qui arrive entre saisons."""

from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from footpred.features.build import build_features
from footpred.features.elo import FEATURE_COLUMNS

SEASONS = {"1617": 2016, "1718": 2017, "1819": 2018}
TEAMS = {
    "E0": {"1617": list("ABCDEF"), "1718": list("ABCDEG"), "1819": list("ABCDGH")},
    "SP1": {"1617": list("WXYZ"), "1718": list("WXYZ"), "1819": list("WXYV")},
}


def _synthetic(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for league, by_season in TEAMS.items():
        for season, teams in by_season.items():
            start = pd.Timestamp(SEASONS[season], 8, 15)
            for i, (home, away) in enumerate(combinations(teams, 2)):
                rows.append(
                    {
                        "league": league,
                        "season": season,
                        "date": start + pd.Timedelta(days=3 * (i // 2)),  # 2 matchs par jour
                        "home_team": home,
                        "away_team": away,
                        "home_goals": int(rng.poisson(1.5)),
                        "away_goals": int(rng.poisson(1.1)),
                    }
                )
    df = pd.DataFrame(rows)
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)  # ordre mélangé


def test_future_perturbation_does_not_change_features() -> None:
    """Randomiser tous les résultats datés >= M ne change PAS les features de M."""
    df = _synthetic()
    base = build_features(df)
    rng = np.random.default_rng(123)

    for idx in df.index[::7]:  # un échantillon de matchs de test
        m_date = df.loc[idx, "date"]
        perturbed = df.copy()
        future = perturbed["date"] >= m_date  # le jour de M et tout ce qui suit
        perturbed.loc[future, ["home_goals", "away_goals"]] = rng.integers(
            0, 7, size=(int(future.sum()), 2)
        )
        after = build_features(perturbed)
        pd.testing.assert_series_equal(
            base.loc[idx], after.loc[idx], check_exact=True, check_names=False
        )


def test_the_perturbation_test_is_sensitive() -> None:
    """Garde-fou : changer le PASSÉ doit, lui, changer les features futures (test non vide)."""
    df = _synthetic()
    base = build_features(df)
    perturbed = df.copy()
    first_day = perturbed["date"] == perturbed["date"].min()
    perturbed.loc[first_day, "home_goals"] += 4  # scores très différents
    after = build_features(perturbed)
    later = df["date"] > df["date"].min()
    assert not np.allclose(base[later].to_numpy(), after[later].to_numpy())


def test_batch_equals_as_of_match_by_match() -> None:
    """Features en lot == features recalculées avec as_of, où le futur est mis à NaN."""
    df = _synthetic()
    batch = build_features(df)

    for day in sorted(df["date"].unique()):
        day = pd.Timestamp(day)
        hidden = df.copy()
        future = hidden["date"] >= day
        hidden.loc[future, ["home_goals", "away_goals"]] = np.nan  # s'ils étaient lus : erreur

        as_of = build_features(hidden, as_of=day)

        on_day = df.index[df["date"] == day]
        assert set(as_of.index) == set(on_day)
        pd.testing.assert_frame_equal(
            as_of[FEATURE_COLUMNS].sort_index(),
            batch.loc[on_day, FEATURE_COLUMNS].sort_index(),
            check_exact=True,
        )


def test_as_of_with_missing_history_goals_raises() -> None:
    df = _synthetic()
    day = pd.Timestamp(sorted(df["date"].unique())[3])
    df.loc[df["date"] < day, "home_goals"] = np.nan  # trou dans le passé : doit être signalé
    with pytest.raises(ValueError, match="buts manquants"):
        build_features(df, as_of=day)


def test_as_of_with_no_match_on_that_date_raises() -> None:
    with pytest.raises(ValueError, match="aucun match"):
        build_features(_synthetic(), as_of=pd.Timestamp("2000-01-01"))


def test_shuffled_input_gives_same_features() -> None:
    df = _synthetic()
    shuffled = df.sample(frac=1, random_state=99)
    pd.testing.assert_frame_equal(
        build_features(df).sort_index(), build_features(shuffled).sort_index(), check_exact=True
    )
