"""Elo : cas calculés à la main (valeurs en commentaire)."""

import pandas as pd
import pytest

from footpred.features.build import build_features
from footpred.features.elo import (
    EloConfig,
    expected_home_score,
    goal_multiplier,
    previous_season,
)

NO_HA = EloConfig(home_advantage=0.0)  # simplifie les calculs à la main


def _matches(rows: list[tuple]) -> pd.DataFrame:
    """rows : (date, season, home, away, home_goals, away_goals)."""
    return pd.DataFrame(
        [
            {
                "league": "E0",
                "date": pd.Timestamp(d),
                "season": s,
                "home_team": h,
                "away_team": a,
                "home_goals": hg,
                "away_goals": ag,
            }
            for d, s, h, a, hg, ag in rows
        ]
    )


def test_expected_score_is_half_for_equal_teams_without_home_advantage() -> None:
    assert expected_home_score(1500, 1500, 0) == pytest.approx(0.5)


def test_expected_score_with_home_advantage() -> None:
    # 1 / (1 + 10^(-100/400)) = 0.640065
    assert expected_home_score(1500, 1500, 100) == pytest.approx(0.640065, abs=1e-6)


def test_expected_score_400_points_apart_is_about_91_percent() -> None:
    assert expected_home_score(1900, 1500, 0) == pytest.approx(10 / 11)  # 0.909


@pytest.mark.parametrize(("diff", "expected"), [(0, 1), (1, 1), (2, 1.5), (3, 1.75), (4, 1.875)])
def test_goal_multiplier(diff: int, expected: float) -> None:
    assert goal_multiplier(diff) == pytest.approx(expected)
    assert goal_multiplier(-diff) == pytest.approx(expected)  # symétrique


def test_previous_season() -> None:
    assert previous_season("1718") == "1617"
    assert previous_season("0001") == "9900"


def test_one_nil_win_moves_ten_points_without_home_advantage() -> None:
    # 1500 vs 1500, E = 0.5, K = 20, G = 1 : +20 * 0.5 = +10 / -10
    m = _matches([("2016-08-13", "1617", "A", "B", 1, 0), ("2016-08-20", "1617", "A", "C", 0, 0)])
    f = build_features(m, elo=NO_HA)
    assert f.loc[1, "elo_home"] == pytest.approx(1510.0)  # A après sa victoire
    assert f.loc[1, "elo_away"] == pytest.approx(1500.0)  # C, jamais joué
    assert f.loc[1, "elo_diff"] == pytest.approx(10.0)


def test_home_advantage_reduces_the_gain_of_a_home_win() -> None:
    # E = 0.640065, gain = 20 * (1 - 0.640065) = 7.1987
    m = _matches([("2016-08-13", "1617", "A", "B", 1, 0), ("2016-08-20", "1617", "A", "C", 0, 0)])
    f = build_features(m, elo=EloConfig(home_advantage=100.0))
    assert f.loc[1, "elo_home"] == pytest.approx(1500 + 7.1987, abs=1e-3)


def test_big_win_counts_more_and_a_draw_between_equals_changes_nothing() -> None:
    m = _matches(
        [
            ("2016-08-13", "1617", "A", "B", 3, 0),  # G = 1.75 : +17.5
            ("2016-08-13", "1617", "C", "D", 1, 1),  # nul entre égaux : 0
            ("2016-08-20", "1617", "A", "C", 0, 0),
        ]
    )
    f = build_features(m, elo=NO_HA)
    assert f.loc[2, "elo_home"] == pytest.approx(1517.5)
    assert f.loc[2, "elo_away"] == pytest.approx(1500.0)


def test_updates_are_zero_sum_within_a_season() -> None:
    m = _matches(
        [
            ("2016-08-13", "1617", "A", "B", 2, 1),
            ("2016-08-13", "1617", "C", "D", 0, 3),
            ("2016-08-20", "1617", "A", "C", 1, 1),
            ("2016-08-20", "1617", "B", "D", 4, 0),
            ("2016-08-27", "1617", "A", "D", 0, 0),  # journée finale : on lit les 4 ratings
            ("2016-08-27", "1617", "B", "C", 0, 0),
        ]
    )
    f = build_features(m, elo=EloConfig(home_advantage=65.0))
    final_day = f.loc[[4, 5]]
    total = final_day["elo_home"].sum() + final_day["elo_away"].sum()
    assert total == pytest.approx(4 * 1500.0)  # Elo ne crée ni ne détruit de points


def test_same_day_matches_do_not_see_each_other() -> None:
    """Équipe en double le même jour (donnée suspecte) : les deux lignes voient l'état d'avant."""
    m = _matches(
        [
            ("2016-08-13", "1617", "A", "B", 1, 0),
            ("2016-08-13", "1617", "A", "C", 1, 0),  # A rejoue le même jour
        ]
    )
    f = build_features(m, elo=NO_HA)
    assert f.loc[0, "elo_home"] == pytest.approx(1500.0)
    assert f.loc[1, "elo_home"] == pytest.approx(1500.0)  # PAS 1510


def test_row_order_within_a_day_is_irrelevant() -> None:
    rows = [
        ("2016-08-13", "1617", "A", "B", 1, 0),
        ("2016-08-13", "1617", "C", "D", 2, 2),
        ("2016-08-20", "1617", "A", "C", 0, 1),
    ]
    forward = build_features(_matches(rows), elo=NO_HA)
    backward = build_features(_matches(rows[::-1]).reset_index(drop=True), elo=NO_HA)
    # la ligne 2 de `forward` est la ligne 0 de `backward`
    assert forward.loc[2].tolist() == pytest.approx(backward.loc[0].tolist())


def test_season_change_regresses_towards_the_mean() -> None:
    m = _matches(
        [
            ("2016-08-13", "1617", "A", "B", 1, 0),  # A 1510, B 1490
            ("2017-08-12", "1718", "A", "B", 0, 0),
        ]
    )
    f = build_features(m, elo=NO_HA)
    assert f.loc[1, "elo_home"] == pytest.approx(1500 + 0.75 * 10)  # 1507.5
    assert f.loc[1, "elo_away"] == pytest.approx(1500 - 0.75 * 10)  # 1492.5


def test_promoted_team_starts_below_the_mean_and_first_season_starts_at_the_mean() -> None:
    m = _matches(
        [
            ("2016-08-13", "1617", "A", "B", 0, 0),
            ("2017-08-12", "1718", "A", "NEW", 0, 0),  # NEW n'a pas joué en 1617
        ]
    )
    f = build_features(m, elo=NO_HA)
    assert f.loc[0, "elo_away"] == pytest.approx(1500.0)  # 1re saison : tout le monde à 1500
    assert f.loc[1, "elo_away"] == pytest.approx(1450.0)  # promu


def test_team_absent_for_a_season_returns_as_promoted() -> None:
    m = _matches(
        [
            ("2016-08-13", "1617", "A", "B", 3, 0),  # B tombe à 1482.5 (G = 1.75)
            ("2017-08-12", "1718", "A", "C", 0, 0),  # B absent en 1718
            ("2018-08-11", "1819", "A", "B", 0, 0),  # B revient
        ]
    )
    f = build_features(m, elo=NO_HA)
    assert f.loc[2, "elo_away"] == pytest.approx(1450.0)  # rating « promu », pas l'ancien
