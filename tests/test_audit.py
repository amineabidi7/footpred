import pandas as pd
import pytest

from footpred.data.audit import (
    check_teams_per_season,
    missing_rates,
    pinnacle_coverage,
    pinnacle_mask,
    teams_per_season,
)


def _df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "league": ["E0"] * 4,
            "season": ["2526"] * 4,
            "date": pd.to_datetime(["2025-12-01", "2025-12-02", "2026-02-01", "2026-02-02"]),
            "home_team": ["A", "C", "A", "C"],
            "away_team": ["B", "D", "B", "D"],
            "PSCH": [2.0, 1.5, None, None],
            "PSCD": [3.0, 4.0, None, None],
            "PSCA": [4.0, 6.0, None, None],
        }
    )


def test_pinnacle_mask_requires_all_three_odds() -> None:
    df = _df()
    df.loc[1, "PSCD"] = None  # une cote partielle ne compte pas
    assert pinnacle_mask(df).tolist() == [True, False, False, False]


def test_pinnacle_mask_is_false_when_columns_absent() -> None:
    df = _df().drop(columns=["PSCH", "PSCD", "PSCA"])
    assert not pinnacle_mask(df).any()


def test_pinnacle_coverage_reports_missing_window() -> None:
    cov = pinnacle_coverage(_df()).loc[("E0", "2526")]
    assert cov["matches"] == 4
    assert cov["with_pinnacle"] == 2
    assert cov["share"] == 0.5
    assert cov["first_missing"] == pd.Timestamp("2026-02-01")
    assert cov["last_missing"] == pd.Timestamp("2026-02-02")


def test_missing_rates_counts_absent_column_as_fully_missing() -> None:
    rates = missing_rates(_df(), columns=["PSCH", "HS"])
    assert rates.loc[("E0", "2526"), "PSCH"] == 0.5
    assert rates.loc[("E0", "2526"), "HS"] == 1.0  # colonne absente du DataFrame


def test_teams_per_season_counts_distinct_names() -> None:
    assert teams_per_season(_df()).loc[("E0", "2526")] == 4


def test_check_teams_detects_name_written_two_ways() -> None:
    df = _df()
    df.loc[2, "home_team"] = "A FC"  # même club, deux orthographes -> 5 noms
    with pytest.raises(ValueError, match="inattendu"):
        check_teams_per_season(df, expected=4)


def test_check_teams_passes_when_count_matches() -> None:
    check_teams_per_season(_df(), expected=4)
