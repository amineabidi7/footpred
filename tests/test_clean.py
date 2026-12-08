import pandas as pd
import pytest

from footpred.data.clean import clean_matches, parse_dates


def _raw(**overrides: list) -> pd.DataFrame:
    data = {
        "Div": ["E0", "E0"],
        "Date": ["17/08/2024", "16/08/2024"],
        "HomeTeam": ["Ipswich", "Man United"],
        "AwayTeam": ["Liverpool", "Fulham"],
        "FTHG": [0, 1],
        "FTAG": [2, 0],
        "FTR": ["A", "H"],
        "B365H": [8.5, 1.6],  # bookmaker hors noyau : doit être écarté
    }
    data.update(overrides)
    return pd.DataFrame(data)


def test_parse_dates_handles_both_formats() -> None:
    out = parse_dates(pd.Series(["16/08/2024", "13/08/16"]))
    assert out.tolist() == [pd.Timestamp("2024-08-16"), pd.Timestamp("2016-08-13")]


def test_parse_dates_raises_on_unreadable_date() -> None:
    with pytest.raises(ValueError, match="illisible"):
        parse_dates(pd.Series(["16/08/2024", "pas une date"]))


def test_clean_sorts_by_date_and_renames() -> None:
    out = clean_matches(_raw(), league="E0", season_code="2425")
    assert out["home_team"].tolist() == ["Man United", "Ipswich"]
    assert out["date"].is_monotonic_increasing
    assert {"season", "league", "home_goals", "away_goals", "result"} <= set(out.columns)
    assert "B365H" not in out.columns


def test_clean_does_not_mutate_input() -> None:
    raw = _raw()
    before = raw.copy(deep=True)
    clean_matches(raw, league="E0", season_code="2425")
    pd.testing.assert_frame_equal(raw, before)


def test_clean_keeps_optional_columns_only_when_present() -> None:
    out = clean_matches(_raw(PSH=[8.2, 1.63]), league="E0", season_code="2425")
    assert "PSH" in out.columns
    assert "kickoff_time" not in out.columns


def test_clean_raises_on_missing_required_column() -> None:
    with pytest.raises(ValueError, match="obligatoires absentes"):
        clean_matches(_raw().drop(columns=["FTR"]), league="E0", season_code="2425")


def test_clean_raises_on_null_in_required_column() -> None:
    with pytest.raises(ValueError, match="valeurs vides"):
        clean_matches(_raw(FTHG=[0, None]), league="E0", season_code="2425")


def test_clean_raises_on_wrong_league() -> None:
    with pytest.raises(ValueError, match="incohérente"):
        clean_matches(_raw(), league="SP1", season_code="2425")
