import pandas as pd
import pandera.pandas as pa
import pytest

from footpred.data.clean import clean_matches
from footpred.data.schema import validate_matches


def _valid() -> pd.DataFrame:
    raw = pd.DataFrame(
        {
            "Div": ["E0", "E0"],
            "Date": ["16/08/2024", "17/08/2024"],
            "HomeTeam": ["Man United", "Ipswich"],
            "AwayTeam": ["Fulham", "Liverpool"],
            "FTHG": [1, 0],
            "FTAG": [0, 2],
            "FTR": ["H", "A"],
            "PSH": [1.68, 8.6],
        }
    )
    return clean_matches(raw, league="E0", season_code="2425")


def test_clean_output_passes_schema() -> None:
    validate_matches(_valid())


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("home_goals", -1),  # buts négatifs
        ("result", "X"),  # résultat hors H/D/A
        ("league", "FR1"),  # ligue hors périmètre
        ("PSH", 1.0),  # cote décimale <= 1
    ],
)
def test_invalid_value_is_rejected(column: str, value: object) -> None:
    df = _valid()
    df.loc[0, column] = value
    with pytest.raises(pa.errors.SchemaErrors):
        validate_matches(df)


def test_result_inconsistent_with_goals_is_rejected() -> None:
    df = _valid()
    df.loc[0, "result"] = "A"  # 1-0 déclaré victoire extérieur
    with pytest.raises(pa.errors.SchemaErrors, match="incoh"):
        validate_matches(df)


def test_team_playing_itself_is_rejected() -> None:
    df = _valid()
    df.loc[0, "away_team"] = df.loc[0, "home_team"]
    with pytest.raises(pa.errors.SchemaErrors, match="contre elle"):
        validate_matches(df)


def test_duplicate_fixture_is_rejected() -> None:
    df = pd.concat([_valid(), _valid().iloc[[0]]], ignore_index=True)
    with pytest.raises(pa.errors.SchemaErrors):
        validate_matches(df)


def test_unsorted_dates_are_rejected() -> None:
    df = _valid().iloc[::-1].reset_index(drop=True)
    with pytest.raises(pa.errors.SchemaErrors, match="non croissantes"):
        validate_matches(df)


def test_missing_required_column_is_rejected() -> None:
    with pytest.raises(pa.errors.SchemaErrors):
        validate_matches(_valid().drop(columns=["result"]))
