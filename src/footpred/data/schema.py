"""Contrat de données : schéma pandera de la sortie de clean_matches."""

import pandas as pd
import pandera.pandas as pa

LEAGUES = ("E0", "SP1")
ODDS_COLUMNS = ["PSH", "PSD", "PSA", "PSCH", "PSCD", "PSCA"]
STAT_COLUMNS = ["HS", "AS", "HST", "AST"]
# Plafond de sanité (pas une règle de foot) : au-delà, on suspecte une erreur de saisie.
MAX_GOALS = 15


def _result_matches_goals(df: pd.DataFrame) -> pd.Series:
    expected = (df["home_goals"] - df["away_goals"]).map(
        lambda d: "H" if d > 0 else "A" if d < 0 else "D"
    )
    return df["result"] == expected


def _is_sorted_by_date(df: pd.DataFrame) -> bool:
    return bool(df["date"].is_monotonic_increasing)


MATCH_SCHEMA = pa.DataFrameSchema(
    columns={
        "season": pa.Column(str, pa.Check.str_matches(r"^\d{4}$")),
        "league": pa.Column(str, pa.Check.isin(LEAGUES)),
        "date": pa.Column(pa.DateTime),
        "home_team": pa.Column(str, pa.Check.str_length(min_value=1)),
        "away_team": pa.Column(str, pa.Check.str_length(min_value=1)),
        "home_goals": pa.Column(int, pa.Check.in_range(0, MAX_GOALS)),
        "away_goals": pa.Column(int, pa.Check.in_range(0, MAX_GOALS)),
        "result": pa.Column(str, pa.Check.isin(["H", "D", "A"])),
        # Optionnelles : absentes de certaines saisons, ou partiellement vides
        "kickoff_time": pa.Column(
            str, pa.Check.str_matches(r"^\d{2}:\d{2}$"), required=False, nullable=True
        ),
        **{
            col: pa.Column(float, pa.Check.gt(1.0), required=False, nullable=True)
            for col in ODDS_COLUMNS  # cote décimale <= 1 = impossible
        },
        **{
            # Un tir est un entier ; Int64 accepte les manquants ; coerce échoue si non entier.
            col: pa.Column(
                pd.Int64Dtype(), pa.Check.ge(0), required=False, nullable=True, coerce=True
            )
            for col in STAT_COLUMNS
        },
    },
    checks=[
        pa.Check(_result_matches_goals, error="result incohérent avec les buts"),
        pa.Check(
            lambda df: df["home_team"] != df["away_team"],
            error="une équipe ne joue pas contre elle-même",
        ),
        pa.Check(
            lambda df: ~df.duplicated(["season", "league", "home_team", "away_team"]),
            error="match en double (même saison, ligue, domicile, extérieur)",
        ),
        pa.Check(_is_sorted_by_date, error="dates non croissantes"),
    ],
    strict=False,  # colonnes inattendues tolérées ; les obligatoires restent exigées
    coerce=False,  # pas de conversion silencieuse : un mauvais type est une erreur
)


def validate_matches(df: pd.DataFrame) -> pd.DataFrame:
    """Valide df et le renvoie. Lève pandera SchemaErrors listant TOUTES les violations."""
    return MATCH_SCHEMA.validate(df, lazy=True)
