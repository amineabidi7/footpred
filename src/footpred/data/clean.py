"""Nettoyage pur : DataFrame brut football-data -> DataFrame propre (sans I/O)."""

import pandas as pd

REQUIRED_COLUMNS = ["Div", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]
# Optionnelles : absentes de certaines saisons (ex. Time avant 2019/20). Audit détaillé en 1.3.
OPTIONAL_COLUMNS = [
    "Time",
    "PSH", "PSD", "PSA",
    "PSCH", "PSCD", "PSCA",
    "HS", "AS", "HST", "AST",
]  # fmt: skip

DATE_FORMATS = ("%d/%m/%Y", "%d/%m/%y")


def parse_dates(raw_dates: pd.Series) -> pd.Series:
    """Parse des dates dd/mm/yyyy ou dd/mm/yy (formats mélangés selon les saisons).

    Lève ValueError si UNE date n'entre dans aucun format : on n'introduit jamais
    de NaT, qui placerait silencieusement un match au mauvais endroit du temps.
    """
    text = raw_dates.astype("string").str.strip()
    parsed = pd.Series(pd.NaT, index=text.index, dtype="datetime64[ns]")
    for fmt in DATE_FORMATS:
        todo = parsed.isna()
        parsed.loc[todo] = pd.to_datetime(text[todo], format=fmt, errors="coerce")
    bad = parsed.isna()
    if bad.any():
        examples = text[bad].head(5).tolist()
        raise ValueError(f"{int(bad.sum())} date(s) illisible(s), ex. {examples}")
    return parsed


def clean_matches(raw: pd.DataFrame, league: str, season_code: str) -> pd.DataFrame:
    """Fonction pure : sélectionne le noyau, type les colonnes, trie par date.

    Ne modifie pas `raw`. Lève ValueError si une colonne obligatoire manque ou
    contient une valeur vide.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"colonnes obligatoires absentes : {missing}")

    keep = REQUIRED_COLUMNS + [c for c in OPTIONAL_COLUMNS if c in raw.columns]
    df = raw[keep].copy()

    nulls = df[REQUIRED_COLUMNS].isna().sum()
    nulls = nulls[nulls > 0]
    if not nulls.empty:
        raise ValueError(f"valeurs vides dans des colonnes obligatoires : {nulls.to_dict()}")

    df["Date"] = parse_dates(df["Date"])
    for col in ("HomeTeam", "AwayTeam", "FTR"):
        df[col] = df[col].astype("string").str.strip()
    df["FTHG"] = df["FTHG"].astype("int64")
    df["FTAG"] = df["FTAG"].astype("int64")

    df.insert(0, "season", season_code)
    df = df.rename(
        columns={
            "Div": "league",
            "Date": "date",
            "Time": "kickoff_time",
            "HomeTeam": "home_team",
            "AwayTeam": "away_team",
            "FTHG": "home_goals",
            "FTAG": "away_goals",
            "FTR": "result",
        }
    )
    if (df["league"] != league).any():
        raise ValueError(f"colonne Div incohérente avec la ligue attendue {league!r}")

    # Tri stable : l'ordre d'origine départage les matchs du même jour
    return df.sort_values("date", kind="stable").reset_index(drop=True)
