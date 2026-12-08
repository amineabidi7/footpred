"""Audit du dataset propre : trous dans les cotes, cohérence des équipes."""

import pandas as pd

PINNACLE_OPENING = ["PSH", "PSD", "PSA"]
PINNACLE_CLOSING = ["PSCH", "PSCD", "PSCA"]
AUDITED_COLUMNS = [*PINNACLE_OPENING, *PINNACLE_CLOSING, "HS", "AS", "HST", "AST", "kickoff_time"]


def missing_rates(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Part de valeurs vides par (ligue, saison) et par colonne.

    Une colonne absente du DataFrame compte pour 100 % vide : sinon l'audit
    ne verrait pas qu'elle a disparu.
    """
    columns = AUDITED_COLUMNS if columns is None else columns
    present = df.reindex(columns=columns)  # colonnes absentes -> NaN
    return present.isna().groupby([df["league"], df["season"]]).mean().round(3)


def pinnacle_mask(df: pd.DataFrame, closing: bool = True) -> pd.Series:
    """True si les 3 cotes Pinnacle (1/N/2) sont présentes. Base du benchmark (étape 1.6).

    On exige les 3 cotes : une cote partielle ne permet pas de calculer des
    probabilités implicites démarginées.
    """
    cols = PINNACLE_CLOSING if closing else PINNACLE_OPENING
    present = df.reindex(columns=cols)
    return present.notna().all(axis=1)


def pinnacle_coverage(df: pd.DataFrame, closing: bool = True) -> pd.DataFrame:
    """Par (ligue, saison) : nb de matchs, nb avec Pinnacle, part, dates des matchs sans."""
    mask = pinnacle_mask(df, closing=closing)
    rows = []
    for (league, season), g in df.groupby(["league", "season"]):
        m = mask.loc[g.index]
        missing_dates = g.loc[~m, "date"]
        rows.append(
            {
                "league": league,
                "season": season,
                "matches": len(g),
                "with_pinnacle": int(m.sum()),
                "share": round(float(m.mean()), 3),
                "first_missing": missing_dates.min() if len(missing_dates) else pd.NaT,
                "last_missing": missing_dates.max() if len(missing_dates) else pd.NaT,
            }
        )
    return pd.DataFrame(rows).set_index(["league", "season"])


def teams_per_season(df: pd.DataFrame) -> pd.Series:
    """Nombre de noms d'équipes distincts par (ligue, saison)."""
    teams = pd.concat(
        [
            df[["league", "season", "home_team"]].rename(columns={"home_team": "team"}),
            df[["league", "season", "away_team"]].rename(columns={"away_team": "team"}),
        ]
    )
    return teams.groupby(["league", "season"])["team"].nunique()


def check_teams_per_season(df: pd.DataFrame, expected: int = 20) -> None:
    """Lève ValueError si une saison n'a pas `expected` équipes.

    Un nom écrit de deux façons gonfle ce nombre au-dessus de 20 : c'est le
    signal d'une normalisation de noms à faire.
    """
    counts = teams_per_season(df)
    bad = counts[counts != expected]
    if not bad.empty:
        raise ValueError(f"nombre d'équipes inattendu (attendu {expected}):\n{bad}")
