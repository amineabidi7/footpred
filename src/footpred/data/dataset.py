"""Assemblage du dataset propre : raw/*.csv -> un seul Parquet validé."""

from pathlib import Path

import pandas as pd

from footpred.data.clean import clean_matches
from footpred.data.schema import validate_matches


def assert_seasons_do_not_overlap(df: pd.DataFrame) -> None:
    """Dans chaque ligue, une saison doit finir avant que la suivante ne commence.

    Un chevauchement trahit une date mal parsée ou une saison mal étiquetée :
    c'est du leakage temporel potentiel, donc on arrête le pipeline.
    """
    for league, group in df.groupby("league"):
        bounds = group.groupby("season")["date"].agg(["min", "max"]).sort_index()
        # Les codes de saison ("1617" < "1718") se trient dans l'ordre chronologique
        ends = bounds["max"].iloc[:-1].to_numpy()
        starts = bounds["min"].iloc[1:].to_numpy()
        if (ends >= starts).any():
            raise ValueError(f"saisons qui se chevauchent dans {league}:\n{bounds}")


def build_clean_dataset(raw_dir: Path) -> pd.DataFrame:
    """Lit tous les CSV de raw_dir (nommés {ligue}_{saison}.csv), nettoie, valide, concatène.

    Tri global par (date, ligue, équipe à domicile) : déterministe. Les matchs d'un même
    jour ne sont PAS ordonnés par l'heure (absente avant 2019/20) : les features devront
    les traiter comme simultanés (règle 3.3.1).
    """
    paths = sorted(raw_dir.glob("*.csv"))
    if not paths:
        raise FileNotFoundError(f"aucun CSV dans {raw_dir}")

    frames = []
    for path in paths:
        league, season = path.stem.split("_")
        frames.append(clean_matches(pd.read_csv(path), league=league, season_code=season))

    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values(["date", "league", "home_team"], kind="stable").reset_index(drop=True)
    assert_seasons_do_not_overlap(df)
    return validate_matches(df)


def write_clean_dataset(raw_dir: Path, out_path: Path) -> pd.DataFrame:
    """Construit le dataset et l'écrit en Parquet. Renvoie le DataFrame écrit."""
    df = build_clean_dataset(raw_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    return df
