"""Rating Elo par équipe, sans fuite : un match ne voit que les JOURS strictement antérieurs.

Valeurs par défaut = valeurs de départ conventionnelles, NON optimisées sur ces données.
Elles devront être choisies sur les plis d'entraînement uniquement (jamais sur le test).
"""

from dataclasses import dataclass

import pandas as pd

REQUIRED_COLUMNS = ["league", "season", "date", "home_team", "away_team"]
GOAL_COLUMNS = ["home_goals", "away_goals"]
FEATURE_COLUMNS = ["elo_home", "elo_away", "elo_diff", "elo_exp_home"]


@dataclass(frozen=True)
class EloConfig:
    k: float = 20.0  # amplitude des mises à jour
    home_advantage: float = 65.0  # points ajoutés à l'équipe qui reçoit, pour l'attendu seulement
    initial: float = 1500.0  # rating de tout le monde la 1re saison des données
    promoted: float = 1450.0  # équipe sans match la saison précédente (promu, ou de retour)
    carry: float = 0.75  # part de l'écart à `anchor` conservée d'une saison à l'autre
    anchor: float = 1500.0  # « moyenne » vers laquelle on régresse à l'intersaison


def previous_season(season: str) -> str:
    """'1718' -> '1617' (codes de saison à 4 chiffres : année de début et de fin sur 2 chiffres)."""
    start, end = int(season[:2]), int(season[2:])
    return f"{(start - 1) % 100:02d}{(end - 1) % 100:02d}"


def expected_home_score(rating_home: float, rating_away: float, home_advantage: float) -> float:
    """Score attendu du domicile (1 = victoire, 0,5 = nul, 0 = défaite), avantage inclus."""
    diff = rating_home + home_advantage - rating_away
    return 1.0 / (1.0 + 10.0 ** (-diff / 400.0))


def goal_multiplier(goal_diff: int) -> float:
    """Un large score pèse plus, avec rendements décroissants : 1, 1, 1.5, puis (11 + d) / 8."""
    d = abs(goal_diff)
    if d <= 1:
        return 1.0
    if d == 2:
        return 1.5
    return (11.0 + d) / 8.0


def compute_elo_features(
    matches: pd.DataFrame,
    config: EloConfig | None = None,
    as_of: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Ratings Elo AVANT chaque match.

    as_of=None : mode lot, une ligne par match.
    as_of=D    : uniquement les matchs datés exactement D ; l'état est construit avec les
                 matchs STRICTEMENT antérieurs à D. Les buts des matchs de D et d'après ne
                 sont jamais lus (ils peuvent être NaN).

    Règle du jour : on calcule d'abord les features de tous les matchs d'un jour avec l'état
    d'avant ce jour, puis on met à jour avec tous les résultats du jour. L'ordre des lignes
    d'un même jour est donc sans effet, même avec un doublon dans les données.

    Il faut fournir tout l'historique depuis le début des données : la 1re saison de chaque
    ligue (rating initial pour tous) est déduite du plus ancien match fourni.
    """
    cfg = config or EloConfig()
    missing = [c for c in REQUIRED_COLUMNS if c not in matches.columns]
    if missing:
        raise ValueError(f"colonnes absentes : {missing}")
    if not matches.index.is_unique:
        raise ValueError("l'index de matches doit être unique")
    if as_of is not None and not (matches["date"] == as_of).any():
        raise ValueError(f"aucun match daté du {as_of}")

    df = matches.sort_values("date", kind="stable")
    first_season = df.groupby("league")["season"].first().to_dict()

    ratings: dict[tuple[str, str], float] = {}
    last_season: dict[tuple[str, str], str] = {}

    def rating_of(league: str, team: str, season: str) -> float:
        key = (league, team)
        if key not in ratings:
            r = cfg.initial if season == first_season[league] else cfg.promoted
        else:
            r = ratings[key]
            if last_season[key] != season:  # 1re apparition de la saison : intersaison
                if last_season[key] == previous_season(season):
                    r = cfg.anchor + cfg.carry * (r - cfg.anchor)
                else:
                    r = cfg.promoted
        ratings[key] = r
        last_season[key] = season
        return r

    out_index: list = []
    out_rows: list[tuple[float, float, float, float]] = []

    for date, day in df.groupby("date", sort=True):
        if as_of is not None and date > as_of:
            break
        emit = as_of is None or date == as_of
        update = as_of is None or date < as_of

        day_matches = []
        for idx, row in zip(day.index, day.itertuples(index=False), strict=True):
            r_home = rating_of(row.league, row.home_team, row.season)
            r_away = rating_of(row.league, row.away_team, row.season)
            e_home = expected_home_score(r_home, r_away, cfg.home_advantage)
            if emit:
                out_index.append(idx)
                out_rows.append((r_home, r_away, r_home - r_away, e_home))
            day_matches.append((row, e_home))

        if not update:
            break  # le jour as_of : ses résultats ne sont jamais lus

        deltas: dict[tuple[str, str], float] = {}
        for row, e_home in day_matches:
            home_goals, away_goals = row.home_goals, row.away_goals
            if pd.isna(home_goals) or pd.isna(away_goals):
                raise ValueError(f"buts manquants dans l'historique ({row.home_team}, {date})")
            score = 1.0 if home_goals > away_goals else 0.5 if home_goals == away_goals else 0.0
            delta = cfg.k * goal_multiplier(int(home_goals - away_goals)) * (score - e_home)
            home_key, away_key = (row.league, row.home_team), (row.league, row.away_team)
            deltas[home_key] = deltas.get(home_key, 0.0) + delta
            deltas[away_key] = deltas.get(away_key, 0.0) - delta
        for key, delta in deltas.items():
            ratings[key] += delta

    features = pd.DataFrame(out_rows, index=pd.Index(out_index), columns=FEATURE_COLUMNS)
    return features.reindex(matches.index[matches.index.isin(features.index)])
