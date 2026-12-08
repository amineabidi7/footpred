"""Point d'entrée UNIQUE du calcul de features (règle 3.3.2) : aucune feature hors d'ici."""

import pandas as pd

from footpred.features.elo import EloConfig, compute_elo_features


def build_features(
    matches: pd.DataFrame,
    as_of: pd.Timestamp | None = None,
    elo: EloConfig | None = None,
) -> pd.DataFrame:
    """Features de chaque match, sans fuite.

    as_of=None : mode lot, chaque match utilise uniquement les jours strictement antérieurs.
    as_of=D    : features des matchs datés D, avec l'état construit sur les matchs < D.
                 Les résultats des matchs de D et d'après ne sont jamais lus.

    Garantie vérifiée par tests : build_features(m, as_of=D) == lignes du lot datées D,
    et randomiser les résultats datés >= D ne change pas les features des matchs de D.
    """
    return compute_elo_features(matches, elo, as_of)
