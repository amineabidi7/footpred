"""Métriques d'évaluation de probabilités 1X2.

Conventions : probs est un tableau (n, 3) dans l'ordre [domicile, nul, extérieur] ;
outcomes est un tableau d'entiers dans {0, 1, 2} (0 = domicile, 1 = nul, 2 = extérieur).
"""

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

RESULT_ORDER = ("H", "D", "A")
N_CLASSES = len(RESULT_ORDER)
SUM_TOLERANCE = 1e-6


def encode_results(results: pd.Series) -> NDArray[np.int64]:
    """'H'/'D'/'A' -> 0/1/2. Lève ValueError sur toute autre valeur."""
    mapping = {label: i for i, label in enumerate(RESULT_ORDER)}
    encoded = results.map(mapping)
    if encoded.isna().any():
        raise ValueError(f"résultats hors {RESULT_ORDER} : {results[encoded.isna()].unique()}")
    return encoded.to_numpy(dtype=np.int64)


def _validate(
    probs: ArrayLike, outcomes: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Vérifie les entrées. Une métrique calculée sur des entrées invalides ment sans planter."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(outcomes)
    if p.ndim != 2 or p.shape[1] != N_CLASSES:
        raise ValueError(f"probs doit être de forme (n, {N_CLASSES}), reçu {p.shape}")
    if len(p) == 0:
        raise ValueError("aucun match")
    if y.shape != (len(p),):
        raise ValueError(f"outcomes doit être de forme ({len(p)},), reçu {y.shape}")
    if not np.isfinite(p).all():
        raise ValueError("probs contient NaN ou inf")
    if (p < 0).any() or (p > 1).any():
        raise ValueError("probs hors de [0, 1]")
    if not np.allclose(p.sum(axis=1), 1.0, atol=SUM_TOLERANCE):
        raise ValueError("chaque ligne de probs doit sommer à 1")
    if not np.isin(y, range(N_CLASSES)).all():
        raise ValueError(f"outcomes doit contenir uniquement 0, 1 ou 2, reçu {np.unique(y)}")
    return p, y.astype(np.int64)


def _one_hot(y: NDArray[np.int64]) -> NDArray[np.float64]:
    return np.eye(N_CLASSES)[y]


def log_loss_per_match(
    probs: ArrayLike, outcomes: ArrayLike, eps: float = 1e-15
) -> NDArray[np.float64]:
    """-ln(p donnée au résultat réel), match par match (base du bootstrap).

    Les probabilités sont bornées à [eps, 1] : sans ça, une probabilité 0 sur
    le résultat réel donnerait +inf. Avec eps=1e-15 la perte maximale par match est ~34,5.
    """
    p, y = _validate(probs, outcomes)
    p_true = np.clip(p[np.arange(len(p)), y], eps, 1.0)
    return -np.log(p_true)


def log_loss(probs: ArrayLike, outcomes: ArrayLike, eps: float = 1e-15) -> float:
    """Moyenne de -ln(p donnée au résultat réel). Plus petit = mieux."""
    return float(log_loss_per_match(probs, outcomes, eps).mean())


def brier_score(probs: ArrayLike, outcomes: ArrayLike) -> float:
    """Brier multiclasse : moyenne de sum_k (p_k - o_k)^2. Plus petit = mieux.

    Pas divisé par le nombre de classes : va de 0 (parfait) à 2 (certain et faux).
    """
    p, y = _validate(probs, outcomes)
    return float(((p - _one_hot(y)) ** 2).sum(axis=1).mean())


def rps(probs: ArrayLike, outcomes: ArrayLike) -> float:
    """Ranked Probability Score pour le 1X2 ordonné (domicile < nul < extérieur).

    Compare les probabilités CUMULÉES : se tromper de « nul » est moins grave que se
    tromper de « extérieur » quand domicile l'emporte. Va de 0 (parfait) à 1.
    """
    p, y = _validate(probs, outcomes)
    cum_p = np.cumsum(p, axis=1)[:, :-1]
    cum_o = np.cumsum(_one_hot(y), axis=1)[:, :-1]
    return float(((cum_p - cum_o) ** 2).sum(axis=1).mean() / (N_CLASSES - 1))


def ece(probs: ArrayLike, outcomes: ArrayLike, n_bins: int = 10) -> float:
    """Expected Calibration Error « top-label », bins de largeur égale.

    Pour chaque match on prend la classe la plus probable (confiance = sa probabilité)
    et on compare, par tranche de confiance, la confiance moyenne à la fréquence réelle
    de réussite. 0 = parfaitement calibré.

    Limites : ne regarde que la classe la plus probable ; biaisé à la hausse sur petit
    échantillon (peu de matchs par bin) ; dépend de n_bins ; en cas d'égalité, argmax
    prend la première classe.
    """
    p, y = _validate(probs, outcomes)
    confidence = p.max(axis=1)
    correct = (p.argmax(axis=1) == y).astype(np.float64)
    # confidence == 1.0 tomberait dans un bin n_bins inexistant : on le ramène au dernier
    bins = np.minimum((confidence * n_bins).astype(int), n_bins - 1)

    total = 0.0
    for b in range(n_bins):
        in_bin = bins == b
        if in_bin.any():
            gap = abs(correct[in_bin].mean() - confidence[in_bin].mean())
            total += in_bin.mean() * gap
    return float(total)


def bootstrap_mean_ci(
    values: ArrayLike, n_boot: int = 1000, level: float = 0.95, seed: int = 0
) -> tuple[float, float]:
    """Intervalle de confiance bootstrap (percentiles) de la moyenne de `values`.

    Rééchantillonne les MATCHS avec remise. Hypothèse : matchs indépendants, ce qui
    n'est qu'approximatif (même équipe, même période). Graine fixée : résultat reproductible.
    """
    v = np.asarray(values, dtype=np.float64)
    if v.ndim != 1 or len(v) == 0:
        raise ValueError("values doit être un vecteur non vide")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    alpha = (1 - level) / 2
    lo, hi = np.quantile(means, [alpha, 1 - alpha])
    return float(lo), float(hi)
