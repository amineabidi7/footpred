"""Premier tableau de scores à battre : Pinnacle (démarginé) contre les baselines."""

from typing import NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from footpred.betting.odds import remove_margin_proportional
from footpred.data.audit import PINNACLE_CLOSING, PINNACLE_OPENING, pinnacle_mask
from footpred.eval.baselines import frequency_baseline, uniform_baseline
from footpred.eval.metrics import (
    bootstrap_mean_ci,
    brier_score,
    ece,
    encode_results,
    log_loss,
    log_loss_per_match,
    rps,
)


class BenchmarkResult(NamedTuple):
    table: pd.DataFrame
    n_total: int
    n_evaluated: int
    n_excluded_no_pinnacle: int
    n_excluded_no_history: int


def _score_row(
    probs: NDArray[np.float64], y: NDArray[np.int64], n_boot: int, seed: int
) -> dict[str, float]:
    lo, hi = bootstrap_mean_ci(log_loss_per_match(probs, y), n_boot=n_boot, seed=seed)
    return {
        "n": len(y),
        "log_loss": log_loss(probs, y),
        "log_loss_ci_low": lo,
        "log_loss_ci_high": hi,
        "brier": brier_score(probs, y),
        "rps": rps(probs, y),
        "ece": ece(probs, y),
        "accuracy": float((probs.argmax(axis=1) == y).mean()),
    }


def benchmark_table(df: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> BenchmarkResult:
    """Évalue tous les modèles sur EXACTEMENT les mêmes matchs.

    Un match est évalué seulement si : cotes Pinnacle d'ouverture ET de clôture complètes,
    ET historique de saisons antérieures disponible (pour la baseline de fréquences).
    Les matchs écartés sont comptés et renvoyés : ce chiffre fait partie du résultat.
    """
    has_pinnacle = (pinnacle_mask(df, closing=True) & pinnacle_mask(df, closing=False)).to_numpy()
    freq_probs, has_history = frequency_baseline(df)
    selected = has_pinnacle & has_history

    sub = df[selected]
    y = encode_results(sub["result"])
    models = {
        "Pinnacle clôture (proportionnel)": remove_margin_proportional(
            sub[PINNACLE_CLOSING].to_numpy(dtype=np.float64)
        ),
        "Pinnacle pré-clôture (proportionnel)": remove_margin_proportional(
            sub[PINNACLE_OPENING].to_numpy(dtype=np.float64)
        ),
        "Fréquences historiques": freq_probs[selected],
        "Uniforme 1/3": uniform_baseline(len(sub)),
    }
    table = pd.DataFrame({name: _score_row(p, y, n_boot, seed) for name, p in models.items()}).T
    table["n"] = table["n"].astype(int)
    # Référence « domicile gagne » : prédiction dure, donc accuracy seulement (log-loss non définie)
    table.loc["Domicile gagne (accuracy seule)", "n"] = len(y)
    table.loc["Domicile gagne (accuracy seule)", "accuracy"] = float((y == 0).mean())

    return BenchmarkResult(
        table=table,
        n_total=len(df),
        n_evaluated=int(selected.sum()),
        n_excluded_no_pinnacle=int((~has_pinnacle).sum()),
        n_excluded_no_history=int((has_pinnacle & ~has_history).sum()),
    )
