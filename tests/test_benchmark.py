import math

import numpy as np
import pandas as pd
import pytest

from footpred.eval.benchmark import benchmark_table

ODDS = [2.0, 3.6, 4.0]


def _df() -> pd.DataFrame:
    """E0, 3 saisons x 4 matchs. Cotes partout, sauf une clôture manquante en 1819."""
    rows = []
    for season in ["1617", "1718", "1819"]:
        for result in ["H", "D", "A", "H"]:
            rows.append(
                {
                    "league": "E0",
                    "season": season,
                    "result": result,
                    "PSH": ODDS[0],
                    "PSD": ODDS[1],
                    "PSA": ODDS[2],
                    "PSCH": ODDS[0],
                    "PSCD": ODDS[1],
                    "PSCA": ODDS[2],
                }
            )
    df = pd.DataFrame(rows)
    df.loc[10, ["PSCH", "PSCD", "PSCA"]] = np.nan  # 1819, 3e match (résultat « A »)
    return df


def test_same_matches_for_every_model_and_exclusions_are_counted() -> None:
    res = benchmark_table(_df(), n_boot=50)

    assert res.n_total == 12
    assert res.n_excluded_no_pinnacle == 1  # la clôture manquante
    assert res.n_excluded_no_history == 4  # saison 1617 : pas de passé
    assert res.n_evaluated == 7
    assert (res.table["n"] == 7).all()


def test_uniform_baseline_scores_ln3_with_degenerate_ci() -> None:
    row = benchmark_table(_df(), n_boot=50).table.loc["Uniforme 1/3"]
    assert row["log_loss"] == pytest.approx(math.log(3))
    assert row["log_loss_ci_low"] == pytest.approx(math.log(3))
    assert row["log_loss_ci_high"] == pytest.approx(math.log(3))


def test_home_wins_reference_is_accuracy_only() -> None:
    row = benchmark_table(_df(), n_boot=50).table.loc["Domicile gagne (accuracy seule)"]
    # 7 matchs évalués : H, D, A, H (1718) puis H, D, H (1819) -> 4 victoires à domicile
    assert row["accuracy"] == pytest.approx(4 / 7)
    assert math.isnan(row["log_loss"])


def test_pinnacle_row_uses_demargined_probabilities() -> None:
    row = benchmark_table(_df(), n_boot=50).table.loc["Pinnacle clôture (proportionnel)"]
    total = 0.5 + 1 / 3.6 + 0.25
    fair = np.array([0.5, 1 / 3.6, 0.25]) / total
    outcomes = ["H", "D", "A", "H", "H", "D", "H"]  # les 7 matchs évalués
    expected = -np.mean([math.log(fair["HDA".index(r)]) for r in outcomes])
    assert row["log_loss"] == pytest.approx(expected)
