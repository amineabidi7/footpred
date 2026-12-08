"""Tests sur des cas calculés à la main (valeurs en commentaire)."""

import math

import numpy as np
import pandas as pd
import pytest

from footpred.eval.metrics import brier_score, ece, encode_results, log_loss, rps

A = [0.45, 0.27, 0.28]  # modèle prudent
B = [0.90, 0.05, 0.05]  # modèle sûr de lui
UNIFORM = [1 / 3, 1 / 3, 1 / 3]


# ---------- log-loss ----------
def test_log_loss_hand_computed_when_home_wins() -> None:
    assert log_loss([A], [0]) == pytest.approx(-math.log(0.45))  # 0.7985
    assert log_loss([B], [0]) == pytest.approx(-math.log(0.90))  # 0.1054


def test_log_loss_confident_and_wrong_is_punished_harder() -> None:
    # extérieur gagne : A donne 0.28 -> 1.2730 ; B donne 0.05 -> 2.9957
    assert log_loss([A], [2]) == pytest.approx(-math.log(0.28))
    assert log_loss([B], [2]) == pytest.approx(-math.log(0.05))
    assert log_loss([B], [2]) > log_loss([A], [2])


def test_log_loss_uniform_is_ln3_whatever_the_outcome() -> None:
    for outcome in (0, 1, 2):
        assert log_loss([UNIFORM], [outcome]) == pytest.approx(math.log(3))  # 1.0986


def test_log_loss_is_finite_when_true_outcome_gets_zero() -> None:
    value = log_loss([[1.0, 0.0, 0.0]], [2])
    assert math.isfinite(value)
    assert value == pytest.approx(-math.log(1e-15))  # 34.54


def test_log_loss_averages_over_matches() -> None:
    expected = (-math.log(0.45) - math.log(0.05)) / 2
    assert log_loss([A, B], [0, 2]) == pytest.approx(expected)


# ---------- Brier ----------
def test_brier_hand_computed() -> None:
    assert brier_score([A], [0]) == pytest.approx(0.55**2 + 0.27**2 + 0.28**2)  # 0.4538
    assert brier_score([UNIFORM], [1]) == pytest.approx(6 / 9)


def test_brier_bounds() -> None:
    assert brier_score([[1.0, 0.0, 0.0]], [0]) == pytest.approx(0.0)
    assert brier_score([[0.0, 0.0, 1.0]], [0]) == pytest.approx(2.0)


# ---------- RPS ----------
def test_rps_hand_computed() -> None:
    # cumulées prédites [0.45, 0.72], réelles [1, 1] -> (0.55^2 + 0.28^2) / 2 = 0.19045
    assert rps([A], [0]) == pytest.approx(0.19045)


def test_rps_is_ordinal_but_brier_is_not() -> None:
    draw_pred, away_pred = [[0.0, 1.0, 0.0]], [[0.0, 0.0, 1.0]]  # domicile gagne vraiment
    assert brier_score(draw_pred, [0]) == pytest.approx(brier_score(away_pred, [0]))  # 2 et 2
    assert rps(draw_pred, [0]) == pytest.approx(0.5)
    assert rps(away_pred, [0]) == pytest.approx(1.0)  # « extérieur » est plus loin de « domicile »


def test_rps_perfect_prediction_is_zero() -> None:
    assert rps([[0.0, 1.0, 0.0]], [1]) == pytest.approx(0.0)


# ---------- ECE ----------
def test_ece_is_zero_when_perfectly_calibrated() -> None:
    probs = [[0.7, 0.2, 0.1]] * 10
    outcomes = [0] * 7 + [1] * 2 + [2]  # 7/10 réussis pour une confiance de 0.7
    assert ece(probs, outcomes) == pytest.approx(0.0)


def test_ece_overconfident_model() -> None:
    probs = [[0.9, 0.05, 0.05]] * 10
    outcomes = [0] * 5 + [2] * 5  # confiance 0.9, réussite 0.5
    assert ece(probs, outcomes) == pytest.approx(0.4)


def test_ece_handles_confidence_of_exactly_one() -> None:
    assert ece([[1.0, 0.0, 0.0]] * 4, [0, 0, 0, 0]) == pytest.approx(0.0)


# ---------- validation des entrées ----------
@pytest.mark.parametrize("metric", [log_loss, brier_score, rps, ece])
@pytest.mark.parametrize(
    ("probs", "outcomes"),
    [
        ([[0.5, 0.5, 0.5]], [0]),  # ne somme pas à 1
        ([[0.5, 0.5]], [0]),  # mauvaise forme
        ([[float("nan"), 0.5, 0.5]], [0]),  # NaN
        ([[1.2, -0.1, -0.1]], [0]),  # hors [0, 1]
        ([[1.0, 0.0, 0.0]], [3]),  # classe inexistante
        ([[1.0, 0.0, 0.0]], [0, 0]),  # longueurs différentes
        (np.empty((0, 3)), []),  # vide
    ],
)
def test_invalid_inputs_raise(metric, probs, outcomes) -> None:  # noqa: ANN001
    with pytest.raises(ValueError):  # noqa: PT011
        metric(probs, outcomes)


# ---------- encodage ----------
def test_encode_results() -> None:
    assert encode_results(pd.Series(["H", "D", "A", "H"])).tolist() == [0, 1, 2, 0]


def test_encode_results_rejects_unknown_label() -> None:
    with pytest.raises(ValueError, match="hors"):
        encode_results(pd.Series(["H", "X"]))
