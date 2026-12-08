import numpy as np
import pytest

from footpred.betting.odds import implied_probabilities, overround, remove_margin_proportional

ODDS = [[2.00, 3.60, 4.00]]  # 1/2 + 1/3.6 + 1/4 = 1.027777... : marge de 2,78 %


def test_implied_probabilities_hand_computed() -> None:
    assert implied_probabilities(ODDS)[0] == pytest.approx([0.5, 1 / 3.6, 0.25])


def test_overround_is_the_excess_over_one() -> None:
    assert overround(ODDS)[0] == pytest.approx(0.5 + 1 / 3.6 + 0.25 - 1)  # 0.02778


def test_proportional_margin_removal_sums_to_one_and_keeps_ratios() -> None:
    fair = remove_margin_proportional(ODDS)[0]
    total = 0.5 + 1 / 3.6 + 0.25
    assert fair.sum() == pytest.approx(1.0)
    assert fair == pytest.approx([0.5 / total, (1 / 3.6) / total, 0.25 / total])  # 0.4865 ...
    assert fair[0] / fair[2] == pytest.approx(0.5 / 0.25)  # rapports entre issues inchangés


def test_fair_odds_without_margin_are_unchanged() -> None:
    odds = [[2.0, 4.0, 4.0]]  # 0.5 + 0.25 + 0.25 = 1 : aucune marge
    assert remove_margin_proportional(odds)[0] == pytest.approx([0.5, 0.25, 0.25])


@pytest.mark.parametrize(
    "odds",
    [
        [[1.0, 3.0, 3.0]],  # cote = 1 impossible
        [[0.9, 3.0, 3.0]],  # cote < 1
        [[float("nan"), 3.0, 3.0]],
        [[2.0, 3.0]],  # mauvaise forme
    ],
)
def test_invalid_odds_raise(odds: list[list[float]]) -> None:
    with pytest.raises(ValueError):  # noqa: PT011
        remove_margin_proportional(np.asarray(odds))
