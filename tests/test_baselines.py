import numpy as np
import pandas as pd
import pytest

from footpred.eval.baselines import frequency_baseline, uniform_baseline
from footpred.eval.metrics import bootstrap_mean_ci, log_loss, log_loss_per_match


def _df() -> pd.DataFrame:
    rows = []
    for league, season, results in [
        ("E0", "1617", ["H", "H", "D", "A"]),  # H 50 %, D 25 %, A 25 %
        ("E0", "1718", ["H", "A"]),
        ("E0", "1819", ["D"]),
        ("SP1", "1617", ["A", "A"]),  # historique indépendant de la PL
        ("SP1", "1718", ["H"]),
    ]:
        rows += [{"league": league, "season": season, "result": r} for r in results]
    return pd.DataFrame(rows)


def test_first_season_has_no_history() -> None:
    probs, available = frequency_baseline(_df())
    first = (_df()["season"] == "1617").to_numpy()
    assert not available[first].any()
    assert np.isnan(probs[first]).all()


def test_frequencies_use_only_strictly_prior_seasons_of_same_league() -> None:
    df = _df()
    probs, available = frequency_baseline(df)
    e0_1718 = ((df["league"] == "E0") & (df["season"] == "1718")).to_numpy()
    e0_1819 = ((df["league"] == "E0") & (df["season"] == "1819")).to_numpy()
    sp1_1718 = ((df["league"] == "SP1") & (df["season"] == "1718")).to_numpy()

    assert available[e0_1718].all()
    assert probs[e0_1718][0] == pytest.approx([0.5, 0.25, 0.25])
    # 1819 = 1617 + 1718 : H 3/6, D 1/6, A 2/6
    assert probs[e0_1819][0] == pytest.approx([0.5, 1 / 6, 2 / 6])
    # la Liga ne voit que son propre passé (que des A)
    assert probs[sp1_1718][0] == pytest.approx([0.0, 0.0, 1.0])


def test_future_perturbation_does_not_change_past_probabilities() -> None:
    """Test de perturbation (règle 3.3) : randomiser le futur ne change pas le passé."""
    df = _df()
    before, _ = frequency_baseline(df)

    perturbed = df.copy()
    future = perturbed["season"].isin(["1718", "1819"])
    perturbed.loc[future, "result"] = "A"  # on écrase tous les résultats de 1718 et 1819
    after, _ = frequency_baseline(perturbed)

    seasons = df["season"].to_numpy()
    # 1718 n'utilise que 1617 : inchangé. 1819 utilise 1718 : doit changer (le test est sensible)
    assert np.allclose(before[seasons == "1718"], after[seasons == "1718"])
    assert not np.allclose(
        before[(df["league"] == "E0").to_numpy() & (seasons == "1819")],
        after[(df["league"] == "E0").to_numpy() & (seasons == "1819")],
    )


def test_uniform_baseline() -> None:
    assert uniform_baseline(2).tolist() == [[1 / 3] * 3, [1 / 3] * 3]


def test_log_loss_per_match_mean_equals_log_loss() -> None:
    probs = [[0.45, 0.27, 0.28], [0.9, 0.05, 0.05]]
    per_match = log_loss_per_match(probs, [0, 2])
    assert per_match.mean() == pytest.approx(log_loss(probs, [0, 2]))


def test_bootstrap_ci_constant_values_gives_degenerate_interval() -> None:
    assert bootstrap_mean_ci([1.5] * 20) == pytest.approx((1.5, 1.5))


def test_bootstrap_ci_is_reproducible_and_brackets_the_mean() -> None:
    values = [0.0, 1.0] * 50
    lo, hi = bootstrap_mean_ci(values, seed=1)
    assert (lo, hi) == bootstrap_mean_ci(values, seed=1)
    assert lo <= 0.5 <= hi
    assert 0 < hi - lo < 0.5


def test_bootstrap_ci_rejects_empty() -> None:
    with pytest.raises(ValueError, match="non vide"):
        bootstrap_mean_ci([])
