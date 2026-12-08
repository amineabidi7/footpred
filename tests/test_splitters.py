import numpy as np
import pandas as pd
import pytest

from footpred.eval.splitters import walk_forward_splits

SEASONS = ["1617", "1718", "1819", "1920", "2021"]


def _df(shuffle: bool = False) -> pd.DataFrame:
    """5 saisons x 2 ligues x 3 matchs, saison de 1617 = août 2016 -> mai 2017, etc."""
    rows = []
    for k, season in enumerate(SEASONS):
        start = pd.Timestamp(2016 + k, 8, 15)
        for league in ("E0", "SP1"):
            for m in range(3):
                rows.append(
                    {
                        "league": league,
                        "season": season,
                        "date": start + pd.Timedelta(days=90 * m),
                    }
                )
    df = pd.DataFrame(rows)
    return df.sample(frac=1, random_state=0).reset_index(drop=True) if shuffle else df


def test_folds_start_after_min_train_seasons() -> None:
    folds = list(walk_forward_splits(_df(), min_train_seasons=3))
    assert [f.test_season for f in folds] == ["1920", "2021"]


@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("window", [None, 2])
@pytest.mark.parametrize("embargo", [0, 30])
def test_no_test_match_is_before_or_during_train(
    shuffle: bool, window: int | None, embargo: int
) -> None:
    df = _df(shuffle)
    for fold in walk_forward_splits(df, 2, window, embargo):
        train_dates = df["date"].iloc[fold.train_idx]
        test_dates = df["date"].iloc[fold.test_idx]
        assert train_dates.max() < test_dates.min()  # strictement antérieur
        assert set(fold.train_idx).isdisjoint(fold.test_idx)
        assert (df["season"].iloc[fold.test_idx] == fold.test_season).all()


def test_expanding_window_grows() -> None:
    sizes = [len(f.train_idx) for f in walk_forward_splits(_df(), min_train_seasons=2)]
    assert sizes == [12, 18, 24]  # 2, 3 puis 4 saisons x 6 matchs


def test_sliding_window_keeps_only_last_seasons() -> None:
    df = _df()
    for fold in walk_forward_splits(df, min_train_seasons=2, window_seasons=2):
        i = SEASONS.index(fold.test_season)
        assert set(df["season"].iloc[fold.train_idx]) == set(SEASONS[i - 2 : i])


def test_embargo_removes_matches_close_to_test_start() -> None:
    df = _df()
    fold0 = next(walk_forward_splits(df, min_train_seasons=3))  # test 1920, début 2019-08-15
    last_train_no_embargo = df["date"].iloc[fold0.train_idx].max()  # dernier match de 1819
    gap = (pd.Timestamp("2019-08-15") - last_train_no_embargo).days

    fold1 = next(walk_forward_splits(df, min_train_seasons=3, embargo_days=gap + 1))
    assert len(fold1.train_idx) < len(fold0.train_idx)
    assert df["date"].iloc[fold1.train_idx].max() < last_train_no_embargo


def test_raises_when_a_train_date_reaches_test_period() -> None:
    df = _df()
    # un match de 1718 daté APRÈS le début de 1819 : saison mal étiquetée ou date fausse
    df.loc[(df["season"] == "1718").idxmax(), "date"] = pd.Timestamp("2019-01-01")
    with pytest.raises(ValueError, match="fuite temporelle"):
        list(walk_forward_splits(df, min_train_seasons=2))


def test_perturbing_test_labels_cannot_change_train_set() -> None:
    """Le train d'un pli ne dépend que du passé : changer le futur ne le modifie pas."""
    df = _df()
    before = [f.train_idx for f in walk_forward_splits(df, min_train_seasons=2)][0]
    changed = df.copy()
    changed.loc[changed["season"].isin(["1920", "2021"]), "date"] += pd.Timedelta(days=5)
    after = [f.train_idx for f in walk_forward_splits(changed, min_train_seasons=2)][0]
    assert np.array_equal(before, after)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_train_seasons": 0},
        {"window_seasons": 0},
        {"embargo_days": -1},
        {"min_train_seasons": 5},
    ],
)
def test_invalid_arguments_raise(kwargs: dict) -> None:
    with pytest.raises(ValueError):  # noqa: PT011
        list(walk_forward_splits(_df(), **kwargs))


def test_missing_columns_raise() -> None:
    with pytest.raises(ValueError, match="colonnes absentes"):
        list(walk_forward_splits(_df().drop(columns=["date"])))
