from pathlib import Path

import pandas as pd
import pytest

from footpred.data.dataset import (
    assert_seasons_do_not_overlap,
    build_clean_dataset,
    write_clean_dataset,
)

HEADER = "Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,FTR\n"


def _write(raw_dir: Path, name: str, rows: list[str]) -> None:
    (raw_dir / name).write_text(HEADER + "\n".join(rows) + "\n", encoding="utf-8")


def _two_seasons(raw_dir: Path) -> None:
    _write(raw_dir, "E0_1617.csv", ["E0,13/08/16,A,B,1,0,H", "E0,20/05/17,B,A,2,2,D"])
    _write(raw_dir, "E0_1718.csv", ["E0,11/08/2017,A,B,0,1,A"])
    _write(raw_dir, "SP1_1617.csv", ["SP1,19/08/16,C,D,3,1,H"])


def test_build_is_globally_sorted_across_files_and_leagues(tmp_path: Path) -> None:
    _two_seasons(tmp_path)
    df = build_clean_dataset(tmp_path)
    assert len(df) == 4
    assert df["date"].is_monotonic_increasing
    # SP1_1617 (19/08/16) s'intercale entre deux dates E0_1617 : le tri est bien global
    assert df["league"].tolist() == ["E0", "SP1", "E0", "E0"]


def test_overlapping_seasons_raise(tmp_path: Path) -> None:
    _write(tmp_path, "E0_1617.csv", ["E0,13/08/16,A,B,1,0,H", "E0,20/09/17,B,A,2,2,D"])
    _write(tmp_path, "E0_1718.csv", ["E0,11/08/2017,A,B,0,1,A"])  # commence avant la fin de 1617
    with pytest.raises(ValueError, match="chevauchent"):
        build_clean_dataset(tmp_path)


def test_assert_seasons_ok_on_clean_sequence() -> None:
    df = pd.DataFrame(
        {
            "league": ["E0", "E0"],
            "season": ["1617", "1718"],
            "date": pd.to_datetime(["2017-05-20", "2017-08-11"]),
        }
    )
    assert_seasons_do_not_overlap(df)


def test_empty_raw_dir_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        build_clean_dataset(tmp_path)


def test_parquet_round_trip_preserves_data_and_types(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    _two_seasons(raw)
    out = tmp_path / "processed" / "matches.parquet"

    written = write_clean_dataset(raw, out)
    reloaded = pd.read_parquet(out)

    pd.testing.assert_frame_equal(written, reloaded)
