from pathlib import Path

import pandas as pd

from footpred.data.build import main


def test_main_builds_parquet_from_raw_dir(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "E0_2425.csv").write_text(
        "Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,FTR\nE0,16/08/2024,A,B,1,0,H\n",
        encoding="utf-8",
    )
    out = tmp_path / "out" / "matches.parquet"

    main(["--raw-dir", str(raw), "--out", str(out)])

    assert len(pd.read_parquet(out)) == 1
