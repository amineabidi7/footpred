from pathlib import Path

import pandas as pd

from footpred.data.query import connect


def test_sql_over_parquet(tmp_path: Path) -> None:
    path = tmp_path / "matches.parquet"
    pd.DataFrame(
        {
            "league": ["E0", "E0", "SP1"],
            "result": ["H", "A", "H"],
        }
    ).to_parquet(path, index=False)

    rows = (
        connect(path)
        .execute(
            "SELECT league, COUNT(*) FROM matches WHERE result = 'H' GROUP BY league ORDER BY 1"
        )
        .fetchall()
    )

    assert rows == [("E0", 1), ("SP1", 1)]
