"""Requêtes SQL (DuckDB) sur le Parquet propre, sans serveur ni copie en mémoire pandas."""

from pathlib import Path

import duckdb


def connect(parquet_path: Path) -> duckdb.DuckDBPyConnection:
    """Connexion en mémoire exposant le Parquet comme une vue SQL `matches`."""
    # DuckDB n'accepte pas de paramètre lié dans CREATE VIEW : on échappe l'apostrophe nous-mêmes
    path = parquet_path.resolve().as_posix().replace("'", "''")
    con = duckdb.connect()
    con.execute(f"CREATE VIEW matches AS SELECT * FROM read_parquet('{path}')")
    return con
