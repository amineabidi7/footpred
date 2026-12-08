"""Point d'entrée du pipeline DVC : data/raw/*.csv -> data/processed/matches.parquet."""

import argparse
from pathlib import Path

from footpred.data.dataset import write_clean_dataset


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/matches.parquet"))
    args = parser.parse_args(argv)

    df = write_clean_dataset(args.raw_dir, args.out)
    print(f"{len(df)} matchs écrits dans {args.out}")


if __name__ == "__main__":
    main()
