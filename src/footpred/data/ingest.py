"""Ingestion des CSV football-data.co.uk (données brutes, jamais modifiées)."""

import urllib.request
from collections.abc import Callable
from pathlib import Path

BASE_URL = "https://football-data.co.uk/mmz4281"

Fetcher = Callable[[str], bytes]


def build_url(league: str, season_code: str) -> str:
    """URL du CSV d'une ligue pour une saison.

    league: code de division football-data (ex. "E0" = Premier League, "SP1" = La Liga).
    season_code: 4 chiffres, années de début et de fin sur 2 chiffres (ex. "2425" = 2024/25).
    """
    return f"{BASE_URL}/{season_code}/{league}.csv"


def http_fetch(url: str) -> bytes:
    """Téléchargement réel. Isolé ici pour que le reste reste testable sans réseau."""
    with urllib.request.urlopen(url, timeout=30) as response:  # noqa: S310 (URL construite par build_url)
        return response.read()


def download_season(
    league: str,
    season_code: str,
    raw_dir: Path,
    fetch: Fetcher = http_fetch,
) -> Path:
    """Télécharge un CSV brut dans raw_dir, sans jamais écraser un fichier existant.

    Le raw est immuable : si le fichier existe déjà, on le renvoie tel quel sans
    contacter le site (qui peut avoir corrigé ou complété ses données entre-temps).
    """
    target = raw_dir / f"{league}_{season_code}.csv"
    if target.exists():
        return target

    content = fetch(build_url(league, season_code))
    raw_dir.mkdir(parents=True, exist_ok=True)
    # "xb" : échoue si le fichier apparaît entre le test ci-dessus et l'écriture
    with target.open("xb") as f:
        f.write(content)
    return target
