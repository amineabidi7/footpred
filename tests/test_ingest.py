from pathlib import Path

from footpred.data.ingest import build_url, download_season


def test_build_url_premier_league() -> None:
    assert build_url("E0", "2425") == "https://football-data.co.uk/mmz4281/2425/E0.csv"


def test_build_url_la_liga() -> None:
    assert build_url("SP1", "1617") == "https://football-data.co.uk/mmz4281/1617/SP1.csv"


def test_download_writes_file_from_expected_url(tmp_path: Path) -> None:
    calls: list[str] = []

    def fake_fetch(url: str) -> bytes:
        calls.append(url)
        return b"Div,Date\nE0,16/08/2024\n"

    path = download_season("E0", "2425", tmp_path, fetch=fake_fetch)

    assert path == tmp_path / "E0_2425.csv"
    assert path.read_bytes() == b"Div,Date\nE0,16/08/2024\n"
    assert calls == ["https://football-data.co.uk/mmz4281/2425/E0.csv"]


def test_download_never_overwrites_existing_raw(tmp_path: Path) -> None:
    existing = tmp_path / "E0_2425.csv"
    existing.write_bytes(b"version d'origine")

    def fetch_must_not_be_called(url: str) -> bytes:
        raise AssertionError("le raw existant ne doit pas être re-téléchargé")

    path = download_season("E0", "2425", tmp_path, fetch=fetch_must_not_be_called)

    assert path == existing
    assert existing.read_bytes() == b"version d'origine"
