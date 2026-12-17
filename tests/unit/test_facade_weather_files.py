"""The weather file of a scenario by DSSAT's rule (``InputModule/ipexp.for:697-707, 759-768``):
``<WSTA><YY>01.WTH`` of the start year for a four-character ``WSTA``, the file an eight-character
``WSTA`` names (it must hold the start day; IBWA8301's ``WSTA`` is ``IBWA8302``), then the
four-character fallback ``<WSTA(1:4)>.WTH``."""

from __future__ import annotations

import shutil
from pathlib import Path

from agrijax.dssat import _weather_missing

#: synthetic weather, 1990-060 to 1990-334
FIX = Path(__file__).resolve().parents[1] / "fixtures" / "dssat" / "n_calib" / "NCAL9001.WTH"


def test_four_character_station_reads_the_start_years_file(tmp_path: Path) -> None:
    shutil.copy2(FIX, tmp_path / "NCAL9001.WTH")
    assert _weather_missing(tmp_path, "NCAL", 1990100) is None
    assert "NCAL9101.WTH" in str(_weather_missing(tmp_path, "NCAL", 1991100))


def test_eight_character_station_reads_its_named_file_on_the_days_it_holds(tmp_path: Path) -> None:
    shutil.copy2(FIX, tmp_path / "NCAL9002.WTH")  # the file an eight-character WSTA names
    assert _weather_missing(tmp_path, "NCAL9002", 1990100) is None  # the experiment's own start
    for start in (1995100, 1990340, 1990059):  # another year; after its last day; before its first
        why = _weather_missing(tmp_path, "NCAL9002", start)
        assert why is not None and why.startswith("NCAL9002.WTH holds 1990060-1990334"), why


def test_the_four_character_fallback(tmp_path: Path) -> None:
    shutil.copy2(FIX, tmp_path / "NCAL.WTH")
    assert _weather_missing(tmp_path, "NCAL", 1990100) is None
    assert _weather_missing(tmp_path, "NCAL9002", 1990100) is None
    assert _weather_missing(tmp_path, "NCAL", 2001100) is not None
    assert _weather_missing(tmp_path, "XXXX", 1990100) == "neither XXXX9001.WTH nor XXXX.WTH"
