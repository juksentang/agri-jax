"""The native weather of a season that crosses 1999 -> 2000 with one-year ``YYDDD`` weather files.

DSSAT-CSM v4.8.6 runs such a season (checked with the Pergamino ``CNPE9901.WTH`` / ``CNPE0001.WTH``
files: planting 1999-10-15, harvest in January 2000, all treatments finish). The native weather
reads each next-year file with the century of the year it is opened for, so the ``00DDD`` records
of ``XXXX0001.WTH`` are 2000, not 1900; the last weather day of the station follows the same rule.
Seasons crossing any other new year (1998 -> 1999, 2000 -> 2001) are checked too. Synthetic files,
no data needed.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from agrijax.io.dssat.native_crop import last_weather_day
from agrijax.io.dssat.native_weather import native_weather

_HEAD = (
    "*WEATHER DATA : SYNTHETIC\n\n"
    "@ INSI      LAT     LONG  ELEV   TAV   AMP REFHT WNDHT\n"
    "  XXXX  -33.929  -60.549    70  16.6   6.7 -99.0 -99.0\n"
    "@DATE  SRAD  TMAX  TMIN  RAIN\n"
)


def _write_year(d: Path, year: int, days: range) -> None:
    rows = "".join(f"{year % 100:02d}{doy:03d}  20.0  30.0  15.0   0.0\n" for doy in days)
    (d / f"XXXX{year % 100:02d}01.WTH").write_text(_HEAD + rows)


def _days(year: int) -> list[int]:
    return [year * 1000 + 360 + i for i in range(6)] + [(year + 1) * 1000 + 1 + i for i in range(5)]


@pytest.mark.parametrize("year", [1998, 2000])
def test_new_year_with_two_digit_files(tmp_path: Path, year: int) -> None:
    _write_year(tmp_path, year, range(300, 367 if year % 4 == 0 else 366))
    _write_year(tmp_path, year + 1, range(1, 60))
    w = native_weather(tmp_path / f"XXXX{year % 100:02d}01.WTH", _days(year), co2_option="W")
    assert len(w.files) == 2 and w.tmax.shape == (11,)


def test_1999_to_2000_with_two_digit_files(tmp_path: Path) -> None:
    _write_year(tmp_path, 1999, range(300, 366))
    _write_year(tmp_path, 2000, range(1, 60))
    w = native_weather(tmp_path / "XXXX9901.WTH", _days(1999), co2_option="W")
    assert w.files == ("XXXX9901.WTH", "XXXX0001.WTH") and w.tmax.shape == (11,)
    assert w.days.tolist() == _days(1999)


@pytest.mark.parametrize("year", [1998, 1999, 2000])
def test_last_weather_day_across_the_new_year(tmp_path: Path, year: int) -> None:
    _write_year(tmp_path, year, range(300, 366))
    _write_year(tmp_path, year + 1, range(1, 60))
    first = tmp_path / f"XXXX{year % 100:02d}01.WTH"
    assert last_weather_day(first, year // 100) == (year + 1) * 1000 + 59
