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

import pandas as pd
import pytest

from agrijax.io.dssat.native_crop import last_weather_day
from agrijax.io.dssat.native_weather import native_weather
from agrijax.io.dssat.wth import read_wth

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


def _two_layouts(d: Path) -> Path:
    """Two annual files whose ``@DATE`` columns sit one character apart, as a writer that fits each
    year's widths makes them; with the first file's header the minus sign of -14.1 is cut off."""
    site = _HEAD[: _HEAD.index("@DATE")]
    (d / "XXXX1901.WTH").write_text(
        site + "@DATE   SRAD   TMAX   TMIN   RAIN\n"
        "19364   5.00   8.88  -2.48    0.0\n19365   5.00   2.47  -5.27    0.4\n"
    )
    (d / "XXXX2001.WTH").write_text(
        site + "@DATE   SRAD  TMAX   TMIN   RAIN\n"
        "20001   5.00  2.79  -2.75    0.0\n20002   5.00  6.84   0.54    0.0\n20003   5.00 -3.10 -14.12    0.0\n"
        "20004   5.00  6.84   0.54    0.0\n"
    )
    return d / "XXXX1901.WTH"


def test_the_weather_ends_before_a_record_dssat_stops_on(tmp_path: Path) -> None:
    """Read with the first file's header, 2020-003 has TMAX < TMIN: the days before it are usable, so a
    season that ends earlier is not refused; a run that needs the day is."""
    first = _two_layouts(tmp_path)
    assert last_weather_day(first, 20) == 2020002
    days = [2019364, 2019365, 2020001, 2020002]
    with pytest.warns(UserWarning, match="read with the first weather file's header"):
        w = native_weather(first, days, co2_option="W")
    assert [round(float(t), 2) for t in w.tmin] == [-2.48, -5.27, -2.75, 0.54]
    with (
        pytest.warns(UserWarning, match="read with the first weather file's header"),
        pytest.raises(ValueError, match="TMAX < TMIN"),
    ):
        native_weather(first, [*days, 2020003], co2_option="W")


def test_annual_files_joined_keep_their_site(tmp_path: Path) -> None:
    """``pandas.concat`` keeps ``attrs`` only when they are equal: the files' headers are not in them."""
    first = _two_layouts(tmp_path)
    both = pd.concat([read_wth(f, dssat_spans=True) for f in (first, tmp_path / "XXXX2001.WTH")])
    assert both.attrs["site"]["LAT"] == -33.929
