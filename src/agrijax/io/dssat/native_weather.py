"""Host-side: the daily weather record ``dscsm048`` builds from the public ``.WTH`` and CO2 files (NumPy).

For the simulated days of a run this returns what ``WEATHR`` (DSSAT-CSM v4.8.6.0,
``Weather/weathr.for`` 328-459, the RATE block) puts in ``WEATHER`` for ``SPAM`` and ``WATBAL`` (``REAL*4``):

* ``SRAD``, ``TMAX``, ``TMIN``, ``RAIN`` as ``IPWTH`` reads them (``Weather/IPWTH_alt.for``: the
  ``PARSE_HEADERS`` span of each ``@DATE`` column, list-directed; ``SRAD < 0.1`` raised to 0.1,
  lines 1337-1345; a day with ``TMAX < TMIN``, negative rain or missing radiation stops DSSAT,
  1283-1292: raised here);
* ``TAVG`` of ``HMET`` and the 2 m wind run (:mod:`agrijax.forcing.dssat_weather`), with the file's
  ``LAT`` (missing or unreadable: refused, :func:`_site_latitude`) and ``WNDHT``
  (``WNDHT <= 0`` or missing -> 2 m, line 450);
* ``CO2`` of ``CO2VAL`` (``Weather/CO2VAL.for``): option ``M`` the monthly series of the engine's
  ``StandardData/CO2048.WDA`` (the value of the last record on or before the simulation start,
  then the value of a record on its own day; records below 1 ppm or past the year's last day are
  skipped: SEASINIT 61-212, RATE 215-246), ``D`` the file's ``@CO2BAS``, ``W`` the weather file's
  site ``CCO2`` (or ``CO2``) when above 1 ppm (67-70), else the daily ``DCO2`` column (238-242).

A season crossing a year reads the next year's file ``<INSI><YY+1>01.WTH`` (the ``IPWTH`` naming),
with the first file's ``@DATE`` header, as ``IPWTH`` does in a single run (the new file's own header
is skipped; in batch or sequence runs DSSAT may keep the previous run's header, from the source, not
run); a warning gives the number of values that a reading with the file's own header would change.
Not supported (raised): generated weather (``WTHER`` other than ``M``) and FileX environment
modifications (``WTHMOD``, treatment ``ME`` level): their daily values are not ported.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from agrijax.core.coefficients import Coefficients, Provenance, coef
from agrijax.forcing.dssat_weather import (
    DSSAT486_WEATHER,
    DailyWeatherCoefficients,
    daylength486,
    hourly_mean_temperature,
    wind_at_2m,
)

from ._cache import file_cached, shared
from ._f77 import nint
from ._fixed import read_lines
from .wth import read_date_header, read_wth

__all__ = [
    "DSSAT_WEATHER_INPUT",
    "CO2Series",
    "DailyWeatherRecord",
    "WeatherInputCoefficients",
    "co2_daily",
    "native_weather",
    "read_co2_series",
    "yrdoy_dates",
]

REF = "dssat-4.8.6.0"
IPWTH = "Weather/IPWTH_alt.for"
CO2VAL = "Weather/CO2VAL.for"
_F = np.float32


def _p(file_line: str, routine: str, note: str = "") -> Provenance:
    return Provenance.at(REF, file_line, routine=routine, note=note)


class WeatherInputCoefficients(Coefficients):
    """Bounds and defaults of ``IPWTH`` and ``CO2VAL``."""

    srad_min: float = coef(
        0.1,
        "MJ m-2 d-1",
        "a daily radiation below this is raised to it",
        _p(f"{IPWTH}:1344", "DailyWeatherCheck"),
        calibrate=False,
    )
    srad_max: float = coef(
        100.0,
        "MJ m-2 d-1",
        "a daily radiation above this is an error in the weather data (DSSAT stops, ErrCode 2)",
        _p(f"{IPWTH}:1284", "DailyWeatherCheck", "IF (SRAD > 100.) ErrCode = 2"),
        calibrate=False,
    )
    temp_zero_scale: float = coef(
        100.0,
        "degC-1",
        "TMAX and TMIN are compared with 0 at this resolution: NINT(T * 100.) = 0 for both is a record of "
        "zeros (DSSAT stops, ErrCode 4)",
        _p(f"{IPWTH}:1287", "DailyWeatherCheck", "NINT(TMAX * 100.) .EQ. 0 .AND. NINT(TMIN * 100.) .EQ. 0"),
        calibrate=False,
    )
    windht_default: float = coef(
        2.0,
        "m",
        "wind measurement height used when WNDHT is missing or not positive",
        _p(f"{IPWTH}:450", "IPWTH"),
        calibrate=False,
    )
    co2_min: float = coef(
        1.0,
        "ppm",
        "a CO2 value at or below this is missing",
        _p(f"{CO2VAL}:164", "CO2VAL"),
        calibrate=False,
    )
    co2_default: float = coef(
        380.0,
        "ppm",
        "CO2 used when the CO2 file gives no base value",
        _p(f"{CO2VAL}:72", "CO2VAL"),
        calibrate=False,
    )


DSSAT_WEATHER_INPUT = WeatherInputCoefficients()


@dataclass(frozen=True)
class CO2Series:
    """The ``@CO2BAS`` value and the monthly records of a DSSAT CO2 file (``CO2048.WDA``)."""

    base: float
    year: np.ndarray
    doy: np.ndarray
    co2: np.ndarray


@file_cached
def read_co2_series(path: str | Path, c: WeatherInputCoefficients = DSSAT_WEATHER_INPUT) -> CO2Series:
    """Host-side: the base value and the valid records of a DSSAT CO2 file, as ``CO2VAL`` keeps them."""
    lines = read_lines(path)
    base = c.co2_default
    years: list[int] = []
    doys: list[int] = []
    vals: list[float] = []
    mode = ""
    for ln in lines:
        s = ln.strip()
        if not s or s.startswith("!"):
            continue
        if ln.startswith("@"):
            mode = "base" if "CO2BAS" in ln else ("series" if "YEAR" in ln else "")
            continue
        if ln.startswith("*"):
            mode = ""
            continue
        tok = s.split()
        if mode == "base":
            v = float(tok[0])
            base = v if v > c.co2_min else c.co2_default
            mode = ""
        elif mode == "series" and len(tok) >= 3:
            y, d, v = int(tok[0]), int(tok[1]), float(_F(tok[2]))
            leap = (y % 4 == 0 and y % 100 != 0) or y % 400 == 0
            if v < c.co2_min or d > (366 if leap else 365):
                continue
            years.append(y)
            doys.append(d)
            vals.append(v)
    return CO2Series(
        float(_F(base)),
        np.asarray(years, dtype=np.int64),
        np.asarray(doys, dtype=np.int64),
        np.asarray(vals, _F),
    )


def yrdoy_dates(yrdoy: Sequence[int]) -> list[date]:
    """``YYYYDDD`` codes as dates."""
    return [date(int(v) // 1000, 1, 1) + timedelta(days=int(v) % 1000 - 1) for v in yrdoy]


def co2_daily(
    days: Sequence[int],
    option: str,
    series: CO2Series | None,
    cco2: float | None = None,
    dco2: np.ndarray | None = None,
    c: WeatherInputCoefficients = DSSAT_WEATHER_INPUT,
) -> np.ndarray:
    """Host-side: ``CO2VAL``'s daily CO2 [ppm, float32] on ``days`` (``YYYYDDD``, the first the
    simulation start) for the FileX ``CO2`` option (module docstring)."""
    n = len(days)
    opt = (option or "M").strip().upper() or "M"
    if opt == "W":
        # SEASINIT: the site CCO2 above 1 ppm, else the CO2 file's base; RATE: a daily DCO2 above
        # 1 ppm replaces it and carries over to the next days
        if cco2 is not None and cco2 > c.co2_min:
            base = cco2
        else:
            base = series.base if series is not None else c.co2_default
        out = np.empty(n, dtype=_F)
        prev = _F(base)
        for i in range(n):
            v = None if dco2 is None else float(dco2[i])
            if v is not None and np.isfinite(v) and v > c.co2_min:
                prev = _F(v)
            out[i] = prev
        return out
    if series is None:
        raise ValueError("CO2 option M or D needs the CO2 file of the engine (StandardData/CO2048.WDA)")
    if opt == "D":
        return np.full(n, _F(series.base), dtype=_F)
    if opt != "M":
        raise NotImplementedError(f"CO2 option {option!r} is not ported (M, D, W are)")
    key = series.year * 1000 + series.doy
    first = int(days[0])
    before = np.nonzero(key <= first)[0]
    co2 = _F(series.co2[before[-1]]) if before.size else _F(series.co2[0]) if key.size else _F(series.base)
    exact = {int(k): _F(v) for k, v in zip(key.tolist(), series.co2.tolist(), strict=True)}
    out = np.empty(n, dtype=_F)
    for i, d in enumerate(days):
        co2 = exact.get(int(d), co2)
        out[i] = co2
    return out


@dataclass(frozen=True)
class DailyWeatherRecord:
    """The daily ``WEATHER`` values of a run's days (float32; ``days`` as ``YYYYDDD``)."""

    days: np.ndarray
    srad: np.ndarray
    tmax: np.ndarray
    tmin: np.ndarray
    rain: np.ndarray
    tavg: np.ndarray
    windsp: np.ndarray
    co2: np.ndarray
    dayl: np.ndarray
    xlat: float
    windht: float
    files: tuple[str, ...]


def _check_daily(
    want: Sequence[date],
    files: Sequence[str],
    srad: np.ndarray,
    tmax: np.ndarray,
    tmin: np.ndarray,
    c: WeatherInputCoefficients,
) -> None:
    """The other stops of ``DailyWeatherCheck`` on the simulated days (``REAL*4`` values): a daily
    radiation above :attr:`~WeatherInputCoefficients.srad_max` (ErrCode 2), and ``TMAX`` and ``TMIN``
    both zero at the hundredth of a degree (``NINT(TMAX*100.) == 0 .AND. NINT(TMIN*100.) == 0``,
    ErrCode 4: a record of zeros, not weather). Raises ``ValueError`` naming the first such day.

    Deliberately conservative, like the other checks of :func:`native_weather`: they run on every day
    built, which includes the days after maturity and the real-weather days added after the season,
    while DSSAT checks only the days it reads (and on the first day falls back to the next record
    instead of stopping). A treatment DSSAT completes can therefore be refused for a bad record after
    its end; the host side cannot know that end before the run, and such a record is an error in the
    weather file either way."""
    scale = _F(c.temp_zero_scale)
    zero = np.asarray(
        [nint(a * scale) == 0 and nint(b * scale) == 0 for a, b in zip(tmax, tmin, strict=True)]
    )
    for bad, what in (
        (srad > _F(c.srad_max), f"SRAD above {c.srad_max:g} MJ m-2 d-1"),
        (zero, "TMAX = TMIN = 0 (a record of zeros)"),
    ):
        if np.any(bad):
            first = want[int(np.argmax(bad))]
            raise ValueError(
                f"{list(files)}: {what} on {int(np.sum(bad))} simulated days, the first {first.isoformat()} "
                "(DSSAT stops on such a record, IPWTH_alt.for DailyWeatherCheck 1283-1288): check the "
                "weather file"
            )


def _site_latitude(site: dict[str, object], file: str) -> float:
    """The station latitude of the weather file's site line, refused when missing or unreadable.
    From the source (``IPWTH_alt.for`` 404-412, not run), DSSAT would not stop: it keeps its initial
    -99 or sets 0, and the day length would be that of a wrong latitude."""
    lat = site.get("LAT", site.get("WTHLAT"))
    if isinstance(lat, bool) or not isinstance(lat, (int, float)) or not np.isfinite(lat):
        raise ValueError(
            f"{file}: the weather site line has no readable LAT ({lat!r}); the day length needs the "
            "station latitude: give it in the file"
        )
    return float(lat)


#: the daily columns a run cannot do without
_DAILY = ("srad", "tmax", "tmin", "rain")


def station_frames(
    first: Path, want: Sequence[date], *, need_all: bool = True
) -> tuple[list[pd.DataFrame], list[str]]:
    """Host-side, read only: the daily frames of the weather file ``first`` and of the station's next
    annual files (``<INSI><YY>01.WTH``) until every day of ``want`` is held, and their names. Each
    later file is read with the first file's ``@DATE`` header (:func:`_with_first_header`).
    ``need_all=False`` stops at the first file that is missing instead of raising."""
    frames: list[pd.DataFrame] = []
    files: list[str] = []
    held: set[date] = set()
    need = set(want)
    path = first
    century = min(want).year // 100  # of the first file's YYDDD records; a next-year file names its own
    header: str | None = None
    while True:
        df = shared(read_wth, path, dssat_spans=True, century=century)  # read only
        own = shared(read_date_header, path)
        if header is None:
            header = own
        elif own != header:
            df = _with_first_header(path, df, own, header, century)
        frames.append(df)
        files.append(path.name)
        held.update(df["date"].dt.date)
        missing = sorted(need - held)
        if not missing:
            break
        nxt = _next_year_file(path, missing[0].year)
        if nxt == path or not nxt.is_file():
            if not need_all:
                break
            raise FileNotFoundError(f"weather for {missing[0]} not in {files} (next file {nxt.name} missing)")
        path = nxt
        century = missing[0].year // 100  # UAFD0001.WTH after UAFD9901.WTH holds 2000, not 1900
    return frames, files


def _with_first_header(
    path: Path, own: pd.DataFrame, own_header: str, header: str, century: int
) -> pd.DataFrame:
    """The next annual file ``path`` read as ``dscsm048`` reads it in a single run, with the first
    file's ``@DATE`` header (names and positions; ``IPWTH_alt.for`` 666-697 skips the new file's
    header), and a warning with the number of values that differ from the file's own header. In
    batch or sequence runs DSSAT may keep the header of the previous run's file instead
    (``IPWTH_alt.for`` 196, 340-498; from the source, not run): not modelled here."""
    eng = shared(read_wth, path, dssat_spans=True, century=century, header=header)  # read only
    changed = 0
    for name in sorted((set(own.columns) | set(eng.columns)) - {"date"}):
        a = own[name].to_numpy(dtype=float) if name in own.columns else np.full(len(own), np.nan)
        b = eng[name].to_numpy(dtype=float) if name in eng.columns else np.full(len(eng), np.nan)
        n = min(len(a), len(b))
        same = (a[:n] == b[:n]) | (np.isnan(a[:n]) & np.isnan(b[:n]))
        changed += int(np.sum(~same)) + abs(len(a) - len(b))
    if changed:
        warnings.warn(
            f"{path.name}: read with the first weather file's header, as dscsm048 does in a single run "
            f"(IPWTH_alt.for 666-697; batch or sequence runs may keep the previous run's header, from "
            f"the source, not run); {changed} values differ from a reading with the file's own header "
            f"({own_header.strip()!r} vs {header.strip()!r})",
            UserWarning,
            stacklevel=3,
        )
    return eng


def first_stop(df: pd.DataFrame, c: WeatherInputCoefficients = DSSAT_WEATHER_INPUT) -> int | None:
    """The position of the first daily record of ``df`` that :func:`native_weather` refuses because
    DSSAT stops on it (``IPWTH_alt.for`` DailyWeatherCheck 1283-1292: a missing value, negative rain or
    radiation, ``TMAX < TMIN``, radiation above the limit, a record of zeros); ``None``: no such record."""
    v = {k: df[k].to_numpy(dtype=float) if k in df.columns else np.full(len(df), np.nan) for k in _DAILY}
    bad = ~np.all([np.isfinite(a) for a in v.values()], axis=0)
    bad |= (v["rain"] < 0) | (v["srad"] < 0) | (v["tmax"] < v["tmin"]) | (v["srad"] > c.srad_max)
    scale = _F(c.temp_zero_scale)
    for i in np.nonzero(~bad & (np.abs(v["tmax"]) < 1.0) & (np.abs(v["tmin"]) < 1.0))[0]:
        bad[i] = nint(_F(v["tmax"][i]) * scale) == 0 and nint(_F(v["tmin"][i]) * scale) == 0
    hit = np.nonzero(bad)[0]
    return int(hit[0]) if hit.size else None


def _next_year_file(p: Path, year: int) -> Path:
    name = p.name
    if len(name) >= 12 and name[4:6].isdigit():
        return p.with_name(f"{name[:4]}{year % 100:02d}{name[6:]}")
    raise FileNotFoundError(f"{p.name}: cannot name the weather file of {year}")


def native_weather(
    wth: str | Path,
    days: Sequence[int],
    *,
    co2_option: str = "M",
    co2_file: str | Path | None = None,
    c: WeatherInputCoefficients = DSSAT_WEATHER_INPUT,
    w: DailyWeatherCoefficients = DSSAT486_WEATHER,
) -> DailyWeatherRecord:
    """Host-side: the weather record of ``days`` (``YYYYDDD``, consecutive, the first the simulation
    start) from the weather file ``wth`` of the first day (the ``WEATHERW`` file of ``DSSAT48.INP``)
    and, for option ``M`` / ``D``, the engine's ``co2_file`` (module docstring)."""
    want = yrdoy_dates(days)
    frames, files = station_frames(Path(wth), want)
    site: dict[str, object] = dict(frames[0].attrs["site"])
    have: dict[date, tuple[int, int]] = {}
    for fi, df in enumerate(frames):
        for i, d in enumerate(df["date"].dt.date):
            have.setdefault(d, (fi, i))

    where = np.asarray([have[d] for d in want], dtype=np.int64).reshape(len(want), 2)

    def col(name: str) -> np.ndarray:
        out = np.full(len(want), np.nan)
        for fi, df in enumerate(frames):
            if name in df.columns:
                on = where[:, 0] == fi
                out[on] = df[name].to_numpy(dtype=float)[where[on, 1]]
        return out

    srad, tmax, tmin, rain = (col(k) for k in ("srad", "tmax", "tmin", "rain"))
    for name, v in (("SRAD", srad), ("TMAX", tmax), ("TMIN", tmin), ("RAIN", rain)):
        if np.any(~np.isfinite(v)):
            raise ValueError(f"{files}: {name} missing on {int(np.sum(~np.isfinite(v)))} simulated days")
    if np.any(rain < 0) or np.any(srad < 0) or np.any(tmax < tmin):
        raise ValueError(f"{files}: negative rain / radiation or TMAX < TMIN (DSSAT stops, IPWTH 1283-1292)")
    tmax32, tmin32, rain32 = tmax.astype(_F), tmin.astype(_F), rain.astype(_F)
    _check_daily(want, files, srad.astype(_F), tmax32, tmin32, c)
    srad32 = np.maximum(srad.astype(_F), _F(c.srad_min)).astype(_F)
    xlat = _F(_site_latitude(site, files[0]))
    wh = site.get("WNDHT")
    windht = _F(wh) if isinstance(wh, (int, float)) and wh > 0 else _F(c.windht_default)
    doy = np.asarray([d.timetuple().tm_yday for d in want])
    sun = daylength486(doy, xlat, w)
    tavg = hourly_mean_temperature(tmax32, tmin32, sun, w)
    wind = col("wind")
    windsp = wind_at_2m(wind, windht, w)
    cc = site.get("CCO2", site.get("CO2"))
    cco2 = float(cc) if isinstance(cc, (int, float)) else None
    series = shared(read_co2_series, co2_file, c) if co2_file is not None else None  # read only
    dco2 = col("dco2") if any("dco2" in f.columns for f in frames) else col("co2")
    co2 = co2_daily(days, co2_option, series, cco2, dco2, c)
    return DailyWeatherRecord(
        days=np.asarray(days, dtype=np.int64),
        srad=srad32,
        tmax=tmax32,
        tmin=tmin32,
        rain=rain32,
        tavg=tavg,
        windsp=windsp,
        co2=co2,
        dayl=sun.dayl,
        xlat=float(xlat),
        windht=float(windht),
        files=tuple(files),
    )
