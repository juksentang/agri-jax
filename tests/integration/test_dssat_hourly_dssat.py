"""The hourly weather of DSSAT ``HMET`` (``agrijax.forcing.dssat_hourly``) against DSSAT-CSM v4.8.6.0.

* **(a) dump test**: every ``HMET`` call of the runs of the instrumented engine that dump every call
  (``dumps/tables/soil_temp_runs/cases/HMET/<EXP>_t<NN>.npz``, 17 treatments): the port, fed the dumped daily inputs, gives
  the dumped hourly arrays and daily means to REAL*4 rounding (``F32_REL`` and one ulp of the
  variable's scale, as ``test_rootwu_dssat.py``), and its host-side geometry the dumped ``DAYL``,
  ``SNUP``, ``SNDN``, ``ISINB``, ``S0N``;
* **(b) printed outputs**: on every treatment of the replay set of 183 treatments (:data:`SETS`,
  :data:`REPLAY_SET`), the daily ``TGAD``, ``TGRD``, ``PARD`` of ``Weather.OUT`` and ``TGAV`` of
  ``ETPhot.OUT`` of the plain reference runs (:data:`REF_RUNS`) within half a print unit, the port
  driven by the weather files of the run (:data:`EXPERIMENTS` ``/<EXP>/``) and the FileX environment modifications applied as ``WTHMOD`` does
  (a test-side transcription, checked first against the printed ``TMXD``, ``TMND``, ``SRAD``).

Skips (``allow_skip``) without the reference data (cluster only).
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from agrijax.forcing.dssat_hourly import (
    DSSAT486_HOURLY,
    dew_point_source,
    dssat_hourly_weather,
    hourly_geometry,
    tav_tamp_defaults,
)
from agrijax.forcing.dssat_weather import DSSAT486_WEATHER, SunTimes, daylength486, wind_at_2m
from agrijax.io.dssat.filex import read_filex
from agrijax.io.dssat.native_crop import weather_file_name
from agrijax.io.dssat.native_management import treatment_levels
from agrijax.io.dssat.outputs import read_out
from agrijax.io.dssat.wth import read_wth
from agrijax.port.data_layout import data_path

pytestmark = pytest.mark.allow_skip(reason="needs the DSSAT reference runs and dumps (cluster)")

#: REAL*4 rounding of the Fortran: a few ulp per operation (test_rootwu_dssat.py:54-55)
F32_REL = 2e-6
F32 = np.float32
TABLES = "dumps/tables/soil_temp_runs"
#: data layout of the reference runs: the treatment sets, the plain runs' outputs, the experiments
SETS = "soil_temp_runs/sets.json"
REF_RUNS = "soil_temp_runs/ref_n_off"
EXPERIMENTS = "soil_temp_runs/exp"
#: the key of the replay set (183 treatments) in :data:`SETS`
REPLAY_SET = "A_R"
HOURLY = {
    "TAIRHR": "tairhr", "RADHR": "radhr", "PARHR": "parhr", "FRDIFP": "frdifp", "FRDIFR": "frdifr",
    "AZZON": "azzon", "BETA": "beta", "RHUMHR": "rhumhr", "WINDHR": "windhr",
}  # fmt: skip
DAILY = {"TAVG": "tgroav", "TDAY": "tgrody", "PAR": "par"}


def _close(got: Any, want: Any) -> np.ndarray:
    """REAL*4 agreement: ``|a - b| <= F32_REL |b| + ulp(scale)``, scale the variable's largest value."""
    g, w = np.asarray(got, np.float64), np.asarray(want, np.float64)
    scale = float(np.max(np.abs(w))) if w.size else 1.0
    ulp = float(np.spacing(F32(max(scale, 1e-30))))
    return np.abs(g - w) <= F32_REL * np.abs(w) + ulp


# ------------------------------------------------------------------------------ (a) the dumps
def _bundles(data_dir: Path) -> list[Path]:
    d = data_path(data_dir, TABLES) / "cases" / "HMET"
    return sorted(d.glob("*.npz")) if d.is_dir() else []


def test_hmet_dumps(data_dir: Path) -> None:
    files = _bundles(data_dir)
    if not files:
        pytest.skip(f"no HMET dumps under {data_path(data_dir, TABLES)}")
    bad: list[str] = []
    n = 0
    for f in files:
        z = np.load(f, allow_pickle=False)
        date = np.asarray(z["date"], dtype=np.int64)
        i = lambda k, z=z: np.asarray(z[f"in.{k}"])  # noqa: E731
        o = lambda k, z=z: np.asarray(z[f"out.{k}"])  # noqa: E731
        doy = date % 1000
        xlat = float(i("XLAT")[0])
        sun = SunTimes(dayl=i("DAYL"), dec=i("DEC"), snup=i("SNUP"), sndn=i("SNDN"))
        ref_sun = daylength486(doy, F32(xlat), DSSAT486_WEATHER)
        # DAYLEN of the host side equals the day length HMET got, unless WTHMOD replaced it
        if not _day_length_modified(data_dir, f.stem):
            for k in ("dayl", "snup", "sndn"):
                ok = _close(getattr(ref_sun, k), getattr(sun, k))
                if not ok.all():
                    bad.append(f"{f.stem} {k.upper()}: {int((~ok).sum())} days")
        geo = hourly_geometry(doy, xlat, float(i("REFHT")[0]), float(i("WINDHT")[0]), sun=sun)
        for k, name in (("ISINB", "isinb"),):
            ok = _close(getattr(geo, name), i(k))
            if not ok.all():
                bad.append(f"{f.stem} {k}: {int((~ok).sum())} days")
        a = lambda k, i=i: jnp.asarray(i(k), jnp.float32)  # noqa: E731
        out = dssat_hourly_weather(geo, a("TMAX"), a("TMIN"), a("SRAD"), a("PAR"), a("TDEW"), a("WINDSP"))
        for k, name in (*HOURLY.items(), *DAILY.items()):
            if k == "AZZON":
                # asin is ill-conditioned near +-90 deg (sun due east / west): compare its sine
                ok = _close(
                    np.sin(np.radians(np.asarray(out.azzon, float))), np.sin(np.radians(o(k).astype(float)))
                )
            else:
                ok = _close(getattr(out, name), o(k))
            if not ok.all():
                j = int(np.argmax(~ok.reshape(ok.shape[0], -1).all(axis=-1)))
                bad.append(
                    f"{f.stem} {k}: {int((~ok).sum())} values, first day {int(date[j])} "
                    f"max diff {float(np.max(np.abs(np.asarray(getattr(out, name), float) - o(k)))):.3e}"
                )
        n += date.shape[0]
    assert n > 0
    assert not bad, bad[:30]


def _day_length_modified(data_dir: Path, stem: str) -> bool:
    """Whether the FileX environment modifications of treatment ``stem`` (``<EXP>_t<NN>``) change
    the day length (``EDAY``)."""
    exp, t = stem.rsplit("_t", 1)
    fx = data_path(data_dir, EXPERIMENTS) / exp / f"{exp}.SBX"
    if not fx.is_file():
        return False
    level = int(treatment_levels(read_filex(fx), int(t)).get("ME", 0) or 0)
    return (
        any(_wthset(*m.get("DAY", ("A", 0.0))) != (0.0, 1.0) for _, m in _environment(fx, level))
        if level
        else False
    )


# ------------------------------------------------------------------------------ (b) the printed outputs
_ENV_ORDER = ("DAY", "RAD", "MAX", "MIN", "RAIN", "CO2", "DEW", "WIND")


def _environment(fx: Path, level: int) -> list[tuple[int, dict[str, tuple[str, float]]]]:
    """The ``*ENVIRONMENT MODIFICATIONS`` rows of ``level`` (date ``YYDDD``, ``{variable: (type,
    amount)}``), from the FileX text."""
    rows, on = [], False
    for ln in fx.read_text(encoding="latin-1").splitlines():
        if ln.startswith("*"):
            on = ln.upper().startswith("*ENVIRONMENT")
            continue
        if not on or ln.startswith("@") or not ln.strip() or ln.lstrip().startswith("!"):
            continue
        parts = ln.split(None, 2)
        if len(parts) < 3 or int(parts[0]) != level:
            continue
        mods = re.findall(r"([ASMR])\s*(-?\d*\.?\d+)", parts[2])
        rows.append((int(parts[1]), {v: (t, float(a)) for v, (t, a) in zip(_ENV_ORDER, mods, strict=False)}))
    return rows


def _wthset(t: str, amount: float) -> tuple[float, float]:
    """``WTHSET`` (``Weather/WTHMOD.for``): the offset and the factor of one variable."""
    if t == "A" and abs(amount) > 1e-5:
        return amount, 1.0
    if t == "S" and abs(amount) > 1e-5:
        return -amount, 1.0
    if t == "M" and abs(amount - 1.0) > 1e-5:
        return 0.0, amount
    if t == "R":
        return amount, 0.0
    return 0.0, 1.0


def _decl(dayl: float, xlat: float) -> float:
    """``DECL`` (``Weather/SOLAR.for:170-198``), float32."""
    pi = F32(3.14159)
    rad = F32(pi / F32(180.0))
    if 0.0 <= xlat < 0.1:
        lat1, dl = F32(0.1), F32(12.00573)
    elif -0.1 < xlat < 0.0:
        lat1, dl = F32(-0.1), F32(11.99427)
    else:
        lat1, dl = F32(xlat), F32(dayl)
    sc = F32(math.sin(float((dl - F32(12.0)) / F32(24.0) * pi)))
    return float(F32(F32(math.atan(float(sc / F32(math.tan(float(rad * lat1)))))) / rad))


def _yyddd(d: int) -> int:
    return (d // 1000 % 100) * 1000 + d % 1000


def _run_weather(exp_dir: Path, exp: str, trno: int, days: np.ndarray) -> dict[str, Any]:
    """The daily values ``HMET`` reads on ``days`` (``YYYYDDD``): the weather files, ``WTHMOD``,
    the 2 m wind and the missing ``TDEW`` rule of ``weathr.for``."""
    x = read_filex(exp_dir / f"{exp}.SBX")
    tr = treatment_levels(x, trno)
    wsta = str(x["FIELDS"][int(tr["FL"])]["WSTA"])
    years = sorted({int(d) // 1000 for d in days})
    frames = []
    site: dict[str, Any] = {}
    for y in years:
        p = exp_dir / weather_file_name(wsta, y)
        if p.is_file():
            df = read_wth(p, dssat_spans=True, century=y // 100)
            site = site or dict(df.attrs["site"])
            frames.append(df)
    by_day: dict[int, Any] = {}
    for df in frames:
        for _, r in df.iterrows():
            by_day.setdefault(int(r["date"].strftime("%Y%j")), r)
    if any(int(d) not in by_day for d in days):  # a file that holds more than its own year
        for p in sorted(exp_dir.glob(f"{wsta[:4]}*.WTH")):
            df = read_wth(p, dssat_spans=True)
            site = site or dict(df.attrs["site"])
            for _, r in df.iterrows():
                by_day.setdefault(int(r["date"].strftime("%Y%j")), r)
    # a missing first day: the weather reader falls back to the next record (IPWTH_alt.for
    # DailyWeatherCheck), so the start day reads the first day the files have
    first = int(days[0]) if int(days[0]) in by_day else min(k for k in by_day if k > int(days[0]))
    rows = [by_day[int(d) if j else first] for j, d in enumerate(days)]

    def col(*names: str) -> np.ndarray:
        for n in names:
            if n in rows[0].index:
                return np.asarray([float(r[n]) for r in rows])
        return np.full(len(rows), np.nan)

    w: dict[str, Any] = {
        "srad": col("srad"), "tmax": col("tmax"), "tmin": col("tmin"), "par": col("par"),
        "tdew": col("tdew", "dewp"), "rhum": col("rhum"), "wind": col("wind"),
    }  # fmt: skip
    xlat = float(site.get("LAT", 0.0))
    wh = site.get("WNDHT")
    windht = float(wh) if isinstance(wh, (int, float)) and wh > 0 else 2.0
    rh = site.get("REFHT")
    refht = float(rh) if isinstance(rh, (int, float)) and rh > 0 else 1.5
    doy = np.asarray(days) % 1000
    sun = daylength486(doy, F32(xlat), DSSAT486_WEATHER)
    dayl, dec, snup, sndn = (np.array(v, dtype=F32) for v in (sun.dayl, sun.dec, sun.snup, sun.sndn))
    w = {k: np.asarray(v, dtype=F32) for k, v in w.items()}  # the REAL*4 values of the reference
    w["tdew"] = np.where(np.isfinite(w["tdew"]), w["tdew"], F32(-99.0))
    w["wind"] = np.where(np.isfinite(w["wind"]), w["wind"], F32(-99.0))
    w["par"] = np.where(np.isfinite(w["par"]), w["par"], F32(-99.0))
    env = _environment(exp_dir / f"{exp}.SBX", int(tr.get("ME", 0) or 0)) if int(tr.get("ME", 0) or 0) else []
    adj = {v: (0.0, 1.0) for v in _ENV_ORDER}
    for j, d in enumerate(days):
        act = [m for dt, m in env if _yyddd(int(d)) >= dt]
        if not act:
            continue
        adj = {v: _wthset(*act[-1].get(v, ("A", 0.0))) for v in _ENV_ORDER}

        def on(v: str, adj: dict[str, tuple[float, float]] = adj) -> bool:
            a, f = adj[v]
            return abs(a) > 0.001 or abs(f - 1.0) > 0.0001

        def mod(v: str, x: Any, adj: dict[str, tuple[float, float]] = adj) -> Any:
            a, f = adj[v]
            return F32(F32(a) + F32(x) * F32(f))

        if on("DAY"):
            dayl[j] = mod("DAY", dayl[j])
            snup[j] = F32(F32(12.0) - dayl[j] / F32(2.0))
            sndn[j] = F32(F32(12.0) + dayl[j] / F32(2.0))
            dec[j] = F32(_decl(float(dayl[j]), xlat))
        if on("RAD"):
            hold = max(F32(0.05), mod("RAD", w["srad"][j]))
            if w["par"][j] > 0:
                w["par"][j] = F32(w["par"][j] * hold / w["srad"][j])
            w["srad"][j] = hold
        if on("MAX"):
            w["tmax"][j] = mod("MAX", w["tmax"][j])
        if on("MIN"):
            w["tmin"][j] = mod("MIN", w["tmin"][j])
        if on("DEW"):
            w["tdew"][j] = mod("DEW", w["tdew"][j])
        if on("WIND"):
            w["wind"][j] = mod("WIND", w["wind"][j])
    w["srad"] = np.maximum(w["srad"], F32(0.0))
    w["windsp"] = wind_at_2m(np.where(w["wind"] > 0, w["wind"], np.nan), windht, DSSAT486_WEATHER)
    w["source"] = dew_point_source(np.where(w["tdew"] > -90.0, w["tdew"], np.nan), w["rhum"], DSSAT486_HOURLY)
    w["sun"] = SunTimes(dayl=dayl, dec=dec, snup=snup, sndn=sndn)
    w.update(xlat=xlat, refht=refht, windht=windht, doy=doy)
    # TAV / TAMP of the weather header as IPWTH passes them (missing or <= 0: the defaults)
    num = lambda v: float(v) if isinstance(v, (int, float)) else None  # noqa: E731
    w["tav"], w["tamp"] = tav_tamp_defaults(num(site.get("TAV")), num(site.get("AMP")))
    return w


def _half(series: Any) -> float:
    """Half the print unit of a printed column (its decimals)."""
    dec = 0
    for v in series:
        s = str(v)
        if "." in s:
            dec = max(dec, len(s.split(".")[1]))
    return 0.5 * 10.0 ** (-dec)


@pytest.fixture(scope="module")
def sets(data_dir: Path) -> dict[str, Any]:
    p = data_path(data_dir, SETS)
    if not p.is_file():
        pytest.skip(f"no treatment sets at {p}")
    return json.loads(p.read_text())


def _printed(path: Path, trno: int) -> Any:
    df = read_out(path, missing_to_nan=False)
    return df.loc[df["TRNO"] == trno].reset_index(drop=True)


def _raw_text_columns(path: Path, trno: int, cols: tuple[str, ...]) -> dict[str, list[str]]:
    """The printed text of ``cols`` for treatment ``trno`` (to read the print unit)."""
    out: dict[str, list[str]] = {c: [] for c in cols}
    cur, head = None, None
    for ln in path.read_text(encoding="latin-1").splitlines():
        m = re.match(r"^\s*TREATMENT\s+(\d+)", ln)
        if m:
            cur = int(m.group(1))
        if ln.startswith("@"):
            head = ln[1:].split()
            continue
        if head and cur == trno and ln.strip() and ln[:1] == " " and ln.split()[0].isdigit():
            vals = ln.split()
            for c in cols:
                if c in head and len(vals) == len(head):
                    out[c].append(vals[head.index(c)])
    return out


def test_printed_daily_temperatures_and_par(data_dir: Path, sets: dict[str, Any]) -> None:
    ref = data_path(data_dir, REF_RUNS)
    exps = data_path(data_dir, EXPERIMENTS)
    bad: list[str] = []
    n_days = 0
    for key in sets[REPLAY_SET]:
        exp, t = key.rsplit("_t", 1)
        trno = int(t)
        wo = _printed(ref / exp / "Weather.OUT", trno)
        days = (wo["YEAR"].astype(int) * 1000 + wo["DOY"].astype(int)).to_numpy()
        w = _run_weather(exps / exp, exp, trno, days)
        # the inputs first: the transcription of the weather chain reproduces the printed inputs
        for c, k in (("TMXD", "tmax"), ("TMND", "tmin"), ("SRAD", "srad")):
            text = _raw_text_columns(ref / exp / "Weather.OUT", trno, (c,))[c]
            h = _half(text) + 1e-6
            d = np.abs(np.asarray(w[k], float) - wo[c].to_numpy(float))
            if (d > h).any():
                bad.append(f"{key} input {c}: {int((d > h).sum())} days off (max {d.max():.3f})")
        geo = hourly_geometry(w["doy"], w["xlat"], w["refht"], w["windht"], sun=w["sun"])
        a = lambda v: jnp.asarray(v, jnp.float32)  # noqa: E731
        out = dssat_hourly_weather(
            geo, a(w["tmax"]), a(w["tmin"]), a(w["srad"]), a(w["par"]), a(w["tdew"]), a(w["windsp"]),
            rhum=a(w["rhum"]), dew_source=w["source"],
        )  # fmt: skip
        text = _raw_text_columns(ref / exp / "Weather.OUT", trno, ("TGAD", "TGRD", "PARD"))
        for c, name in (("TGAD", "tgroav"), ("TGRD", "tgrody"), ("PARD", "par")):
            h = _half(text[c]) + 1e-6
            d = np.abs(np.asarray(getattr(out, name), float) - wo[c].to_numpy(float))
            if (d > h).any():
                j = int(np.argmax(d > h))
                bad.append(f"{key} {c}: {int((d > h).sum())} days, first {int(days[j])} diff {d[j]:.4f}")
        et = _printed(ref / exp / "ETPhot.OUT", trno)
        etd = (et["YEAR"].astype(int) * 1000 + et["DOY"].astype(int)).to_numpy()
        pos = {int(d): i for i, d in enumerate(days)}
        idx = np.asarray([pos[int(d)] for d in etd])
        h = _half(_raw_text_columns(ref / exp / "ETPhot.OUT", trno, ("TGAV",))["TGAV"]) + 1e-6
        d = np.abs(
            np.asarray(out.tgroav, float)[np.asarray(idx, dtype=np.int64)] - et["TGAV"].to_numpy(float)
        )
        if (d > h).any():
            bad.append(f"{key} TGAV: {int((d > h).sum())} days (max {d.max():.4f})")
        n_days += days.shape[0]
    assert len(sets[REPLAY_SET]) == 183 and n_days > 0
    assert not bad, bad[:40]
