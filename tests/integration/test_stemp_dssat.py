"""DSSAT ``STEMP`` / ``SOILT`` (``agrijax.processes.soil_heat``) against DSSAT-CSM v4.8.6.0.

* **(b) dump test**: every ``STEMP`` call (``SEASINIT`` and ``RATE``) of the runs of the instrumented
  engine that dump every call (``dumps/tables/soil_temp_runs/cases/STEMP/<EXP>_t<NN>.npz``, 17
  treatments, the water-off UCEA7701 t1 among them): fed the dumped entry (soil, ``SW``, weather,
  the ``SAVE``d ``TMA``, ``ATOT``, ``TDL``), the port gives the dumped exit ``ST``, ``SRFTEMP``,
  ``TMA``, ``ATOT``, ``TDL`` and, at ``SEASINIT``, the saved ``DSMID`` and ``CUMDPT`` to REAL*4
  rounding (``F32_REL``, one ulp of the scale, as ``test_rootwu_dssat.py``); ``ST`` and ``TMA`` are
  rounded by the reference to 3 and 4 decimals, so a value whose unrounded float32 lies at a
  rounding boundary may differ by one rounding step: counted and bounded, never more than one step;
* **(c) replay of the day's STEMP entry**: on every treatment of the replay set (183 treatments,
  :data:`REPLAY_SET`; the 7 water-off runs through the ``DUL`` profile), the season from
  ``SEASINIT`` on the run's initial soil (native soil chain) and weather, every ``RATE`` day driven by
  the run's ``STEMP`` entry table (:data:`STEMP_IN`: the day's ``SOILPROP``, which ``SOILDYN``
  changes in most runs, ``SW``, ``TAVG``, ``SRAD``, ``TMAX``), against the ``ST`` of the run's
  ``SPAM`` exit table (``<EXP>_t<NN>_spam.npz``): ``SEASINIT`` to REAL*4 everywhere (it runs ``HMET``
  on the start day's weather with the next day's day length and reads the first simulated day's
  ``DOY``, both measured on the dumps of (b)); every day's ``ST`` to REAL*4 or one rounding step off,
  the steps counted over all 183 runs (:data:`STEP_FRACTION_REPLAY`); the entry ``SW`` equals the
  ``SPAM`` exit ``SW`` of the day and the carried ``TDL`` enters every call as the reference's, bit for bit;
* **(d) printed outputs**: on the 176 water-on treatments of the replay set (:data:`PRINTED_SET`),
  every layer and day of ``SoilTemp.OUT`` of the plain reference runs (:data:`REF_RUNS`) within one
  print unit (0.1 degC), the season run from ``SEASINIT`` on the run's soil (the native soil chain,
  bulk density matched to the layers), weather (``TAVG`` from the hourly forcing) and the printed
  start-of-day soil water of ``SoilWat.OUT`` (printed to 3 decimals).

Skips (``allow_skip``) without the reference data (cluster only).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agrijax.iface.surface import DssatSoilTemperature, SoilAlbedo
from agrijax.port.data_layout import data_path
from agrijax.processes.soil_heat import (
    SoilTempParams,
    SoilTempState,
    SoilTempWeather,
    stemp_dssat486,
    stemp_initial,
)
from agrijax.processes.soil_heat.stemp import SoilTempDaySoil

pytestmark = pytest.mark.allow_skip(reason="needs the DSSAT reference runs and dumps (cluster)")

F32_REL = 2e-6
F32 = np.float32
TABLES = "dumps/tables/soil_temp_runs"
#: data layout of the reference runs: the treatment sets, the plain runs' outputs, the experiments
SETS = "soil_temp_runs/sets.json"
REF_RUNS = "soil_temp_runs/ref_n_off"
EXPERIMENTS = "soil_temp_runs/exp"
#: keys in :data:`SETS`: the replay set (183 treatments), its water-off runs, its water-on runs with
#: a printed ``SoilTemp.OUT`` (176)
REPLAY_SET, WATER_OFF_SET, PRINTED_SET = "A_R", "water_off", "soiltemp"
SEASINIT, RATE = 2, 3
_STEP = {"ST": 1e-3, "TMA": 1e-4}


def _close(got: Any, want: Any) -> np.ndarray:
    g, w = np.asarray(got, np.float64), np.asarray(want, np.float64)
    scale = float(np.max(np.abs(w))) if w.size else 1.0
    return np.abs(g - w) <= F32_REL * np.abs(w) + float(np.spacing(F32(max(scale, 1e-30))))


def _chr(v: Any) -> str:
    b = np.asarray(v).reshape(-1)[0]
    return (b.decode() if isinstance(b, bytes) else str(b)).strip().upper()


def _params(z: Any, j: int, nl: int) -> SoilTempParams:
    a = lambda k: jnp.asarray(np.asarray(z[f"in.SOILPROP%{k}"][j])[:nl], jnp.float32)  # noqa: E731
    s = lambda k: jnp.asarray(np.asarray(z[f"in.{k}"][j]), jnp.float32)  # noqa: E731
    metmp = _chr(z["in.ISWITCH%METMP"][j])
    return SoilTempParams(
        ds=a("DS"), dlayr=a("DLAYR"), bd=a("BD"), ll=a("LL"), dul=a("DUL"), xlat=s("XLAT"), tav=s("TAV"),
        tamp=s("TAMP"), water=_chr(z["in.ISWITCH%ISWWAT"][j]) == "Y", method=metmp if metmp in ("D", "R") else "D",
    )  # fmt: skip


def _weather(z: Any, j: int) -> SoilTempWeather:
    s = lambda k: jnp.asarray(np.asarray(z[f"in.{k}"][j]), jnp.float32)  # noqa: E731
    doy = int(np.asarray(z["in.CONTROL%YRDOY"][j])) % 1000
    return SoilTempWeather(doy=jnp.asarray(doy, jnp.float32), srad=s("SRAD"), tmax=s("TMAX"), tavg=s("TAVG"))


def _compare(tag: str, got: Any, want: Any, var: str, bad: list[str], steps: dict[str, int]) -> None:
    g, w = np.asarray(got, np.float64), np.asarray(want, np.float64)
    ok = _close(g, w)
    if ok.all():
        return
    step = _STEP.get(var)
    if step is not None and np.all(np.abs(g - w)[~ok] <= step * 1.01):
        steps[var] = steps.get(var, 0) + int((~ok).sum())
        return
    bad.append(f"{tag} {var}: {int((~ok).sum())} values, max diff {float(np.max(np.abs(g - w))):.3e}")


def test_stemp_dumps(data_dir: Path) -> None:
    d = data_path(data_dir, TABLES) / "cases" / "STEMP"
    files = sorted(d.glob("*.npz")) if d.is_dir() else []
    if not files:
        pytest.skip(f"no STEMP dumps under {d}")
    rate = jax.jit(stemp_dssat486)
    bad: list[str] = []
    steps: dict[str, int] = {}
    n = {"seasinit": 0, "rate": 0, "values": 0}
    for f in files:
        z = np.load(f, allow_pickle=False)
        # the call's DYNAMIC is CONTROL % DYNAMIC (in.DYNAMIC is the SAVEd local of the last call)
        dyn = np.asarray(z["in.CONTROL%DYNAMIC"]).reshape(-1)
        for j in np.nonzero((dyn == SEASINIT) | (dyn == RATE))[0]:
            nl = int(np.asarray(z["in.SOILPROP%NLAYR"][j]))
            p = _params(z, int(j), nl)
            wx = _weather(z, int(j))
            sw = jnp.asarray(np.asarray(z["in.SW"][j])[:nl], jnp.float32)
            msalb = jnp.asarray(np.asarray(z["in.SOILPROP%MSALB"][j]), jnp.float32)
            tag = f"{f.stem} call {int(z['call'][j])} ({int(z['date'][j])})"
            if dyn[j] == SEASINIT:
                own, rec = stemp_initial(p, sw, msalb, wx)
                n["seasinit"] += 1
            else:
                state = SoilTempState(
                    tma=jnp.asarray(z["in.TMA"][j], jnp.float32),
                    atot=jnp.asarray(z["in.ATOT"][j], jnp.float32),
                    tdl=jnp.asarray(z["in.TDL"][j], jnp.float32),
                    dsmid=jnp.asarray(np.asarray(z["in.DSMID"][j])[:nl], jnp.float32),
                    cumdpt=jnp.asarray(z["in.CUMDPT"][j], jnp.float32),
                    sw=sw,
                    albedo=SoilAlbedo(msalb=msalb, swalb=msalb),
                    soil_temp=DssatSoilTemperature.constant(nl, 0.0, jnp.float32),
                )
                new = rate(state, p, wx)
                own, rec = new, new.soil_temp
                n["rate"] += 1
            o = lambda k, z=z, j=j: np.asarray(z[f"out.{k}"][j])  # noqa: E731
            _compare(tag, rec.st, o("ST")[:nl], "ST", bad, steps)
            _compare(tag, rec.srftemp, o("SRFTEMP"), "SRFTEMP", bad, steps)
            _compare(tag, own.tma, o("TMA"), "TMA", bad, steps)
            _compare(tag, own.atot, o("ATOT"), "ATOT", bad, steps)
            _compare(tag, own.tdl, o("TDL"), "TDL", bad, steps)
            n["values"] += nl + 8
            if dyn[j] == SEASINIT:
                # the layer midpoints and the profile depth STEMP saves for the season
                _compare(tag, own.dsmid, o("DSMID")[:nl], "DSMID", bad, steps)
                _compare(tag, own.cumdpt, o("CUMDPT"), "CUMDPT", bad, steps)
                n["values"] += nl + 1
    assert n["seasinit"] > 0 and n["rate"] > 0, n
    assert not bad, bad[:30]
    # a rounding step only where the float32 value sits at a NINT boundary: rare
    assert sum(steps.values()) <= 1e-3 * n["values"], (steps, n)


# ------------------------------------------------------------------------------ (d) SoilTemp.OUT
def _sets(data_dir: Path) -> dict[str, Any]:
    p = data_path(data_dir, SETS)
    if not p.is_file():
        pytest.skip(f"no treatment sets at {p}")
    return json.loads(p.read_text())


def _rows(path: Path, trno: int) -> tuple[list[str], list[list[str]], dict[str, float]]:
    """Header, rows and the ``! TAV`` / ``! TAMP`` lines of treatment ``trno`` of a daily OUT file."""
    head: list[str] = []
    rows: list[list[str]] = []
    extra: dict[str, float] = {}
    cur = None
    for ln in path.read_text(encoding="latin-1").splitlines():
        m = re.match(r"^\s*TREATMENT\s+(\d+)", ln)
        if m:
            cur = int(m.group(1))
            continue
        if cur != trno:
            continue
        m = re.match(r"^!\s*(TAV|TAMP)\s*=\s*(-?[\d.]+)", ln)
        if m:
            extra[m.group(1)] = float(m.group(2))
        if ln.startswith("@"):
            head = ln[1:].split()
            continue
        if head and ln.strip() and ln.split()[0].isdigit():
            rows.append(ln.split())
    return head, rows, extra


def _f32(v: Any) -> Any:
    return jnp.asarray(np.asarray(v, dtype=np.float64), jnp.float32)


def _hourly_module() -> Any:
    """The weather chain of ``test_dssat_hourly_dssat.py`` (weather files, ``WTHMOD``), loaded by path."""
    import importlib.util

    path = Path(__file__).with_name("test_dssat_hourly_dssat.py")
    spec = importlib.util.spec_from_file_location("_c1_hourly_weather", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _season_error(
    p: SoilTempParams, wx: dict[str, Any], st_rows: list[list[str]], sh: list[str], sw_by_das: Any
) -> tuple[float, int]:
    """Largest |port - SoilTemp.OUT| over the season: SEASINIT on the start day (``wx`` entry 0,
    ``DAS = 0``), then RATE on every printed day (``wx`` entries 1 ...)."""
    a = lambda v: jnp.asarray(np.asarray(v, dtype=np.float64), jnp.float32)  # noqa: E731
    rate = jax.jit(stemp_dssat486)

    def day(j: int) -> SoilTempWeather:
        return SoilTempWeather(
            doy=a(wx["doy"][j]), srad=a(wx["srad"][j]), tmax=a(wx["tmax"][j]), tavg=a(wx["tavg"][j])
        )

    das0 = int(st_rows[0][2])
    msalb = a(0.13)  # METMP = D: the albedo is not read
    own, rec = stemp_initial(p, sw_by_das(das0 - 1), msalb, day(0))
    s = SoilTempState(
        tma=own.tma, atot=own.atot, tdl=own.tdl, dsmid=own.dsmid, cumdpt=own.cumdpt, sw=sw_by_das(das0 - 1),
        albedo=SoilAlbedo(msalb=msalb, swalb=msalb), soil_temp=rec,
    )  # fmt: skip
    ts_cols = [c for c in sh if re.fullmatch(r"TS\d+D", c)]
    worst, n = 0.0, 0
    for j, r in enumerate(st_rows):
        s = rate(s.replace(sw=sw_by_das(int(r[2]) - 1)), p, day(j + 1))
        printed = np.asarray([float(r[sh.index(c)]) for c in ts_cols])
        got = np.concatenate([[float(s.soil_temp.srftemp)], np.asarray(s.soil_temp.st, float)])[
            : printed.size
        ]
        worst = max(worst, float(np.max(np.abs(got - printed))))
        n += printed.size
    return worst, n


def _soil_dirs() -> list[Path]:
    import os

    from agrijax.port.run_fortran import DEFAULT_DSSAT_ENGINE

    engine = Path(os.environ.get("AGRI_JAX_DSSAT", str(DEFAULT_DSSAT_ENGINE))).expanduser()
    dirs = [d for d in (engine / "example_data" / "Soil", engine / "Soil") if d.is_dir()]
    if not dirs:
        pytest.skip(f"no DSSAT soil directory under {engine}")
    return dirs


def _run_soil(exp_dir: Path, exp: str, trno: int, soil_dirs: list[Path]) -> tuple[Any, np.ndarray, str] | str:
    """The run's ``SOILPROP`` (native soil chain), its bulk density on the layers (``SOILDYN``'s
    1.2 g cm-3 where the soil file has none, ``SOILDYN.for:510-511``) and ``METMP``; or the reason
    the run cannot be driven here."""
    from agrijax.io.dssat.filex import read_filex
    from agrijax.io.dssat.native_management import treatment_levels
    from agrijax.io.dssat.native_soil import find_soil_profile, lmatch, native_soil

    x = read_filex(exp_dir / f"{exp}.SBX")
    tr = treatment_levels(x, trno)
    fl = x["FIELDS"][int(tr["FL"])]
    meth = x.get("SIMULATION CONTROLS", {}).get(int(tr.get("SM", 0) or 0), {}).get("METHODS", {})
    metmp = str(meth.get("METMP", "D") or "D").strip().upper()[:1] or "D"
    if metmp not in ("D", "R", "E"):
        metmp = "D"  # IPSIM.for:701: any other code than E, D, R is D
    if metmp != "D":
        return f"METMP {metmp} (the albedo record of the day is not driven here)"
    mesol = str(meth.get("MESOL", "2") or "2").strip() or "2"
    prof = find_soil_profile(str(fl["ID_SOIL"]), soil_dirs)
    soil = native_soil(prof, mesol)
    if "SBDM" not in prof.layers:
        return "no bulk density column in the soil file"
    sbdm = np.asarray(prof.layers["SBDM"], dtype=np.float64)
    sbdm = np.where(np.isfinite(sbdm) & (sbdm > 0), sbdm, 0.0).astype(np.float32)
    bd = np.round(lmatch(soil.zlayr, sbdm, soil.ds), 2)
    return soil, np.where(bd < 0.001, 1.2, bd), metmp


def _tavg_with_start_day(w: dict[str, Any], hmt: Any, coeffs: Any) -> np.ndarray:
    """``TAVG`` of the days of ``w`` (entry 0 the simulation start): ``WEATHR``'s SEASINIT runs ``HMET``
    on the start day's ``TMAX`` / ``TMIN`` with the day length of the first simulated day (measured
    on the ``HMET`` dumps of the instrumented engine: the SEASINIT call's ``DAYL`` is the next day's)."""
    from agrijax.forcing.dssat_weather import SunTimes

    sun = w["sun"]
    tavg = np.asarray(hmt(w["tmax"], w["tmin"], sun, coeffs), dtype=F32)
    nxt = SunTimes(*(np.asarray(getattr(sun, k))[1:2] for k in ("dayl", "dec", "snup", "sndn")))
    tavg[0] = np.asarray(hmt(w["tmax"][:1], w["tmin"][:1], nxt, coeffs))[0]
    return tavg


def _yrdoy_prev(d: int) -> int:
    from datetime import date, timedelta

    y, j = divmod(int(d), 1000)
    p = date(y, 1, 1) + timedelta(days=j - 2)
    return p.year * 1000 + p.timetuple().tm_yday


# ------------------------------------------------------------------------------ (c) the day's STEMP entry
#: ST values one rounding step off, as a fraction of the replayed ST values (a run's ST reaches the
#: 3-decimal rounding through 60-200 days of float32 sums, so a value within a few ulp of a NINT
#: boundary rounds the other way; measured 2026-10-31 over all 183 runs driven by the STEMP entry
#: table: 130 of the 270426 ST values, 0.048 %, each one step; the bound leaves a factor of about 4)
STEP_FRACTION_REPLAY = 2e-3


#: the ``STEMP`` RATE entry table of a run (a replay-driver table): ``SW``, ``TAVG``, ``SRAD``, ``TMAX``, ``TDL`` and the
#: day's ``SOILPROP`` (``BD``, ``DS``, ``DLAYR``, ``LL``, ``DUL``, ``NLAYR``) at the call
#: ``SPAM/SPAM.for:261``, one record per RATE day
STEMP_IN = "stemp_in"


def _entry(values: dict[str, Any], name: str) -> np.ndarray:
    """A field of an entry table by its Fortran name: an argument as ``<NAME>``, a ``SOILPROP``
    component as ``SOILPROP%<NAME>`` (a routine's derived-type argument) or ``<NAME>`` (a probe's
    copy); the tables keep upper-case names. Neither fails with the table's keys (never a skip)."""
    for k in (name, f"SOILPROP%{name}"):
        if k in values:
            return np.asarray(values[k])
    raise AssertionError(f"{name} not in the table: {sorted(values)}")


def _replay(data_dir: Path) -> list[dict[str, Any]]:
    """One record per run of the replay set: the ``SEASINIT`` and daily comparisons
    (out-of-tolerance messages, rounding steps, value counts) and the largest daily ``|ST - table|``.
    Every RATE day is driven by the run's ``STEMP`` entry table (:data:`STEMP_IN`: the day's
    ``SOILPROP``, ``SW`` and weather as ``STEMP`` received them); the entry ``SW`` is checked against
    the ``SPAM`` exit ``SW`` of the day and the port's carried ``TDL`` against the entry's."""
    from agrijax.forcing.dssat_weather import DSSAT486_WEATHER, hourly_mean_temperature
    from agrijax.port import dumps

    root = data_path(data_dir, TABLES)
    sets = _sets(data_dir)
    keys = sets[REPLAY_SET]
    tables = ("spam", STEMP_IN)
    if not all(
        (root / f"{k.rsplit('_t', 1)[0]}_t{int(k.rsplit('_t', 1)[1]):02d}_{tab}.npz").is_file()
        for k in keys
        for tab in tables
    ):
        pytest.skip(f"no {' / '.join(tables)} tables under {root}")
    soil_dirs = _soil_dirs()
    hourly = _hourly_module()
    exps = data_path(data_dir, EXPERIMENTS)
    ref = data_path(data_dir, REF_RUNS)
    water_off = set(sets[WATER_OFF_SET])
    rate = jax.jit(stemp_dssat486)
    records: list[dict[str, Any]] = []
    for key in keys:
        exp, t = key.rsplit("_t", 1)
        trno = int(t)
        rec_: dict[str, Any] = {"key": key, "error": None}
        records.append(rec_)
        run = _run_soil(exps / exp, exp, trno, soil_dirs)
        if isinstance(run, str):
            rec_["error"] = run
            continue
        soil, bd, _ = run
        nl = soil.nl
        tab, _ = dumps.load_table(root / f"{exp}_t{trno:02d}_spam.npz")
        dyn = np.asarray(tab.values["DYNAMIC"]).reshape(-1)
        st_all, sw_all = np.asarray(tab.values["ST"]), np.asarray(tab.values["SW"])
        init = np.nonzero(dyn == SEASINIT)[0]
        rows = np.nonzero(dyn == RATE)[0]
        dates = np.asarray(tab.date, dtype=np.int64)[rows]
        days = np.concatenate([[_yrdoy_prev(int(dates[0]))], dates])
        w = hourly._run_weather(exps / exp, exp, trno, days)
        w["tavg"] = _tavg_with_start_day(w, hourly_mean_temperature, DSSAT486_WEATHER)
        # STEMP's SEASINIT reads CONTROL % YRDOY, already the first simulated day (the STEMP dumps)
        w["doy"] = np.concatenate([np.asarray(w["doy"])[1:2], np.asarray(w["doy"])[1:]])
        tav, tamp = w.get("tav"), w.get("tamp")
        if tav is None or tamp is None:
            p_st = ref / exp / "SoilTemp.OUT"
            extra = _rows(p_st, trno)[2] if p_st.is_file() else {}
            tav, tamp = extra.get("TAV"), extra.get("TAMP")
        if tav is None or tamp is None:
            rec_["error"] = "no TAV / TAMP in the weather file or the outputs"
            continue
        a = _f32
        p = SoilTempParams(
            ds=a(soil.ds), dlayr=a(soil.dlayr), bd=a(bd), ll=a(soil.ll), dul=a(soil.dul), xlat=a(w["xlat"]),
            tav=a(tav), tamp=a(tamp), water=key not in water_off, method="D",
        )  # fmt: skip

        def day(j: int, w: dict[str, Any] = w) -> SoilTempWeather:
            return SoilTempWeather(
                doy=_f32(w["doy"][j]),
                srad=_f32(w["srad"][j]),
                tmax=_f32(w["tmax"][j]),
                tavg=_f32(w["tavg"][j]),
            )

        msalb = a(0.13)  # METMP = D: the albedo is not read
        own, rec = stemp_initial(p, a(sw_all[init[-1]][:nl]), msalb, day(0))
        init_bad: list[str] = []
        init_steps: dict[str, int] = {}
        _compare(f"{key} SEASINIT", rec.st, st_all[init[-1]][:nl], "ST", init_bad, init_steps)
        s = SoilTempState(
            tma=own.tma, atot=own.atot, tdl=own.tdl, dsmid=own.dsmid, cumdpt=own.cumdpt,
            sw=a(sw_all[init[-1]][:nl]), albedo=SoilAlbedo(msalb=msalb, swalb=msalb), soil_temp=rec,
        )  # fmt: skip
        worst, day_bad, day_steps, n_vals = 0.0, [], {}, 0
        ein, _ = dumps.load_table(root / f"{exp}_t{trno:02d}_{STEMP_IN}.npz")
        entry = {int(dd): k for k, dd in enumerate(np.asarray(ein.date, dtype=np.int64))}
        ev = ein.values
        for j, r in enumerate(rows):
            k = entry.get(int(dates[j]))
            if k is None:
                day_bad.append(f"{key} {int(dates[j])}: no STEMP entry record")
                continue
            n_e = int(_entry(ev, "NLAYR")[k])
            if n_e != nl:
                day_bad.append(f"{key} {int(dates[j])}: STEMP entry NLAYR {n_e} != {nl}")
                continue
            lay = lambda name, k=k, ev=ev, nl=nl: _f32(_entry(ev, name)[k][:nl])  # noqa: E731
            if not np.array_equal(np.asarray(_entry(ev, "SW")[k][:nl]), sw_all[r][:nl]):
                day_bad.append(f"{key} {int(dates[j])}: STEMP entry SW != SPAM exit SW")
            dsoil = SoilTempDaySoil(
                ds=lay("DS"), dlayr=lay("DLAYR"), bd=lay("BD"), ll=lay("LL"), dul=lay("DUL")
            )
            wday = SoilTempWeather(
                doy=_f32(w["doy"][j + 1]), srad=a(_entry(ev, "SRAD")[k]), tmax=a(_entry(ev, "TMAX")[k]),
                tavg=a(_entry(ev, "TAVG")[k]), soil=dsoil,
            )  # fmt: skip
            tdl_in = F32(_entry(ev, "TDL")[k])
            if F32(np.asarray(s.tdl).reshape(-1)[0]) != tdl_in:  # bit for bit: the reference's order
                day_bad.append(f"{key} {int(dates[j])} TDL entry {float(s.tdl)} != {float(tdl_in)}")
            s = rate(s.replace(sw=lay("SW")), p, wday)
            worst = max(worst, float(np.max(np.abs(np.asarray(s.soil_temp.st, float) - st_all[r][:nl]))))
            _compare(f"{key} {int(dates[j])}", s.soil_temp.st, st_all[r][:nl], "ST", day_bad, day_steps)
            n_vals += nl
        rec_.update(
            init_bad=init_bad, init_steps=sum(init_steps.values()), init_vals=nl, day_bad=day_bad,
            day_steps=sum(day_steps.values()), day_vals=n_vals, worst=worst,
        )  # fmt: skip
    return records


def test_stemp_replay_day_soil(data_dir: Path) -> None:
    """(c) with the day's soil: every run of the replay set driven by its ``STEMP`` entry table
    (:data:`STEMP_IN`), every day's ``ST`` to the STEMP replay criterion, the one-step values counted
    over all 183 runs and bounded by :data:`STEP_FRACTION_REPLAY`; a value more than one step off
    fails (no exemption list), and the carried ``TDL`` enters every call as the reference's, bit for bit."""
    records = _replay(data_dir)
    errors = [f"{r['key']}: {r['error']}" for r in records if r["error"]]
    assert not errors, (len(errors), errors[:20])
    assert len(records) == 183
    init_bad = [m for r in records for m in r["init_bad"]]
    assert not init_bad, (len(init_bad), init_bad[:20])
    day_bad = [m for r in records for m in r["day_bad"]]
    assert not day_bad, (len(day_bad), day_bad[:20])
    n_steps, n_vals = sum(r["day_steps"] for r in records), sum(r["day_vals"] for r in records)
    print(
        f"STEMP replay: {n_steps} of {n_vals} ST values one rounding step off ({n_steps / max(n_vals, 1):.3%})"
    )
    assert n_vals > 0 and n_steps <= STEP_FRACTION_REPLAY * n_vals, (
        n_steps,
        n_vals,
        n_steps / max(n_vals, 1),
    )


def test_printed_soil_temperature(data_dir: Path) -> None:
    from agrijax.forcing.dssat_weather import DSSAT486_WEATHER, hourly_mean_temperature

    sets = _sets(data_dir)
    soil_dirs = _soil_dirs()
    hourly = _hourly_module()
    ref = data_path(data_dir, REF_RUNS)
    exps = data_path(data_dir, EXPERIMENTS)
    bad: list[str] = []
    n_vals = 0
    assert len(sets[PRINTED_SET]) == 176
    for key in sets[PRINTED_SET]:
        exp, t = key.rsplit("_t", 1)
        trno = int(t)
        run = _run_soil(exps / exp, exp, trno, soil_dirs)
        if isinstance(run, str):
            bad.append(f"{key}: {run}")
            continue
        soil, bd, _ = run
        nl = soil.nl
        sh, st_rows, extra = _rows(ref / exp / "SoilTemp.OUT", trno)
        wh, sw_rows, _ = _rows(ref / exp / "SoilWat.OUT", trno)
        sw_cols = [c for c in wh if re.fullmatch(r"SW\d+D", c)]
        if len(sw_cols) < nl:
            bad.append(f"{key}: SoilWat.OUT prints {len(sw_cols)} of {nl} layers")
            continue
        swpos = {int(r[2]): [float(r[wh.index(c)]) for c in sw_cols[:nl]] for r in sw_rows}
        start = next(int(r[0]) * 1000 + int(r[1]) for r in sw_rows if int(r[2]) == int(st_rows[0][2]) - 1)
        days = np.asarray([start] + [int(r[0]) * 1000 + int(r[1]) for r in st_rows], dtype=np.int64)
        w = hourly._run_weather(exps / exp, exp, trno, days)
        w["tavg"] = _tavg_with_start_day(w, hourly_mean_temperature, DSSAT486_WEATHER)
        # STEMP's SEASINIT reads CONTROL % YRDOY, already the first simulated day (the STEMP dumps)
        w["doy"] = np.concatenate([np.asarray(w["doy"])[1:2], np.asarray(w["doy"])[1:]])
        a = _f32
        site_tav, site_amp = extra.get("TAV", -99.0), extra.get("TAMP", -99.0)
        p = SoilTempParams(
            ds=a(soil.ds), dlayr=a(soil.dlayr), bd=a(bd), ll=a(soil.ll), dul=a(soil.dul), xlat=a(w["xlat"]),
            tav=a(w.get("tav", site_tav)), tamp=a(w.get("tamp", site_amp)), water=True, method="D",
        )  # fmt: skip
        worst, n = _season_error(p, w, st_rows, sh, lambda das, swpos=swpos: _f32(swpos[das]))
        n_vals += n
        if worst > 0.1 + 1e-6:
            bad.append(f"{key}: max |ST - SoilTemp.OUT| {worst:.3f} degC")
    assert n_vals > 0
    assert not bad, (len(bad), bad)
