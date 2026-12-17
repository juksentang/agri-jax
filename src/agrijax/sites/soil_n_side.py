"""Host-side: the native inputs of the soil half of the DSSAT-CSM v4.8.6.0 day with nitrogen on
(:mod:`agrijax.models.day_dssat486_soil_n`) for one treatment of a FileX, for the builder of any
crop's nitrogen day:

* :func:`native_soil_n_records`: the season's soil-nitrogen and organic-matter records of the FileX,
  the soil file and the fertiliser and residue tables (:func:`agrijax.sites.soil_n_inputs.soil_n_inputs`,
  :func:`agrijax.sites.soil_om_inputs.soil_om_inputs`: the initial nitrogen, ``Fert_Place``, the initial
  and applied residues, ``OM_Place``, the soil organic matter of ``SOILDYN.for:627-711``) on the day's
  layers; the simulated crop's code is an argument (``CONTROL % CROP``: the senescence fractions of
  ``SoilOrg`` are the crop's), never a default;
* :func:`soil_heat_inputs` (only for a crop's day without a soil temperature of its own, ``stemp=True``
  of :mod:`agrijax.models.day_dssat486_soil_n`): the hourly weather of ``HMET`` on the day's ``TMAX`` /
  ``TMIN`` / ``SRAD`` (with the day's ``PAR`` when the crop reads it), ``STEMP``'s SEASINIT day (on
  the weather file's day before the first simulated day) and its params (``METMP = D`` only). A crop's
  day that runs STEMP itself keeps its own hourly weather and STEMP params: the soil modules need
  neither (they read PC3), so there is one hourly source per day;
* :func:`soil_module_params`: the soil modules' global params of the day;
* :func:`soil_n_forcing_over`: the soil side's daily forcing over ``n`` days, the real days first,
  then padding (additions zero, state-like series held).

Nothing here names a crop or imports a crop's builder (``tests/unit/test_soil_n_shared.py``).

Source: DSSAT-CSM v4.8.6.0 Soil/SOIL.for:127-167, Soil/SoilUtilities/SOILDYN.for:627-711,
Weather/weathr.for:147-303 (SEASINIT, the wind and dew-point defaults :283, :287), SPAM/STEMP.for:139-200,
InputModule/IPSIM.for:701, BSD-3.
"""

from __future__ import annotations

import dataclasses
import os
from datetime import date, timedelta
from pathlib import Path
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

__all__ = [
    "METMP_CODES",
    "METMP_DAY",
    "N_ADDITIONS",
    "N_HELD",
    "OM_ADDITIONS",
    "OM_HELD",
    "PAR_NONE",
    "TDEW_MISSING",
    "SoilHeatInputs",
    "SoilNRecords",
    "days_back",
    "filex_option",
    "layers_of",
    "n_weather_header",
    "native_soil_n_records",
    "pad_record",
    "pad_series",
    "soil_heat_inputs",
    "soil_module_params",
    "soil_n_forcing_over",
    "soildyn_coarse",
    "weather_day",
]

#: the soil-temperature method the nitrogen day runs (``METMP = D``; ``InputModule/IPSIM.for:701``: any
#: code other than ``D``, ``R``, ``E`` is ``D``)
METMP_DAY = "D"
METMP_CODES = ("D", "R", "E")
#: ``WEATHR`` SEASINIT: a dew point at or below this is missing and the day's ``TMIN`` is taken
#: (``Weather/weathr.for:287``, ``IF (TDEW <= -90.) ...``) [degC]
TDEW_MISSING = -90.0
#: the ``PAR`` handed to ``HMET`` for the day's hourly weather: none (``TGROAV`` is all ``STEMP`` reads
#: of the record; a negative value is ``HMET``'s missing ``PAR``) [mol m-2 d-1]
PAR_NONE = -1.0
#: the fields of the nitrogen records (:class:`~agrijax.iface.nitrogen.SoilNAdditions`,
#: :class:`~agrijax.iface.nitrogen.SoilOmAdditions`) that are a day's addition or event: zero on a
#: padded day (no fertiliser, urea flush or organic-matter application after the season)
N_ADDITIONS = ("add_no3", "add_nh4", "add_urea", "add_oxu", "add_oxh4", "add_oxn3", "fert_day", "urea_flush")
OM_ADDITIONS = ("res_day", "res_wt", "res_n", "res_frac", "restype")
#: the fields that are a state of the season (the latest fertiliser type, the incorporation and urea
#: switches, ``LFD10``, the season's applied matter): held on their last real day on a padded day
N_HELD = ("fertype", "uninco", "iuon", "lfd10")
OM_HELD = ("cum_res_wt", "cum_res_n")


def days_back(yrdoy: int, n: int = 1) -> int:
    d = date(yrdoy // 1000, 1, 1) + timedelta(days=yrdoy % 1000 - 1 - n)
    return d.year * 1000 + d.timetuple().tm_yday


def layers_of(rec: Any, nl: int) -> Any:
    """``rec`` (a nitrogen record padded to ``NL`` layers) on the ``nl`` layers of the day: every field
    whose last dim is ``n_layer`` (``n_layer+1``) cut to ``nl`` (``nl + 1``), in float64 (the records
    hold ``REAL*4`` values, promoted exactly)."""
    out = {}
    for f in dataclasses.fields(rec):
        v = getattr(rec, f.name)
        if v is None:
            out[f.name] = v
            continue
        dims = tuple(f.metadata.get("dims", ()) or ())
        a = jnp.asarray(v)
        if dims and dims[-1] == "n_layer":
            a = a[..., :nl]
        elif dims and dims[-1] == "n_layer+1":
            a = a[..., : nl + 1]
        out[f.name] = a.astype(jnp.float64) if jnp.issubdtype(a.dtype, jnp.floating) else a
    return type(rec)(**out)


def pad_series(a: Any, n: int) -> jax.Array:
    """``a`` (time axis first) over ``n`` days: the last day repeated."""
    idx = np.minimum(np.arange(n), a.shape[0] - 1)
    return jnp.asarray(np.asarray(a)[idx])


def pad_record(rec: Any, n_days: int, n: int, additions: tuple[str, ...], held: tuple[str, ...]) -> Any:
    """A nitrogen record over ``n`` days: the fields of ``held`` hold their last real day, those of
    ``additions`` are zero (``False``) after the ``n_days`` real days; a field in neither is refused."""
    after = np.arange(n) >= n_days
    out = {}
    for f in dataclasses.fields(rec):
        v = pad_series(getattr(rec, f.name), n)
        if f.name in additions:
            mask = jnp.asarray(after.reshape((n,) + (1,) * (v.ndim - 1)))
            v = jnp.where(mask, jnp.zeros_like(v), v)
        elif f.name not in held:
            raise ValueError(f"{type(rec).__name__}.{f.name}: neither an addition nor a held state")
        out[f.name] = v
    return type(rec)(**out)


def weather_day(path: Path, yrdoy: int) -> dict[str, float]:
    """The weather of day ``yrdoy`` in ``path`` (``SRAD``, ``TMAX``, ``TMIN``, ``PAR``, ``TDEW``, ``WIND``
    in ``REAL*4``; a missing column is ``-99``). A day the file does not hold reads the next record
    (``Weather/IPWTH_alt.for``, the ``DailyWeatherCheck`` of the start day)."""
    from agrijax.io.dssat import read_wth

    df = read_wth(path, dssat_spans=True, century=(yrdoy // 1000) // 100)
    codes = np.asarray([int(d.strftime("%Y%j")) for d in df["date"]])
    after = np.nonzero(codes >= yrdoy)[0]
    if not after.size:
        raise ValueError(f"{path.name}: no weather record on or after {yrdoy}")
    row = df.iloc[int(after[0])]
    missing = -99.0

    def col(*names: str) -> float:
        for n in names:
            if n in row.index and np.isfinite(float(row[n])):
                return float(np.float32(row[n]))
        return missing

    return {
        "srad": col("srad"), "tmax": col("tmax"), "tmin": col("tmin"), "par": col("par"),
        "tdew": col("tdew", "dewp"), "wind": col("wind"),
    }  # fmt: skip


def filex_option(x: Any, trno: int, block: str, name: str, default: str) -> str:
    """The first letter of the simulation option ``block`` / ``name`` of treatment ``trno`` (``default``
    for a blank or a treatment without a simulation-control level)."""
    from agrijax.io.dssat.native_management import treatment_levels

    sm = int(treatment_levels(x, trno).get("SM", 0) or 0)
    lev = (x.get("SIMULATION CONTROLS", {}) or {}).get(sm, {}) or {}
    return str((lev.get(block, {}) or {}).get(name, default) or default).strip().upper()[:1] or default


def n_weather_header(
    filex: str | os.PathLike[str],
    trno: int,
    out: str | os.PathLike[str] | None,
    *,
    engine: str | os.PathLike[str],
) -> tuple[Path, dict[str, Any]]:
    """The weather file of the run and its header (``LAT``, ``TAV``, ``AMP``, ``REFHT``, ``WNDHT``, from
    ``read_wth(path, dssat_spans=True).attrs["site"]``): with a run directory ``out`` the file the run
    read (``WEATHERW`` of its ``DSSAT48.INP``, in the engine's ``example_data/Weather``); without one the
    file the native water side takes from the FileX (``<WSTA><YY>01.WTH`` of the simulation start's
    year, :func:`~agrijax.io.dssat.native_crop.weather_file_name`)."""
    from agrijax.io.dssat import read_filex, read_wth
    from agrijax.io.dssat.native_crop import season_start, weather_file_name
    from agrijax.io.dssat.native_management import treatment_levels

    wdir = Path(engine) / "example_data" / "Weather"
    if out is not None:
        text = (Path(out) / "DSSAT48.INP").read_text(errors="replace").splitlines()
        path = wdir / next(ln.split()[1] for ln in text if ln.startswith("WEATHERW"))
    else:
        x = read_filex(Path(filex))
        fl = x["FIELDS"][int(treatment_levels(x, trno)["FL"])]
        path = wdir / weather_file_name(str(fl["WSTA"]), season_start(x, trno) // 1000)
    return path, dict(read_wth(path, dssat_spans=True).attrs["site"])


class SoilNRecords(NamedTuple):
    """The season's native soil-nitrogen records on the day's layers (float64; ``[days, ...]`` for the
    additions): the initial mineral nitrogen and soil chemistry, the fertiliser additions, the initial
    organic matter and residues, the organic-matter applications."""

    n_initial: Any
    n_additions: Any
    om_initial: Any
    om_additions: Any


def native_soil_n_records(
    filex: str | os.PathLike[str],
    x: Any,
    trno: int,
    *,
    days: Any,
    nl: int,
    engine: str | os.PathLike[str],
    standard_data: str | os.PathLike[str],
    crop: str,
) -> SoilNRecords:
    """The soil-nitrogen and organic-matter records of treatment ``trno`` of ``filex`` (``x`` its
    :func:`~agrijax.io.dssat.read_filex` record) over ``days`` (``YYYYDDD``) on ``nl`` layers: the soil
    profile of the treatment's field (in the FileX's directory or the engine's ``example_data/Soil``),
    its DSSAT layers (``MESOL`` of the treatment), :func:`~agrijax.sites.soil_n_inputs.soil_n_inputs`
    and :func:`~agrijax.sites.soil_om_inputs.soil_om_inputs` with ``FERCH048.SDA`` and ``RESCH048.SDA``
    of ``standard_data`` (the engine's ``StandardData`` directory) in ``REAL*4`` (float32), cut to
    ``nl`` layers and promoted to float64 (:func:`layers_of`). ``crop`` is the simulated crop's
    two-letter code (``CONTROL % CROP``)."""
    from agrijax.io.dssat.native_management import switches, treatment_levels
    from agrijax.io.dssat.native_soil import find_soil_profile, native_soil
    from agrijax.sites.soil_n_inputs import soil_n_inputs
    from agrijax.sites.soil_om_inputs import soil_om_inputs

    fx = Path(filex)
    eng = Path(engine)
    fl = x["FIELDS"][int(treatment_levels(x, trno)["FL"])]
    prof = find_soil_profile(str(fl["ID_SOIL"]).strip(), [fx.parent, eng / "example_data" / "Soil"])
    soil = native_soil(prof, switches(x, trno).mesol)
    sdata = Path(standard_data)
    dl = [int(d) for d in days]
    n_ini, n_add = soil_n_inputs(
        fx, trno, prof, soil, days=dl, fertilizer_file=sdata / "FERCH048.SDA", dtype=jnp.float32
    )
    om_ini, om_add = soil_om_inputs(
        fx, trno, prof, soil, days=dl, crop=crop, residue_file=sdata / "RESCH048.SDA",
        fertilizer_file=sdata / "FERCH048.SDA", dtype=jnp.float32,
    )  # fmt: skip
    return SoilNRecords(*(layers_of(r, nl) for r in (n_ini, n_add, om_ini, om_add)))


def soildyn_coarse(
    filex: str | os.PathLike[str], x: Any, trno: int, *, engine: str | os.PathLike[str], nl: int
) -> np.ndarray:
    """``COARSE`` of ``TEXTURECLASS`` on the ``nl`` DSSAT layers of treatment ``trno`` (the switch of
    ``SOILDYN``'s two ``DUL`` equations, ``SOILDYN.for:1144-1151``): the treatment's soil profile found as
    :func:`native_soil_n_records` finds it, its columns on the DSSAT layers with ``SOILDYN``'s texture
    defaults (:func:`~agrijax.io.dssat.native_n.soil_n_properties`), ``SAND = MAX(100 - CLAY - SILT, 0)``
    and :func:`~agrijax.io.dssat.texture.texture_class`.

    Source: DSSAT-CSM v4.8.6.0 Soil/SoilUtilities/SOILDYN.for:674-711, 1144-1151,
    Soil/SoilUtilities/TextureClass.for:9-138, BSD-3.
    """
    from agrijax.io.dssat.native_management import switches, treatment_levels
    from agrijax.io.dssat.native_n import soil_n_properties, sol_n_columns
    from agrijax.io.dssat.native_soil import find_soil_profile, native_soil
    from agrijax.io.dssat.texture import soildyn_sand, texture_class

    fx = Path(filex)
    fl = x["FIELDS"][int(treatment_levels(x, trno)["FL"])]
    prof = find_soil_profile(str(fl["ID_SOIL"]).strip(), [fx.parent, Path(engine) / "example_data" / "Soil"])
    soil = native_soil(prof, switches(x, trno).mesol)
    q = soil_n_properties(sol_n_columns(prof), soil)
    if q.nl != nl:
        raise ValueError(f"{fx.stem} treatment {trno}: {q.nl} soil layers, the water side has {nl}")
    return np.asarray(texture_class(q.clay, soildyn_sand(q.clay, q.silt), q.silt).coarse, bool)


class SoilHeatInputs(NamedTuple):
    """The soil temperature's inputs of the day: the hourly weather (``HMET``, ``[days, ...]``), the day
    ``STEMP`` SEASINIT reads, ``STEMP``'s params and the weather file read."""

    hourly: Any
    weather0: Any
    params: Any
    weather_file: Path


def soil_heat_inputs(
    filex: str | os.PathLike[str],
    x: Any,
    trno: int,
    *,
    key: str,
    days: Any,
    series: Any,
    run_dir: str | os.PathLike[str] | None,
    engine: str | os.PathLike[str],
    site: Any,
    bd: Any,
    par: Any,
) -> SoilHeatInputs:
    """The soil temperature's inputs of treatment ``trno`` over ``days``: the weather file and its
    header (:func:`n_weather_header`), the hourly weather of ``HMET`` on the day's ``TMAX``, ``TMIN``,
    ``SRAD`` and wind of ``series`` (``tmax_w``, ``tmin_w``, ``srad``, ``wind_run`` over ``days``), the
    day ``STEMP`` SEASINIT reads (the weather file's day before the first simulated day,
    :func:`~agrijax.models.day_dssat486_soil_n_adapters.stemp_seasinit_weather`) and ``STEMP``'s params
    on the static soil ``site`` (``DS``, ``DLAYR``, ``LL``, ``DUL``) with the SEASINIT ``bd``. ``par``
    is the day's ``PAR`` series [mol m-2 d-1] over ``days`` for a crop that reads the hourly ``PAR``;
    ``None`` gives :data:`PAR_NONE` (``HMET``'s missing ``PAR``), for a day in which only ``STEMP``
    reads the hourly record (``TGROAV``, which does not depend on ``PAR``). Raises
    :class:`NotImplementedError` for ``METMP`` other than ``D`` (``key`` names the treatment)."""
    from agrijax.forcing.dssat_hourly import dssat_hourly_weather, hourly_geometry
    from agrijax.forcing.dssat_weather import DSSAT486_WEATHER
    from agrijax.models.day_dssat486_soil_n_adapters import stemp_seasinit_weather, stemp_tav_tamp
    from agrijax.processes.soil_heat.stemp import SoilTempParams

    eng = Path(engine)
    days = np.asarray(days)
    doy = days % 1000
    wpath, header = n_weather_header(filex, trno, run_dir, engine=eng)
    xlat = float(header.get("LAT", 0.0))
    tav, tamp = stemp_tav_tamp(header.get("TAV"), header.get("AMP"))
    refht = header.get("REFHT")
    windht = header.get("WNDHT")
    geom = hourly_geometry(doy, xlat, refht, windht)
    f64 = lambda v: jnp.asarray(np.asarray(v, np.float64))  # noqa: E731
    tmin = f64(series["tmin_w"])
    par_d = jnp.full_like(tmin, PAR_NONE) if par is None else f64(par)
    hourly = dssat_hourly_weather(
        geom, f64(series["tmax_w"]), tmin, f64(series["srad"]), par_d, tmin, f64(series["wind_run"]),
    )  # fmt: skip
    start = days_back(int(days[0]))
    w0 = weather_day(wpath, start)
    wx0 = stemp_seasinit_weather(
        start_doy=start % 1000, next_doy=int(doy[0]), xlat=xlat, tmax=w0["tmax"], tmin=w0["tmin"],
        srad=w0["srad"], par=w0["par"], tdew=w0["tdew"] if w0["tdew"] > TDEW_MISSING else w0["tmin"],
        windsp=w0["wind"] if w0["wind"] > 0.0 else DSSAT486_WEATHER.wind_default, refht=refht, windht=windht,
        dtype=jnp.float64,
    )  # fmt: skip
    metmp = filex_option(x, trno, "METHODS", "METMP", METMP_DAY)
    if metmp not in METMP_CODES:
        metmp = METMP_DAY
    if metmp != METMP_DAY:
        raise NotImplementedError(f"{key}: METMP {metmp} (the nitrogen day runs STEMP with METMP = D)")
    heat = SoilTempParams(
        ds=f64(site.ds), dlayr=f64(site.dlayr), bd=jnp.asarray(bd), ll=f64(site.ll), dul=f64(site.dul),
        xlat=jnp.asarray(xlat, jnp.float64), tav=jnp.asarray(tav, jnp.float64),
        tamp=jnp.asarray(tamp, jnp.float64), water=True, method=METMP_DAY,
    )  # fmt: skip
    return SoilHeatInputs(hourly=hourly, weather0=wx0, params=heat, weather_file=wpath)


def soil_module_params(records: SoilNRecords, heat: Any) -> dict[str, Any]:
    """The soil modules' global params of the day: ``solutes`` (the initial mineral nitrogen),
    ``soil_om`` (the initial organic matter, with the initial nitrogen) and, when the soil side runs
    STEMP, ``soil_heat`` (``heat``; ``None``: the crop's day runs STEMP with its own params)."""
    from agrijax.processes.soil_om.state import SoilOmParams
    from agrijax.processes.solutes.state import SolutesParams

    out: dict[str, Any] = {
        "solutes": SolutesParams(initial=records.n_initial),
        "soil_om": SoilOmParams(initial=records.om_initial, n_initial=records.n_initial),
    }
    if heat is not None:
        out["soil_heat"] = heat
    return out


def soil_n_forcing_over(n_soil: Any, hourly: Any, n_real: int, n: int) -> tuple[Any, Any]:
    """The soil side's daily forcing ``n_soil`` (:class:`~agrijax.models.day_dssat486_soil_n_adapters.
    NSoilForcing`) and ``hourly`` (``None`` when the crop's day owns the hourly weather: returned as
    ``None``) over ``n`` days: their own days first (the first ``n_real`` are real),
    then the last day held; on the days after the ``n_real`` real ones every addition is zero
    (:data:`N_ADDITIONS`, :data:`OM_ADDITIONS`) and the switches held (:data:`N_HELD`, :data:`OM_HELD`)."""
    ns = n_soil.replace(
        yrdoy=pad_series(n_soil.yrdoy, n),
        doy=pad_series(n_soil.doy, n),
        bd=pad_series(n_soil.bd, n),
        kg2ppm_integr=pad_series(n_soil.kg2ppm_integr, n),
        additions=pad_record(n_soil.additions, n_real, n, N_ADDITIONS, N_HELD),
        om_additions=pad_record(n_soil.om_additions, n_real, n, OM_ADDITIONS, OM_HELD),
    )
    return ns, None if hourly is None else jax.tree.map(lambda a: pad_series(a, n), hourly)
