"""Host-side: the inputs of the DSSAT-CSM v4.8.6.0 day with nitrogen on and the soil nitrogen computed
(:mod:`agrijax.models.day_dssat486_n`, ``soil_n="computed"``) run free for one CERES-Maize treatment.

For treatment ``trno`` of a maize FileX, :func:`ceres_n_free_run_inputs` gives :class:`CeresNFreeRun`:

* **the water side**: the maize free run's inputs from the public files
  (:func:`agrijax.sites.dssat_free_run.free_run_inputs` with ``source="native"``: the soil, the initial
  water, the weather and the management of the FileX, the ``.SOL`` and the standard data) on the days
  of the reference run ``out`` (``dscsm048`` with ``NITRO = Y`` at the published cultivar,
  :func:`~agrijax.sites.dssat_free_run.run_reference` with ``nitrogen=True``): the real days are that
  run's days, with no weather after them (:attr:`CeresNFreeRun.n_ext` = 0);
* **the soil properties** (``soilprop``): ``"replay"`` (the form :func:`agrijax.calib.calibrate`
  uses) is the labelled nitrogen-on ``SOILPROP`` replay: the soil series of the nitrogen-on water
  tables (``<data>/n/n_on``, the free-run builder's layout), ``BD`` of the soil-driver table and
  ``KG2PPM`` of the ``SOILPROP`` table (``<data>/n/dumps/tables/ceres_n486/<key>_soil_drivers.npz``,
  ``<key>_soilprop_n_on.npz``) on each day, and the SEASINIT soil from the ``SOILPROP`` table's row of the
  first day. They stand for the organic-matter block of ``SOILDYN`` (``Soil/SoilUtilities/SOILDYN.for:
  1193-1416``), which is not ported: with nitrogen on ``SOILDYN`` moves ``BD``, ``DUL``, ``SAT`` and
  ``KG2PPM = 10 / (BD DLAYR)`` (``:997``) with the organic matter, so the replay is the published
  cultivar's run's. The native days must be the tables' days (else :class:`ValueError`).
  ``"static"`` is the labelled measurement form: the soil file's static soil (``BD``, ``DLAYR``,
  ``LL``, ``DUL``, ``SAT`` every day, ``KG2PPM`` of that soil), public files only, no table read;
  ``out=None`` is allowed there (the season is then the native free run's own, without DSSAT), and
  ``extend_days`` adds the real days after the season (:attr:`CeresNFreeRun.n_ext`: the water side's
  weather extension, :func:`~agrijax.sites.dssat_free_run.free_run_inputs` with ``extend_days``, and
  the nitrogen records, the hourly weather and the static soil on the same days);
* **the nitrogen side**: the season's soil-nitrogen and organic-matter records of the FileX, the soil
  file and the fertiliser and residue tables (:func:`agrijax.sites.soil_n_inputs.soil_n_inputs`,
  :func:`agrijax.sites.soil_om_inputs.soil_om_inputs`: ``Fert_Place``, ``OM_Place``,
  ``SOILDYN.for:627-711``), the hourly weather of ``HMET`` on the day's ``TMAX`` / ``TMIN`` / ``SRAD``
  and ``STEMP``'s SEASINIT day (:func:`~agrijax.models.day_dssat486_n_adapters.stemp_seasinit_weather`
  on the weather file's day before the first simulated day), the soil modules' params; a treatment
  with observed pest damage is refused (``PEST`` is not ported).

**Padded days.** A batch runs more days than the real ones (:class:`agrijax.calib.dssat_day_n.
NDaySimulator`): :meth:`CeresNFreeRun.forcing` over ``n >= n_days`` days takes the real days of the
extension first (``extend_days``; none by default) and then holds every state-like daily
series on its last real day (the water side's padding, the replayed ``SOILPROP`` rows with ``BD`` and
``KG2PPM``, the hourly weather, the switches of the nitrogen records) and sets every addition to zero
(rain and irrigation, and the fertiliser and organic-matter applications of the nitrogen records:
:data:`N_ADDITIONS`, :data:`OM_ADDITIONS`), so nothing is applied after the season; ``forcing(n_days)``
is the unpadded build.

Source: DSSAT-CSM v4.8.6.0 Soil/SOIL.for:127-167, Soil/SoilUtilities/SOILDYN.for:627-711, 997, 1193-1416,
Weather/weathr.for:147-303 (SEASINIT, the wind and dew-point defaults :283, :287), SPAM/STEMP.for:139-200,
Plant/Generic-Pest/PEST.for:174-178, Plant/Generic-Pest/IPPROG.for:181-182, InputModule/IPSIM.for:701, BSD-3.
"""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from agrijax.sites.dssat_free_run import FreeRunInputs, dssat_data_dir, treatment_key

__all__ = [
    "N_ADDITIONS",
    "N_HELD",
    "OM_ADDITIONS",
    "OM_HELD",
    "SOILPROPS",
    "CeresNFreeRun",
    "ceres_n_free_run_inputs",
    "missing_n_tables",
    "n_model",
    "n_weather_header",
]

#: under the data directory: the nitrogen-on water tables (the free-run builder's layout) and the
#: daily nitrogen tables of the instrumented engine (``<key>_soil_drivers.npz``, ``<key>_soilprop_n_on.npz``)
N_ON = Path("n") / "n_on"
N_TABLES = Path("n") / "dumps" / "tables" / "ceres_n486"
#: the nitrogen tables the ``SOILPROP`` replay reads (``<key>_<name>.npz`` under :data:`N_TABLES`)
REPLAY_TABLES = ("soil_drivers", "soilprop_n_on")
#: the soil properties of the run (module docstring): the labelled nitrogen-on ``SOILPROP`` replay, or
#: the soil file's static soil (a measurement)
SOILPROPS = ("replay", "static")
#: the soil-temperature method the nitrogen day runs (``METMP = D``; ``InputModule/IPSIM.for:701``: any
#: code other than ``D``, ``R``, ``E`` is ``D``)
METMP_DAY = "D"
METMP_CODES = ("D", "R", "E")
#: the CERES-Maize pest coefficient file (``Data/Pest``), read for the pest refusal
PEST_FILE = Path("Pest") / "MZCER048.PST"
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


def missing_n_tables(exp: str, trno: int, data: str | os.PathLike[str]) -> list[Path]:
    """The nitrogen-on files the ``SOILPROP`` replay of treatment ``trno`` of ``exp`` needs and that are
    not under ``data``: the nitrogen-on water tables (:func:`~agrijax.sites.dssat_free_run.missing_tables`
    of ``<data>/n/n_on``) and the two nitrogen tables (:data:`REPLAY_TABLES`), by path."""
    from agrijax.sites.dssat_free_run import missing_tables

    d = Path(data)
    key = treatment_key(exp, trno)
    out = list(missing_tables(exp, trno, d / N_ON))
    out += [p for p in (d / N_TABLES / f"{key}_{t}.npz" for t in REPLAY_TABLES) if not p.is_file()]
    return out


def _load_table(data: Path, key: str, name: str) -> dict[str, np.ndarray]:
    """``{field: array, "date": dates}`` of the nitrogen table ``<key>_<name>.npz``."""
    z = np.load(data / N_TABLES / f"{key}_{name}.npz", allow_pickle=False)
    out = {k[2:]: np.asarray(z[k]) for k in z.files if k.startswith("v.")}
    out["date"] = np.asarray(z["date"]).astype(np.int64)
    return out


def _rows_of(dates: np.ndarray, days: np.ndarray, what: str) -> np.ndarray:
    """The row of each of ``days`` in ``dates`` (every day must have one)."""
    pos = {int(d): i for i, d in enumerate(dates.tolist())}
    missing = [int(d) for d in days if int(d) not in pos]
    if missing:
        raise ValueError(f"{what}: days without a table row: {missing[:5]}")
    return np.asarray([pos[int(d)] for d in days])


def _days_back(yrdoy: int, n: int = 1) -> int:
    d = date(yrdoy // 1000, 1, 1) + timedelta(days=yrdoy % 1000 - 1 - n)
    return d.year * 1000 + d.timetuple().tm_yday


def _layers_of(rec: Any, nl: int) -> Any:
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


def _pad(a: Any, n: int) -> jax.Array:
    """``a`` (time axis first) over ``n`` days: the last day repeated."""
    idx = np.minimum(np.arange(n), a.shape[0] - 1)
    return jnp.asarray(np.asarray(a)[idx])


def _pad_record(rec: Any, n_days: int, n: int, additions: tuple[str, ...], held: tuple[str, ...]) -> Any:
    """A nitrogen record over ``n`` days: the fields of ``held`` hold their last real day, those of
    ``additions`` are zero (``False``) after the ``n_days`` real days; a field in neither is refused."""
    after = np.arange(n) >= n_days
    out = {}
    for f in dataclasses.fields(rec):
        v = _pad(getattr(rec, f.name), n)
        if f.name in additions:
            mask = jnp.asarray(after.reshape((n,) + (1,) * (v.ndim - 1)))
            v = jnp.where(mask, jnp.zeros_like(v), v)
        elif f.name not in held:
            raise ValueError(f"{type(rec).__name__}.{f.name}: neither an addition nor a held state")
        out[f.name] = v
    return type(rec)(**out)


def _weather_day(path: Path, yrdoy: int) -> dict[str, float]:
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


def _filex_option(x: Any, trno: int, block: str, name: str, default: str) -> str:
    """The first letter of the simulation option ``block`` / ``name`` of treatment ``trno`` (``default``
    for a blank or a treatment without a simulation-control level)."""
    from agrijax.io.dssat.native_management import treatment_levels

    sm = int(treatment_levels(x, trno).get("SM", 0) or 0)
    lev = (x.get("SIMULATION CONTROLS", {}) or {}).get(sm, {}) or {}
    return str((lev.get(block, {}) or {}).get(name, default) or default).strip().upper()[:1] or default


def _pest_ids(pest_file: Path) -> tuple[str, ...]:
    """The pest identifiers ``PID`` of a pest coefficient file (the 5 characters after the pest number;
    Plant/Generic-Pest/IPPARM.for)."""
    out = []
    for ln in pest_file.read_text(errors="replace").splitlines():
        if len(ln) > 8 and ln[:2].strip().isdigit() and not ln.startswith(("*", "!", "@")):
            out.append(ln[3:8].strip())
    return tuple(p for p in out if p)


def _pest_refusal(filex: Path, x: Any, trno: int, yrplt: int, pest_file: Path) -> str | None:
    """``None`` when the nitrogen day can run treatment ``trno`` with its pest switch, else the reason.
    ``PEST`` reads the pest damage of the T file only with ``ISWDIS = Y``
    (Plant/Generic-Pest/PEST.for:174-178): a column whose header is a pest identifier of the crop's pest
    file with a value >= 0 on a day after planting is a damage the day does not port (``IPPROG`` skips a
    row on or before planting, Plant/Generic-Pest/IPPROG.for:181-182)."""
    from agrijax.io.dssat.observed import find_observed_files, read_filet

    if _filex_option(x, trno, "OPTIONS", "DISES", "N") != "Y":
        return None
    _, filet = find_observed_files(filex)
    if filet is None or not filet.is_file():
        return None
    ids = set(_pest_ids(pest_file))
    t = read_filet(filet).table
    keep = (t["TRNO"].to_numpy() == trno) & t["variable"].isin(sorted(ids)).to_numpy()
    obs = t[keep & (t["YRDOY"].to_numpy() > yrplt) & (t["value"].to_numpy() >= 0.0)]
    if obs.empty:
        return None
    names = sorted(set(obs["variable"]))
    return (
        f"ISWDIS = Y with pest damage observed in {filet.name} (treatment {trno}: {names}); "
        "PEST is not ported"
    )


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


class _SoilProp(NamedTuple):
    """The soil properties the soil modules read beside the day soil of the water side: ``BD`` at the
    phase ``soil`` and ``KG2PPM`` at ``soil_integr`` (``[days, layers]``) and the SEASINIT soil."""

    bd: jax.Array
    kg2ppm_integr: jax.Array
    seasinit: dict[str, jax.Array]


def _static_kg2ppm(bd: Any, dlayr: Any) -> np.ndarray:
    """``KG2PPM = 10 / (BD DLAYR)`` of a soil in ``REAL*4`` (``SOILDYN.for:997``; the coefficient
    ``kg2ppm_num`` of :data:`~agrijax.processes.solutes.coefficients.SOILNI_COEFFICIENTS`), in float64."""
    from agrijax.processes.solutes.coefficients import SOILNI_COEFFICIENTS

    f = np.float32
    b, d = np.asarray(bd, np.float64).astype(f), np.asarray(dlayr, np.float64).astype(f)
    return (f(SOILNI_COEFFICIENTS.kg2ppm_num) / (b * d)).astype(np.float64)


def _soilprop(
    soilprop: str,
    days: np.ndarray,
    nl: int,
    key: str,
    *,
    tables: Mapping[str, Mapping[str, np.ndarray]] | None = None,
    site: Any = None,
    bd: Any = None,
) -> _SoilProp:
    """The soil properties of ``days`` on ``nl`` layers (module docstring)."""
    n = int(np.asarray(days).shape[0])
    if soilprop == "replay":
        assert tables is not None
        sd, sp = tables["soil_drivers"], tables["soilprop_n_on"]
        at = _rows_of(sd["date"], days, f"{key} soil_drivers")
        at_sp = _rows_of(sp["date"], days, f"{key} soilprop_n_on")
        lay = lambda t, k, i: jnp.asarray(np.asarray(t[k], np.float64)[i, ..., :nl])  # noqa: E731
        i0 = int(at_sp[0])
        row0 = lambda k: jnp.asarray(np.asarray(sp[k], np.float64)[i0, :nl])  # noqa: E731
        seasinit = {
            "ds": row0("DS"), "dlayr": row0("DLAYR"),
            "bd": jnp.asarray(np.asarray(sd["SP_BD"], np.float64)[int(at[0]), :nl]), "ll": row0("LL"),
            "dul": row0("DUL"),
        }  # fmt: skip
        return _SoilProp(bd=lay(sd, "SP_BD", at), kg2ppm_integr=lay(sp, "KG2PPM", at_sp), seasinit=seasinit)
    f64 = lambda v: np.asarray(v, np.float64)[..., :nl]  # noqa: E731
    b = f64(bd)
    tile = lambda v: jnp.asarray(np.broadcast_to(v, (n, nl)).copy())  # noqa: E731
    seasinit = {k: jnp.asarray(f64(getattr(site, k))) for k in ("ds", "dlayr", "ll", "dul")}
    seasinit["bd"] = jnp.asarray(b)
    return _SoilProp(bd=tile(b), kg2ppm_integr=tile(_static_kg2ppm(b, f64(site.dlayr))), seasinit=seasinit)


@dataclass
class CeresNFreeRun:
    """One treatment's inputs of the nitrogen day run free (module docstring): the water side
    :attr:`x` (:class:`~agrijax.sites.dssat_free_run.FreeRunInputs`), the soil modules' params, the
    day's nitrogen forcing (:class:`~agrijax.models.day_dssat486_n_adapters.NSoilForcing`), the hourly
    weather and the SEASINIT inputs. The interface of a run object of
    :class:`agrijax.calib.dssat_day_n.NDaySimulator`: :meth:`params`, :meth:`forcing`, :meth:`state`,
    :meth:`last_real_day`, :meth:`published` and the water side's attributes."""

    x: FreeRunInputs
    soil_params: dict[str, Any]
    n_soil: Any
    hourly: Any
    seasinit: Any
    #: the replay tables read (``soilprop="replay"``; empty for the static soil)
    tables: dict[str, dict[str, np.ndarray]] = field(default_factory=dict, repr=False)
    notes: dict[str, Any] = field(default_factory=dict)

    # the water side's attributes (the run object interface of the day simulators)
    @property
    def key(self) -> str:
        return self.x.key

    @property
    def exp(self) -> str:
        return self.x.exp

    @property
    def trno(self) -> int:
        return self.x.trno

    @property
    def out(self) -> Path | None:
        return self.x.out

    @property
    def nl(self) -> int:
        return self.x.nl

    @property
    def mesev(self) -> str:
        return self.x.mesev

    @property
    def soildyn(self) -> bool:
        return self.x.soildyn

    @property
    def sw0(self) -> np.ndarray:
        return self.x.sw0

    @property
    def harvest(self) -> str:
        return self.x.harvest

    @property
    def cultivar(self) -> str:
        return self.x.cultivar

    @property
    def params_crop(self) -> Any:
        return self.x.params_crop

    @property
    def summary(self) -> dict[str, float]:
        return self.x.summary

    @property
    def days(self) -> np.ndarray:
        return self.x.days

    @property
    def n_days(self) -> int:
        return self.x.n_days

    @property
    def n_ext(self) -> int:
        """Real days after the season: the water side's extension (``extend_days`` on the static soil;
        none otherwise: the season's days only)."""
        return self.x.n_ext

    def last_real_day(self, pad_days: int = 0) -> int:
        """The last day index a readout may use: the water side's
        (:meth:`~agrijax.sites.dssat_free_run.FreeRunInputs.last_real_day`: the season's last day, plus
        up to ``pad_days`` real days of the extension when the crop is harvested at maturity)."""
        return self.x.last_real_day(pad_days)

    def published(self) -> dict[str, float]:
        """The cultivar coefficients the reference run read (:meth:`FreeRunInputs.published`)."""
        return self.x.published()

    def params(self) -> dict[str, Any]:
        """The day's global params: the maize free run's, the DSSAT nitrogen coefficients and the soil
        modules' (:func:`~agrijax.models.day_dssat486_n.n_day_params`)."""
        from agrijax.models.day_dssat486_n import n_day_params

        x = self.x
        return n_day_params(
            x.site, x.params_crop, ksevap=x.ksevap, ktrans=x.ksevap if x.ktrans is None else x.ktrans,
            c4=bool(x.c4), **self.soil_params,
        )  # fmt: skip

    def forcing(self, n: int | None = None) -> dict[str, Any]:
        """The day's global forcing over ``n >= n_days`` days (default the season): the water side's
        (:meth:`FreeRunInputs.forcing`), ``n_soil`` and ``hourly``; the extension's real days first
        (:attr:`n_ext`), then on the padded days the state-like series hold their last real day and
        the additions are zero (module docstring)."""
        n = self.n_days if n is None else int(n)
        if n < self.n_days:
            raise ValueError(f"{self.key}: cannot pad a {self.n_days}-day season to {n} days")
        nd = self.n_days + min(n - self.n_days, self.n_ext)  # the real days of the n
        f = self.x.forcing(n)
        ns = self.n_soil
        f["n_soil"] = ns.replace(
            yrdoy=_pad(ns.yrdoy, n),
            doy=_pad(ns.doy, n),
            bd=_pad(ns.bd, n),
            kg2ppm_integr=_pad(ns.kg2ppm_integr, n),
            additions=_pad_record(ns.additions, nd, n, N_ADDITIONS, N_HELD),
            om_additions=_pad_record(ns.om_additions, nd, n, OM_ADDITIONS, OM_HELD),
        )
        f["hourly"] = jax.tree.map(lambda a: _pad(a, n), self.hourly)
        return f

    def simulate(self, cultivar: Mapping[str, float] | None = None, *, pad_days: int = 0) -> dict[str, Any]:
        """Host-side: the nitrogen day over the season (plus ``pad_days`` days: the real days of the
        extension first, :meth:`forcing`), the daily outputs of
        :func:`~agrijax.models.day_dssat486_n.n_day_outputs` (``soil_n="computed"``) as NumPy arrays
        ``[days, ...]`` (the records ``solutes`` and ``soil_om`` with their fields ``[days, ...]``).
        ``cultivar`` replaces ``MZCER048.CUL`` coefficients (the water side's
        :attr:`~agrijax.sites.dssat_free_run.FreeRunCrop.with_cultivar`); the morning state is the
        published cultivar's, as in :meth:`FreeRunInputs.simulate`. Needs ``jax_enable_x64``."""
        from agrijax.core.runtime import run_sites
        from agrijax.sites.dssat_free_run import stack_trees

        if not jax.config.read("jax_enable_x64"):
            raise RuntimeError(
                "the DSSAT nitrogen day runs in float64: jax.config.update('jax_enable_x64', True)"
            )
        p0 = self.params()
        p = self.x.part.with_cultivar(p0, cultivar) if cultivar else p0
        n = self.n_days + int(pad_days)
        out = run_sites(  # the cached model: its compiled runner is reused for the same shapes
            n_model(self.mesev),
            stack_trees([p]),
            stack_trees([self.forcing(n)]),
            stack_trees([self.state(p0)]),
        )
        return {k: jax.tree.map(lambda a: np.asarray(a)[0], v) for k, v in out.items()}

    def state(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """The morning state of the first day: the water side's soil, the crop with nitrogen on and the
        soil modules' season initialisation (:func:`~agrijax.models.day_dssat486_n.n_initial_state`)."""
        from agrijax.models.day_dssat486_n import n_initial_state
        from agrijax.processes.crop.ceres_maize.n_state import CeresMaizeNState

        p = self.params() if params is None else params
        soil = self.x.soil_state(p)
        return n_initial_state(
            crop=CeresMaizeNState.initial(p["crop"], 1, nitrogen=True), **soil, soil_n="computed", params=p,
            seasinit=self.seasinit,
        )  # fmt: skip


_N_MODELS: dict[str, Any] = {}


def n_model(mesev: str) -> Any:
    """The compiled nitrogen day (``soil_n="computed"``) with the daily outputs of
    :func:`~agrijax.models.day_dssat486_n.n_day_outputs`, for the soil evaporation ``mesev``; one per
    ``mesev``, kept (its compiled runner is reused for the same shapes)."""
    from agrijax.models.day_dssat486_n import N_SLOT, day_dssat486_n, n_day_outputs, n_day_processes

    if mesev not in _N_MODELS:
        _N_MODELS[mesev] = day_dssat486_n(N_SLOT, soil_n="computed").compile(
            n_day_processes(N_SLOT, mesev=mesev, soil_n="computed"),
            outputs=n_day_outputs(N_SLOT, soil_n="computed"),
            exact_lags=True,
        )
    return _N_MODELS[mesev]


def _water_side(
    fx: Path,
    trno: int,
    out: Path | None,
    data: Path | None,
    engine: Path,
    soilprop: str,
    extend_days: int = 0,
) -> FreeRunInputs:
    """The water side of the run (module docstring): native, with the nitrogen-on ``SOILPROP`` replay of
    the soil forcing for ``"replay"``, with ``extend_days`` real days after the season (static soil)."""
    from agrijax.sites.dssat_free_run import free_run_inputs

    key = treatment_key(fx.stem, trno)
    nat = free_run_inputs(fx, trno, out, engine=engine, source="native", extend_days=int(extend_days))
    if soilprop == "static":
        if nat.soildyn:
            raise ValueError(f"{key}: the native inputs carry a SOILPROP replay")
        return dataclasses.replace(nat, notes={**nat.notes, "soilprop": "static"})
    assert data is not None and out is not None
    tab = free_run_inputs(fx, trno, out, data / N_ON, engine=engine, source="tables")
    if not np.array_equal(nat.days, tab.days):
        raise ValueError(f"{key}: the native days {nat.days[:2]}... are not the tables' {tab.days[:2]}...")
    notes = {**nat.notes, "soilprop": "replay"}
    if not tab.soildyn:
        return dataclasses.replace(nat, notes=notes)
    soil = {k: v for k, v in tab.series.items() if k.startswith("soil_") or k == "dlayr_end"}
    notes.update(soildyn_replay=True, soilprop_replay="nitrogen-on SOILDYN tables")
    return dataclasses.replace(nat, soildyn=True, series={**nat.series, **soil}, notes=notes)


def ceres_n_free_run_inputs(
    filex: str | os.PathLike[str],
    trno: int,
    out: str | os.PathLike[str] | None,
    data: str | os.PathLike[str] | None,
    *,
    engine: str | os.PathLike[str],
    soilprop: str = "replay",
    extend_days: int = 0,
) -> CeresNFreeRun:
    """The inputs of treatment ``trno`` of ``filex`` for the nitrogen day run free (module docstring).

    ``out``: the run directory of the ``NITRO = Y`` reference run at the published cultivar
    (:func:`~agrijax.sites.dssat_free_run.run_reference` with ``nitrogen=True``); ``data``: the data
    directory with the nitrogen-on tables (``"replay"``; not read for ``"static"``); ``engine``: the
    DSSAT root (``example_data``, the genotype and standard data, the pest file); ``soilprop``:
    ``"replay"`` (the labelled nitrogen-on ``SOILPROP`` replay) or ``"static"`` (the soil file's
    static soil, a measurement; ``out=None`` allowed); ``extend_days``: real days after the season
    (static soil only; :attr:`CeresNFreeRun.n_ext`, fewer when the weather file ends earlier). Raises
    :class:`FileNotFoundError` naming the missing nitrogen-on files (:func:`missing_n_tables`),
    :class:`ValueError` when the native days are not the tables' days, :class:`NotImplementedError`
    for a treatment the nitrogen day does not run (observed pest damage, ``METMP`` other than ``D``,
    an unported nitrogen input)."""
    from agrijax.forcing.dssat_hourly import dssat_hourly_weather, hourly_geometry
    from agrijax.forcing.dssat_weather import DSSAT486_WEATHER
    from agrijax.io.dssat import read_filex
    from agrijax.io.dssat.native_management import switches, treatment_levels
    from agrijax.io.dssat.native_soil import find_soil_profile, native_soil
    from agrijax.models.day_dssat486_n_adapters import (
        NSoilForcing,
        NSoilSeasinit,
        stemp_seasinit_weather,
        stemp_tav_tamp,
    )
    from agrijax.processes.soil_heat.stemp import SoilTempParams
    from agrijax.processes.soil_om.state import SoilOmParams
    from agrijax.processes.solutes.state import SolutesParams
    from agrijax.sites.soil_n_inputs import soil_n_inputs
    from agrijax.sites.soil_om_inputs import soil_om_inputs

    fx = Path(filex)
    eng = Path(engine)
    key = treatment_key(fx.stem, trno)
    if soilprop not in SOILPROPS:
        raise ValueError(f"soilprop={soilprop!r}: one of {SOILPROPS}")
    replay = soilprop == "replay"
    if extend_days and replay:
        raise ValueError(f"{key}: extend_days needs the static soil (the replay tables end with the season)")
    if replay:
        if out is None or data is None:
            raise ValueError(
                f"{key}: the SOILPROP replay needs the nitrogen-on run directory and data directory"
            )
        miss = missing_n_tables(fx.stem, trno, data)
        if miss:
            raise FileNotFoundError(f"{key}: nitrogen-on tables missing: {[str(p) for p in miss]}")
    run_dir = None if out is None else Path(out)
    data_dir = None if data is None else Path(data)
    x = _water_side(fx, trno, run_dir, data_dir, eng, soilprop, extend_days)
    days = x.days
    ext = x.extension if x.n_ext else None
    if ext is not None:  # the real days after the season: the nitrogen side is built on them too
        days = np.concatenate([days, np.asarray(x.extension_crop.yrdoy, dtype=np.int64)])
    nl = x.nl
    std = dssat_data_dir(eng)
    pst = std / PEST_FILE
    xf = read_filex(fx)
    yrplt = int(np.asarray(x.params_crop.yrplt).reshape(-1)[0])
    why = _pest_refusal(fx, xf, trno, yrplt, pst) if pst.is_file() else None
    if why:
        raise NotImplementedError(f"{key}: {why}")
    fl = xf["FIELDS"][int(treatment_levels(xf, trno)["FL"])]
    prof = find_soil_profile(str(fl["ID_SOIL"]).strip(), [fx.parent, eng / "example_data" / "Soil"])
    soil = native_soil(prof, switches(xf, trno).mesol)
    sdata = std / "StandardData"
    dl = [int(d) for d in days]
    n_ini, n_add = soil_n_inputs(
        fx, trno, prof, soil, days=dl, fertilizer_file=sdata / "FERCH048.SDA", dtype=jnp.float32
    )
    om_ini, om_add = soil_om_inputs(
        fx, trno, prof, soil, days=dl, residue_file=sdata / "RESCH048.SDA",
        fertilizer_file=sdata / "FERCH048.SDA", dtype=jnp.float32,
    )  # fmt: skip
    n_ini, n_add, om_ini, om_add = (_layers_of(r, nl) for r in (n_ini, n_add, om_ini, om_add))
    tables: dict[str, dict[str, np.ndarray]] = {}
    if replay:
        assert data_dir is not None
        tables = {t: _load_table(data_dir, key, t) for t in REPLAY_TABLES}
        props = _soilprop("replay", days, nl, key, tables=tables)
    else:
        props = _soilprop("static", days, nl, key, site=x.site, bd=om_ini.bd)
    doy = days % 1000
    n_soil = NSoilForcing(
        yrdoy=jnp.asarray(days, jnp.int32), doy=jnp.asarray(doy, jnp.float64), bd=props.bd,
        kg2ppm_integr=props.kg2ppm_integr, additions=n_add, om_additions=om_add,
    )  # fmt: skip
    wpath, site = n_weather_header(fx, trno, run_dir, engine=eng)
    xlat = float(site.get("LAT", 0.0))
    tav, tamp = stemp_tav_tamp(site.get("TAV"), site.get("AMP"))
    refht = site.get("REFHT")
    windht = site.get("WNDHT")
    s = x.series
    if ext is not None:
        s = {
            k: np.concatenate([np.asarray(s[k]), np.asarray(ext[k])])
            for k in ("tmax_w", "tmin_w", "srad", "wind_run")
        }
    geom = hourly_geometry(doy, xlat, refht, windht)
    f64 = lambda v: jnp.asarray(np.asarray(v, np.float64))  # noqa: E731
    tmin = f64(s["tmin_w"])
    hourly = dssat_hourly_weather(
        geom, f64(s["tmax_w"]), tmin, f64(s["srad"]), jnp.full_like(tmin, PAR_NONE), tmin, f64(s["wind_run"])
    )
    start = _days_back(int(days[0]))
    w0 = _weather_day(wpath, start)
    wx0 = stemp_seasinit_weather(
        start_doy=start % 1000, next_doy=int(doy[0]), xlat=xlat, tmax=w0["tmax"], tmin=w0["tmin"],
        srad=w0["srad"], par=w0["par"], tdew=w0["tdew"] if w0["tdew"] > TDEW_MISSING else w0["tmin"],
        windsp=w0["wind"] if w0["wind"] > 0.0 else DSSAT486_WEATHER.wind_default, refht=refht, windht=windht,
        dtype=jnp.float64,
    )  # fmt: skip
    seasinit = NSoilSeasinit(**props.seasinit, weather=wx0)
    metmp = _filex_option(xf, trno, "METHODS", "METMP", METMP_DAY)
    if metmp not in METMP_CODES:
        metmp = METMP_DAY
    if metmp != METMP_DAY:
        raise NotImplementedError(f"{key}: METMP {metmp} (the nitrogen day runs STEMP with METMP = D)")
    st = x.site
    heat = SoilTempParams(
        ds=f64(st.ds), dlayr=f64(st.dlayr), bd=jnp.asarray(seasinit.bd), ll=f64(st.ll), dul=f64(st.dul),
        xlat=jnp.asarray(xlat, jnp.float64), tav=jnp.asarray(tav, jnp.float64),
        tamp=jnp.asarray(tamp, jnp.float64), water=True, method=METMP_DAY,
    )  # fmt: skip
    soil_params = {
        "solutes": SolutesParams(initial=n_ini),
        "soil_om": SoilOmParams(initial=om_ini, n_initial=n_ini),
        "soil_heat": heat,
    }
    notes = {"soilprop": soilprop, "weather_file": str(wpath)}
    return CeresNFreeRun(x, soil_params, n_soil, hourly, seasinit, tables, notes)
