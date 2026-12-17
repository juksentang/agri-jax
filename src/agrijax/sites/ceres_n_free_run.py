"""Host-side: the inputs of the DSSAT-CSM v4.8.6.0 day with nitrogen on and the soil nitrogen computed
(:mod:`agrijax.models.day_dssat486_n`, ``soil_n="computed"``) run free for one CERES-Maize treatment.

For treatment ``trno`` of a maize FileX, :func:`ceres_n_free_run_inputs` gives :class:`CeresNFreeRun`:

* **the water side**: the maize free run's inputs from the public files
  (:func:`agrijax.sites.dssat_free_run.free_run_inputs` with ``source="native"``: the soil, the initial
  water, the weather and the management of the FileX, the ``.SOL`` and the standard data) on the days
  of the reference run ``out`` (``dscsm048`` with ``NITRO = Y`` at the published cultivar,
  :func:`~agrijax.sites.dssat_free_run.run_reference` with ``nitrogen=True``): the real days are that
  run's days, with no weather after them (:attr:`CeresNFreeRun.n_ext` = 0);
* **the soil properties** (``soilprop``): ``"computed"`` (the form :func:`agrijax.calib.calibrate`
  and the facade use by default) is ``SOILDYN`` itself (:func:`~agrijax.models.day_dssat486_n.
  day_dssat486_n` with ``soilprop="computed"``): the daily ``SOILPROP`` formed in the day from the
  computed soil organic matter on the baseline of the soil file (the season's first record, ``COARSE``
  of the soil's texture, ``MEINF`` of the FileX; :meth:`CeresNFreeRun.soil_dyn_params`), as
  ``Soil/SoilUtilities/SOILDYN.for:1193-1416`` moves ``BD``, ``DUL``, ``SAT`` and
  ``KG2PPM = 10 / (BD DLAYR)`` (``:997``) with the organic matter; public files only, no table read,
  ``out=None`` allowed (the season is then the native free run's own, without DSSAT); the static series
  of the forcing is built but not read. ``"static"`` is a labelled deviation: the soil file's static
  soil (``BD``, ``DLAYR``, ``LL``, ``DUL``, ``SAT`` every day, ``KG2PPM`` of that soil), public files
  only. ``"replay"`` is the maintainers' cross-check of the instrumented reference: the soil series of
  the nitrogen-on water tables (``<data>/n/n_on``), ``BD`` of the soil-driver table and ``KG2PPM`` of
  the ``SOILPROP`` table (``<data>/n/dumps/tables/ceres_n486/<key>_soil_drivers.npz``,
  ``<key>_soil_props_on.npz``) on each day and the SEASINIT soil from the ``SOILPROP`` table's row of
  the first day; the native days must be the tables' days (else :class:`ValueError`). ``extend_days``
  adds the real days after the season (:attr:`CeresNFreeRun.n_ext`: the water side's weather extension,
  :func:`~agrijax.sites.dssat_free_run.free_run_inputs` with ``extend_days``, and the nitrogen records
  and the hourly weather on the same days), with the computed or the static soil, not the replay;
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

**The soil series on the extension days.** The extension days are real days for the nitrogen side (its
records, the weather and the hourly weather are those days' own), not padding. The extension exists
with the computed and the static soil (the replay tables end with the season, so ``extend_days`` with
the replay is refused). With ``soilprop="computed"`` the day forms the soil properties itself on every
real day, the extension included (the static series is built but not read); with ``"static"`` the
slot's daily soil series (:attr:`CeresNFreeRun.soil_series`: ``BD``, ``KG2PPM``, ``OC`` beside the
water side's static rows of ``soil_dyn``) and ``n_soil``'s ``BD`` and ``KG2PPM`` hold the soil file's
static soil on those days too. After the extension, padding holds the last real day.

Source: DSSAT-CSM v4.8.6.0 Soil/SOIL.for:127-167, Soil/SoilUtilities/SOILDYN.for:627-711, 997, 1193-1416,
Weather/weathr.for:147-303 (SEASINIT, the wind and dew-point defaults :283, :287), SPAM/STEMP.for:139-200,
Plant/Generic-Pest/PEST.for:174-178, Plant/Generic-Pest/IPPROG.for:181-182, InputModule/IPSIM.for:701, BSD-3.
"""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from agrijax.io.dssat._host import on_host
from agrijax.sites.dssat_free_run import FreeRunInputs, dssat_data_dir, treatment_key
from agrijax.sites.soil_n_side import (
    N_ADDITIONS,
    N_HELD,
    OM_ADDITIONS,
    OM_HELD,
    filex_option,
    n_weather_header,
    native_soil_n_records,
    soil_heat_inputs,
    soil_module_params,
    soil_n_forcing_over,
    soildyn_coarse,
)
from agrijax.sites.soil_n_side import pad_series as _pad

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
#: daily nitrogen tables of the instrumented engine (``<key>_soil_drivers.npz``, ``<key>_soil_props_on.npz``)
N_ON = Path("n") / "n_on"
N_TABLES = Path("n") / "dumps" / "tables" / "ceres_n486"
#: the nitrogen tables the ``SOILPROP`` replay reads (``<key>_<name>.npz`` under :data:`N_TABLES`)
REPLAY_TABLES = ("soil_drivers", "soil_props_on")
#: the soil properties of the run (module docstring): the labelled nitrogen-on ``SOILPROP`` replay, or
#: the soil file's static soil (a measurement), ``"computed"`` ``SOILDYN`` itself on the computed soil
#: organic matter (public files only)
SOILPROPS = ("replay", "static", "computed")
#: the simulated crop's code (``CONTROL % CROP``) of a maize FileX, for the soil organic matter's
#: senescence fractions (``SoilOrg`` reads the crop's ``RESCH048.SDA`` row)
CROP_CODE = "MZ"
#: the CERES-Maize pest coefficient file (``Data/Pest``), read for the pest refusal
PEST_FILE = Path("Pest") / "MZCER048.PST"


def missing_n_tables(exp: str, trno: int, data: str | os.PathLike[str]) -> list[Path]:
    """The nitrogen-on files the ``SOILPROP`` replay of treatment ``trno`` of ``exp`` needs and that are
    not under ``data``: the nitrogen-on water tables (:func:`~agrijax.sites.dssat_free_run.missing_tables`
    of ``<data>/n/n_on``) and the two nitrogen tables (:data:`REPLAY_TABLES`), by path."""
    from agrijax.sites.dssat_free_run import missing_tables

    d = Path(data)
    key = treatment_key(exp, trno)
    out = list(missing_tables(exp, trno, d / N_ON))
    from agrijax.port.data_layout import data_name

    out += [
        p for p in (d / N_TABLES / f"{key}_{data_name(d, t)}.npz" for t in REPLAY_TABLES) if not p.is_file()
    ]
    return out


def _load_table(data: Path, key: str, name: str) -> dict[str, np.ndarray]:
    """``{field: array, "date": dates}`` of the nitrogen table ``<key>_<name>.npz`` (``name`` as
    :func:`~agrijax.port.data_layout.data_name` maps it)."""
    from agrijax.port.data_layout import data_name

    z = np.load(data / N_TABLES / f"{key}_{data_name(data, name)}.npz", allow_pickle=False)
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
    row on or before planting, Plant/Generic-Pest/IPPROG.for:181-182). With ``ISWDIS = Y``, a T file and
    no ``pest_file`` the treatment is refused: whether it holds a damage cannot be told."""
    from agrijax.io.dssat.observed import find_observed_files, read_filet

    if filex_option(x, trno, "OPTIONS", "DISES", "N") != "Y":
        return None
    _, filet = find_observed_files(filex)
    if filet is None or not filet.is_file():
        return None
    if not pest_file.is_file():  # the damage cannot be checked: refuse, never run as if there were none
        return (
            f"ISWDIS = Y with observations in {filet.name}, but the pest file {pest_file} that names the "
            "pest damage variables is missing (dscsm048 stops without it too)"
        )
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


class _SoilProp(NamedTuple):
    """The soil properties the soil modules read beside the day soil of the water side: ``BD`` at the
    phase ``soil`` and ``KG2PPM`` at ``soil_integr`` (``[days, layers]``) and the SEASINIT soil; and
    the record PS1 at the INTEGR exit of each day (``series``, the slot's daily series: every field the
    nitrogen-on ``SOILPROP`` table holds, :func:`_integr_series`) and ``BD``, ``KG2PPM``, ``OC`` of the
    season's first record (``first``, ``[layers]``)."""

    bd: jax.Array
    kg2ppm_integr: jax.Array
    seasinit: dict[str, jax.Array]
    series: dict[str, np.ndarray]
    first: dict[str, np.ndarray]


#: the fields of the record PS1 the nitrogen-on ``SOILPROP`` table can hold, layered and scalar
_SP_LAYERED = ("dlayr", "ds", "ll", "dul", "sat", "swcn", "bd", "kg2ppm", "oc")
_SP_SCALAR = ("cn", "swcon")


def _integr_series(
    sp: Mapping[str, np.ndarray], sd: Mapping[str, np.ndarray], at_sp: Any, at: Any, nl: int, oc: Any
) -> dict[str, np.ndarray]:
    """The record PS1 at the INTEGR exit of each day from the nitrogen-on ``SOILPROP`` table ``sp``
    (rows ``at_sp``): every field the table holds. Where it holds no ``BD``, the soil drivers' ``SP_BD``
    of the next day's RATE row (the INTEGR row of day t is the RATE row of day t + 1); where it holds
    no ``OC``, the soil's ``oc`` every day."""
    n_rows = int(np.asarray(sp["date"]).shape[0])
    out = {k: np.asarray(sp[k.upper()], np.float64)[at_sp, ..., :nl] for k in _SP_LAYERED if k.upper() in sp}
    for k in _SP_SCALAR:
        if k.upper() in sp:
            out[k] = np.asarray(sp[k.upper()], np.float64).reshape(n_rows, -1)[at_sp, 0]
    if "bd" not in out:
        nxt = np.minimum(np.asarray(at) + 1, int(np.asarray(sd["date"]).shape[0]) - 1)
        out["bd"] = np.asarray(sd["SP_BD"], np.float64)[nxt, ..., :nl]
    if "oc" not in out:
        out["oc"] = np.broadcast_to(np.asarray(oc, np.float64)[..., :nl], (len(at_sp), nl)).copy()
    return out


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
    oc: Any = None,
) -> _SoilProp:
    """The soil properties of ``days`` on ``nl`` layers (module docstring). ``oc``: the soil's ``OC``
    (``SLOC``, the SEASINIT value of the record; the static soil's every day; ``None``: 0)."""
    n = int(np.asarray(days).shape[0])
    oc = np.zeros(nl) if oc is None else oc
    if soilprop == "replay":
        assert tables is not None
        sd, sp = tables["soil_drivers"], tables["soil_props_on"]
        at = _rows_of(sd["date"], days, f"{key} soil_drivers")
        at_sp = _rows_of(sp["date"], days, f"{key} soil_props_on")
        lay = lambda t, k, i: jnp.asarray(np.asarray(t[k], np.float64)[i, ..., :nl])  # noqa: E731
        i0 = int(at_sp[0])
        row0 = lambda k: jnp.asarray(np.asarray(sp[k], np.float64)[i0, :nl])  # noqa: E731
        seasinit = {
            "ds": row0("DS"), "dlayr": row0("DLAYR"),
            "bd": jnp.asarray(np.asarray(sd["SP_BD"], np.float64)[int(at[0]), :nl]), "ll": row0("LL"),
            "dul": row0("DUL"),
        }  # fmt: skip
        # the record at the INTEGR exit: the nitrogen-on SOILDYN tables (the first record: SOIL's
        # drivers of the first day, the soil's OC)
        tab = lambda t, k, i: np.asarray(t[k], np.float64)[i, ..., :nl]  # noqa: E731
        series = _integr_series(sp, sd, at_sp, at, nl, oc)
        # (no SP_KG2PPM in the drivers: the record forms it from BD and DLAYR)
        i0d = int(at[0])
        first = {k: tab(sd, f"SP_{k.upper()}", i0d) for k in ("bd", "kg2ppm") if f"SP_{k.upper()}" in sd}
        first["oc"] = np.asarray(oc, np.float64)[..., :nl]
        return _SoilProp(
            bd=lay(sd, "SP_BD", at),
            kg2ppm_integr=lay(sp, "KG2PPM", at_sp),
            seasinit=seasinit,
            series=series,
            first=first,
        )
    from agrijax.models.day_dssat486 import dssat_soil_values
    from agrijax.sites.dssat_free_run import SOIL_VALUES

    f64 = lambda v: np.asarray(v, np.float64)[..., :nl]  # noqa: E731
    # the record's values under the water side's soil-value convention (the thickness the record
    # carries, :meth:`FreeRunInputs.soil_record`), KG2PPM formed from them
    conv = lambda v: np.asarray(dssat_soil_values(f64(v), SOIL_VALUES), np.float64)  # noqa: E731
    b = conv(bd)
    tile = lambda v: jnp.asarray(np.broadcast_to(v, (n, nl)).copy())  # noqa: E731
    seasinit = {k: jnp.asarray(f64(getattr(site, k))) for k in ("ds", "dlayr", "ll", "dul")}
    seasinit["bd"] = jnp.asarray(b)
    k2 = _static_kg2ppm(b, conv(site.dlayr))
    first = {"bd": b, "kg2ppm": k2, "oc": conv(oc)}
    series = {k: np.broadcast_to(v, (n, nl)).copy() for k, v in first.items()}
    return _SoilProp(bd=tile(b), kg2ppm_integr=tile(k2), seasinit=seasinit, series=series, first=first)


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
    #: the record PS1 at the INTEGR exit of each day from the nitrogen-on tables (``[days, ...]``; the
    #: water side's series where empty) and ``BD``, ``KG2PPM``, ``OC`` of the season's first record
    soil_series: dict[str, np.ndarray] = field(default_factory=dict, repr=False)
    soil_first: dict[str, np.ndarray] = field(default_factory=dict, repr=False)
    #: ``soilprop="computed"``: ``COARSE`` of the layers (``coarse``) and ``MEINF`` (``meinf``) of the
    #: baseline of ``SOILDYN`` (:meth:`soil_dyn_params`); empty for the series forms (``soildyn`` is the
    #: water side's replay flag)
    soildyn_base: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def soilprop(self) -> str:
        """The soil properties of the run: ``"replay"``, ``"static"`` or ``"computed"``."""
        return str(self.notes.get("soilprop", "replay"))

    @property
    def soilprop_form(self) -> str:
        """The day's form of the soil properties (``soilprop`` of
        :func:`~agrijax.models.day_dssat486_n.day_dssat486_n`): ``"computed"`` or ``"series"``."""
        return "computed" if self.soilprop == "computed" else "series"

    def soil_dyn_params(self) -> Any:
        """The baseline of ``SOILDYN`` (``soilprop="computed"``): the season's first record
        (:meth:`soil_record`, the soil as ``SOILDYN`` holds it after RUNINIT), ``COARSE``, ``MEINF``,
        the record stored as ``REAL*4`` (the reference's ``SOILPROP``)."""
        from agrijax.processes.soil_dyn import SoilDynParams

        if not self.soildyn_base:
            raise ValueError(f"{self.key}: soilprop={self.soilprop!r} has no SOILDYN baseline")
        b = self.soildyn_base
        return SoilDynParams.of_record(self.soil_record(), coarse=b["coarse"], meinf=b["meinf"], real4=True)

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
        sd = self.soil_dyn_params() if self.soilprop == "computed" else None
        return n_day_params(
            x.site, x.params_crop, ksevap=x.ksevap, ktrans=x.ksevap if x.ktrans is None else x.ktrans,
            c4=bool(x.c4), soil_dyn=sd, **self.soil_params,
        )  # fmt: skip

    def forcing(self, n: int | None = None) -> dict[str, Any]:
        """The day's global forcing over ``n >= n_days`` days (default the season): the water side's
        (:meth:`FreeRunInputs.forcing`) with the slot's daily series from :attr:`soil_series`,
        ``n_soil`` and ``hourly``; the extension's real days first (:attr:`n_ext`), then on the padded
        days the state-like series hold their last real day and the additions are zero (module
        docstring: what the slot's series holds on the extension days)."""
        from agrijax.processes.soil_dyn import REPLAY_FORCING

        n = self.n_days if n is None else int(n)
        if n < self.n_days:
            raise ValueError(f"{self.key}: cannot pad a {self.n_days}-day season to {n} days")
        nd = self.n_days + min(n - self.n_days, self.n_ext)  # the real days of the n
        f = self.x.forcing(n)
        sd = f[REPLAY_FORCING]
        f[REPLAY_FORCING] = sd.replace(**{k: jnp.asarray(_pad(v, n)) for k, v in self.soil_series.items()})
        f["n_soil"], f["hourly"] = soil_n_forcing_over(self.n_soil, self.hourly, nd, n)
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
            n_model(self.mesev, self.soilprop_form),
            stack_trees([p]),
            stack_trees([self.forcing(n)]),
            stack_trees([self.state(p0)]),
        )
        return {k: jax.tree.map(lambda a: np.asarray(a)[0], v) for k, v in out.items()}

    def soil_record(self) -> Any:
        """The season's first record PS1: the water side's (:meth:`FreeRunInputs.soil_record`) with
        ``BD``, ``KG2PPM`` and ``OC`` of :attr:`soil_first`."""
        return _record_with(self.x.soil_record(), self.soil_first)

    def state(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """The morning state of the first day: the water side's soil, the crop with nitrogen on and the
        soil modules' season initialisation (:func:`~agrijax.models.day_dssat486_n.n_initial_state`)."""
        from agrijax.models.day_dssat486_n import n_initial_state
        from agrijax.processes.crop.ceres_maize.n_state import CeresMaizeNState

        p = self.params() if params is None else params
        soil = self.x.soil_state(p)
        soil["bucket"] = soil["bucket"].replace(soil_prop=self.soil_record())
        return n_initial_state(
            crop=CeresMaizeNState.initial(p["crop"], 1, nitrogen=True), **soil, soil_n="computed", params=p,
            seasinit=self.seasinit, soilprop=self.soilprop_form,
        )  # fmt: skip


_N_MODELS: dict[tuple[str, str], Any] = {}


def n_model(mesev: str, soilprop: str = "series") -> Any:
    """The compiled nitrogen day (``soil_n="computed"``, the soil properties ``soilprop``: the slot's
    series or ``SOILDYN`` computed) with the daily outputs of
    :func:`~agrijax.models.day_dssat486_n.n_day_outputs`, for the soil evaporation ``mesev``; one per
    ``(mesev, soilprop)``, kept (its compiled runner is reused for the same shapes)."""
    from agrijax.models.day_dssat486_n import N_SLOT, day_dssat486_n, n_day_outputs, n_day_processes

    key = (mesev, soilprop)
    if key not in _N_MODELS:
        _N_MODELS[key] = day_dssat486_n(N_SLOT, soil_n="computed", soilprop=soilprop).compile(
            n_day_processes(N_SLOT, mesev=mesev, soil_n="computed", soilprop=soilprop),
            outputs=n_day_outputs(N_SLOT, soil_n="computed", soilprop=soilprop),
            exact_lags=True,
        )
    return _N_MODELS[key]


def _record_with(record: Any, extra: Mapping[str, Any]) -> Any:
    """``record`` (PS1) with the fields of ``extra`` (``bd``, ``kg2ppm``, ``oc``) and ``POROS`` formed
    again (:func:`~agrijax.processes.soil_dyn.soil_record`)."""
    from agrijax.processes.soil_dyn import soil_record

    keep = ("dlayr", "ds", "ll", "dul", "sat", "swcn", "cn", "swcon")
    kw: dict[str, Any] = {k: getattr(record, k) for k in keep}
    kw.update({k: jnp.asarray(v) for k, v in extra.items()})
    return soil_record(**kw)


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
    the soil forcing for ``"replay"``, with ``extend_days`` real days after the season (static or
    computed soil)."""
    from agrijax.sites.dssat_free_run import free_run_inputs

    key = treatment_key(fx.stem, trno)
    nat = free_run_inputs(fx, trno, out, engine=engine, source="native", extend_days=int(extend_days))
    if soilprop in ("static", "computed"):
        if nat.soildyn:
            raise ValueError(f"{key}: the native inputs carry a SOILPROP replay")
        return dataclasses.replace(nat, notes={**nat.notes, "soilprop": soilprop})
    assert data is not None and out is not None
    tab = free_run_inputs(fx, trno, out, data / N_ON, engine=engine, source="tables")
    if not np.array_equal(nat.days, tab.days):
        raise ValueError(f"{key}: the native days {nat.days[:2]}... are not the tables' {tab.days[:2]}...")
    notes = {**nat.notes, "soilprop": "replay"}
    if not tab.soildyn:
        return dataclasses.replace(nat, notes=notes)
    soil = {k: v for k, v in tab.series.items() if k.startswith(("soil_", "sd_"))}
    notes.update(soildyn_replay=True, soilprop_replay="nitrogen-on SOILDYN tables")
    return dataclasses.replace(nat, soildyn=True, series={**nat.series, **soil}, notes=notes)


@on_host()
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
    ``"computed"`` (``SOILDYN`` in the day, public files only; ``out=None`` allowed), ``"static"`` (the
    soil file's static soil, a labelled deviation; ``out=None`` allowed) or ``"replay"`` (the
    maintainers' nitrogen-on ``SOILPROP`` replay); ``extend_days``: real days after the season
    (static or computed soil only; :attr:`CeresNFreeRun.n_ext`, fewer when the weather file ends
    earlier). Raises
    :class:`FileNotFoundError` naming the missing nitrogen-on files (:func:`missing_n_tables`),
    :class:`ValueError` when the native days are not the tables' days, :class:`NotImplementedError`
    for a treatment the nitrogen day does not run (observed pest damage, or ``ISWDIS = Y`` with a T
    file and no pest file to check it; ``METMP`` other than ``D``,
    an unported nitrogen input)."""
    from agrijax.io.dssat import read_filex
    from agrijax.models.day_dssat486_soil_n_adapters import NSoilForcing, NSoilSeasinit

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
    why = _pest_refusal(fx, xf, trno, yrplt, pst)
    if why:
        raise NotImplementedError(f"{key}: {why}")
    rec = native_soil_n_records(
        fx, xf, trno, days=days, nl=nl, engine=eng, standard_data=std / "StandardData", crop=CROP_CODE
    )
    om_ini = rec.om_initial
    tables: dict[str, dict[str, np.ndarray]] = {}
    if replay:
        assert data_dir is not None
        tables = {t: _load_table(data_dir, key, t) for t in REPLAY_TABLES}
        props = _soilprop("replay", days, nl, key, tables=tables, oc=om_ini.oc)
    else:
        props = _soilprop("static", days, nl, key, site=x.site, bd=om_ini.bd, oc=om_ini.oc)
    base: dict[str, Any] = {}
    if soilprop == "computed":  # the SOILDYN baseline: COARSE of the layers and MEINF of the treatment
        from agrijax.io.dssat.native_management import switches

        base = {"coarse": soildyn_coarse(fx, xf, trno, engine=eng, nl=nl), "meinf": switches(xf, trno).infil}
    doy = days % 1000
    n_soil = NSoilForcing(
        yrdoy=jnp.asarray(days, jnp.int32), doy=jnp.asarray(doy, jnp.float64), bd=props.bd,
        kg2ppm_integr=props.kg2ppm_integr, additions=rec.n_additions, om_additions=rec.om_additions,
    )  # fmt: skip
    s = x.series
    if ext is not None:
        s = {
            k: np.concatenate([np.asarray(s[k]), np.asarray(ext[k])])
            for k in ("tmax_w", "tmin_w", "srad", "wind_run")
        }
    # the maize day has no STEMP of its own and CERES-Maize reads no hourly PAR
    heat = soil_heat_inputs(
        fx, xf, trno, key=key, days=days, series=s, run_dir=run_dir, engine=eng, site=x.site,
        bd=props.seasinit["bd"], par=None,
    )  # fmt: skip
    hourly = heat.hourly
    seasinit = NSoilSeasinit(**props.seasinit, weather=heat.weather0)
    soil_params = soil_module_params(rec, heat.params)
    wpath = heat.weather_file
    notes = {"soilprop": soilprop, "weather_file": str(wpath)}
    return CeresNFreeRun(
        x,
        soil_params,
        n_soil,
        hourly,
        seasinit,
        tables,
        notes,
        soil_series=props.series,
        soil_first=props.first,
        soildyn_base=base,
    )
