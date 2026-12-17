"""Drivers of the inorganic soil nitrogen port (``agrijax.processes.solutes``) from the DSSAT-CSM
v4.8.6.0 reference data.

Two sources, both outside the repository under ``<data-dir>/n``:

* **call dumps** (``dumps/tables/ceres_n486/cases/<ROUTINE>/<EXP>_t<NN>.npz``): every call of
  ``SoilNi``, ``SoilNi_init``, ``Denit_Ceres``, ``NFLUX``, ``nox_pulse``, ``DayCent_diffusivity``,
  ``OXLAYER`` and ``EQUIL2`` on the dumped treatments (:data:`DUMPED`) with its arguments and ``SAVE``d locals at entry (``in.``) and exit
  (``out.``). :func:`call_dump`, :func:`rate_inputs`, :func:`integr_inputs` rebuild the port's state,
  parameters and forcing of one call from the entry values; the dump tests compare the exit values.
* **daily replay tables** (``dumps/tables/ceres_n486/<key>_{soil_drivers,plant_drivers,soil_n,spam_n_on,
  soil_props_on}.npz``) and the N-on water tables (``n_on/validation/aj_det/tables/<key>_spam_in.npz``,
  the soil albedo ``MSALB`` of the oxidation layer): the drivers of whole seasons on every treatment
  of the N-on treatment set, :func:`season_inputs`; each input of ``solutes.rate`` and
  ``solutes.integr`` is named with its port (or the forcing, or the module's own state), table, field
  and phase in :data:`DRIVER_TABLE`. The port records the module reads (P7 ``sw``, PC3
  ``soil_temp``, P6 ``canopy``, PD2 ``albedo``, PN5 ``som_flux``, P22 ``uptake``) are built per day as
  their producers leave them for the day's RATE call; ``KG2PPM`` of the phase ``soil`` is the module's
  carried state, not a driver.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any, NamedTuple

import jax.numpy as jnp
import numpy as np

from agrijax.iface.crop import CanopyRecord
from agrijax.iface.nitrogen import SoilNAdditions, SoilNConc, SoilNInitial, SomNFlux
from agrijax.iface.soil import NodeNUptake, SoilMineralN
from agrijax.iface.surface import DssatSoilTemperature, SoilAlbedo
from agrijax.port.data_layout import data_name
from agrijax.processes.solutes.state import SolutesForcing, SolutesParams, SolutesState

__all__ = [
    "CASES",
    "DUMPED",
    "CallDump",
    "call_dump",
    "integr_inputs",
    "ox_state",
    "rate_inputs",
]

#: the call dumps of the instrumented reference (relative to the data directory)
CASES = Path("n") / "dumps" / "tables" / "ceres_n486" / "cases"
#: the treatments with call dumps (a subset of the N-on set in sets.json)
DUMPED: tuple[str, ...] = (
    "UFGA8201_t01", "UFGA8201_t04", "UFGA8201_t06", "IBWA8301_t01", "IBWA8301_t03", "IUAF9901_t01",
    "SIAZ9501_t03", "SIAZ9601_t02", "SIAZ9601_t07", "BRPI0202_t01", "FLSC8101_t02",
)  # fmt: skip
SEASINIT, RATE, INTEGR = 2, 3, 4
F32 = np.float32


class CallDump:
    """One routine's call dump of one treatment (lazy ``npz``), indexed by call."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.z = np.load(path, allow_pickle=False)
        self.files = set(self.z.files)

    def __getitem__(self, k: str) -> np.ndarray:
        return self.z[k]

    def has(self, k: str) -> bool:
        return k in self.files

    @functools.cached_property
    def dynamic(self) -> np.ndarray:
        """The call's ``DYNAMIC`` (``CONTROL % DYNAMIC`` where the routine gets ``CONTROL``); a routine
        without one (``DayCent_diffusivity``) is called only in RATE."""
        for k in ("in.CONTROL%DYNAMIC", "in.DYNAMIC"):
            if self.has(k):
                return np.asarray(self.z[k]).reshape(-1)
        return np.full(self.date.shape, RATE)

    @functools.cached_property
    def date(self) -> np.ndarray:
        return np.asarray(self.z["date"]).reshape(-1)

    def calls(self, dynamic: int) -> np.ndarray:
        return np.nonzero(self.dynamic == dynamic)[0]

    def at(self, date: int, dynamic: int, nth: int = 0) -> int | None:
        """The index of the ``nth`` call with ``dynamic`` on ``date`` (``None`` if there is none)."""
        idx = np.nonzero((self.date == date) & (self.dynamic == dynamic))[0]
        return int(idx[nth]) if idx.size > nth else None


def call_dump(data_dir: Path, routine: str, key: str) -> CallDump | None:
    """The bundle of ``routine`` for ``key`` (``<EXP>_t<NN>``), ``None`` when it is not there."""
    p = data_dir / CASES / routine / f"{key}.npz"
    return CallDump(p) if p.is_file() else None


def _f(x: Any) -> Any:
    return jnp.asarray(np.asarray(x, F32))


def _chr(v: Any) -> str:
    b = np.asarray(v).reshape(-1)[0]
    return (b.decode() if isinstance(b, bytes) else str(b)).strip().upper()


def nox_rotated(c: CallDump, j: int, side: str = "in") -> tuple[Any, Any, Any, Any, Any]:
    """``nox_pulse``'s ring buffers of call ``j`` rotated to the port's layout (current entry first):
    ``(ppt, pulse_l, pulse_m, pulse_h, pflag)``."""

    def rot(buf: str, ptr: str) -> Any:
        b = np.asarray(c[f"{side}.{buf}"][j], F32)
        return _f(np.roll(b, -int(c[f"{side}.{ptr}"][j])))

    return (
        rot("CUMPPT", "NPPT"),
        rot("PL", "NPL"),
        rot("PM", "NPM"),
        rot("PH", "NPH"),
        jnp.asarray(int(c[f"{side}.PFLAG"][j]), jnp.int32),
    )


class Inputs(NamedTuple):
    """State, parameters and forcing of one call."""

    state: SolutesState
    params: SolutesParams
    forcing: SolutesForcing


def _params(s: CallDump, j: int) -> SolutesParams:
    a = lambda k: _f(s[f"in.SOILPROP%{k}"][j])  # noqa: E731
    z = jnp.zeros((s["in.SNO3"].shape[-1],), jnp.float32)
    return SolutesParams(
        initial=SoilNInitial(no3_init=z, nh4_init=z, ph=a("PH"), cec=a("CEC"), adcoef=a("ADCOEF"), oc=a("OC"))
    )


def ox_state(soilni: CallDump, j: int, ox: CallDump | None, dynamic: int) -> dict[str, Any]:
    """The oxidation layer's fields of :class:`SolutesState` at the entry of ``SoilNi`` call ``j``:
    ``OXLAYR``, ``BD1``, ``TOTAML`` and ``OC(1)`` of ``SoilNi``'s entry, ``OXLAYER``'s carried locals
    ``ALGACT``, ``OXNI``, ``OXPH`` at the entry of the day's ``OXLAYER`` call of the same ``dynamic``
    (``OXLAYER`` changes them only inside its RATE branch; ``ox`` is ``None``: their SEASINIT values)."""
    s = soilni
    o = lambda k: _f(s[f"in.OXLAYR%{k}"][j])  # noqa: E731
    jo = None if ox is None else ox.at(int(s.date[j]), dynamic)
    loc = lambda k, v: _f(v if jo is None else ox[f"in.{k}"][jo])  # noqa: E731
    zs = jnp.zeros((), jnp.float32)
    return dict(
        oxu=o("OXU"), oxh4=o("OXH4"), oxn3=o("OXN3"), dltoxu=o("DLTOXU"), dltoxh4=o("DLTOXH4"),
        dltoxn3=o("DLTOXN3"), oxlt=o("OXLT"), oxmin3=o("OXMIN3"), oxmin4=o("OXMIN4"),
        ibp=jnp.asarray(int(s["in.OXLAYR%IBP"][j]), jnp.int32),
        daily_calc=jnp.asarray(bool(s["in.OXLAYR%DAILYCALC"][j])), oxlayr_algact=o("ALGACT"),
        algact=loc("ALGACT", 0.1), oxni=loc("OXNI", 0.05), oxph=loc("OXPH", s["in.SOILPROP%PH"][j][0]),
        totaml=_f(s["in.TOTAML"][j]), amloss=zs, ox_gain=zs, bd1=_f(s["in.BD1"][j]),
        oc1=_f(s["in.SOILPROP%OC"][j][0]),
    )  # fmt: skip


def _weather(s: CallDump, j: int) -> dict[str, Any]:
    """The oxidation layer's forcing of ``SoilNi`` call ``j`` (its entry values)."""
    return dict(
        yrdoy=jnp.asarray(int(s.date[j]), jnp.int32), es=_f(s["in.ES"][j]), srad=_f(s["in.WEATHER%SRAD"][j]),
        tmax=_f(s["in.WEATHER%TMAX"][j]), tmin=_f(s["in.WEATHER%TMIN"][j]),
    )  # fmt: skip


def _soil_ports(s: CallDump, j: int, act: np.ndarray) -> dict[str, Any]:
    """The soil and canopy of ``SoilNi`` call ``j`` (its entry values): the ports P7 (``SW``), PC3
    (``ST``), P6 (``XHLAI``, one crop) and PD2 (``MSALB``), and the carried ``KG2PPM``."""
    zs = jnp.zeros((), jnp.float32)
    lai = _f(s["in.XHLAI"][j])[None]
    return dict(
        sw=_layers(s, j, "in.SW", act), soil_temp=DssatSoilTemperature(st=_layers(s, j, "in.ST", act), srftemp=zs),
        canopy=CanopyRecord(lai=lai, tlai=lai, height=jnp.zeros((1,), jnp.float32)),
        albedo=SoilAlbedo(msalb=_f(s["in.SOILPROP%MSALB"][j]), swalb=zs),
        kg2ppm=_layers(s, j, "in.SOILPROP%KG2PPM", act),
    )  # fmt: skip


def _additions(
    s: CallDump, j: int, act: np.ndarray, fert: bool, doy: int, *, zero: bool = False
) -> SoilNAdditions:
    """``SoilNAdditions`` of call ``j`` from the dumped ``FERTDATA`` and ``IUON``/``IUOF``/``LFD10`` (the
    urea flag as the hydrolysis reads it: the exit ``IUON``; the flush day ``DOY == IUOF`` of the exit,
    after today's application moved it). ``zero``: no additions (an INTEGR call)."""
    lay = lambda k: jnp.zeros((act.size,), jnp.float32) if zero else _layers(s, j, f"in.FERTDATA%{k}", act)  # noqa: E731
    sc = lambda k: jnp.asarray(F32(0.0) if zero else F32(s[f"in.FERTDATA%{k}"][j]))  # noqa: E731
    return SoilNAdditions(
        add_no3=lay("ADDSNO3"), add_nh4=lay("ADDSNH4"), add_urea=lay("ADDUREA"), add_oxu=sc("ADDOXU"),
        add_oxh4=sc("ADDOXH4"), add_oxn3=sc("ADDOXN3"), fert_day=jnp.asarray(bool(fert)),
        fertype=jnp.asarray(int(s["in.FERTDATA%FERTYPE"][j]), jnp.int32),
        uninco=jnp.asarray(bool(s["in.FERTDATA%UNINCO"][j])), iuon=jnp.asarray(bool(s["out.IUON"][j])),
        urea_flush=jnp.asarray(doy == int(s["out.IUOF"][j])),
        lfd10=jnp.asarray(int(s["out.LFD10"][j]), jnp.int32),
    )  # fmt: skip


def _active(s: CallDump, j: int) -> np.ndarray:
    nl = int(s["in.SOILPROP%NLAYR"][j])
    return np.arange(s["in.SNO3"].shape[-1]) < nl


def _layers(s: CallDump, j: int, k: str, active: np.ndarray) -> Any:
    return _f(np.where(active, np.asarray(s[k][j], F32), F32(0.0)))


def rate_inputs(
    soilni: CallDump, j: int, denit: CallDump | None, nox: CallDump | None, ox: CallDump | None = None
) -> Inputs:
    """The state, parameters and forcing of the ``SoilNi`` RATE call ``j`` from its entry values,
    with ``Denit_Ceres``'s ``DLAG``/``NDAYS_WET``, ``nox_pulse``'s buffers and ``OXLAYER``'s carried
    locals (:func:`ox_state`) from their own bundles at the entry of the same day's call (their
    ``SAVE``d locals are not ``SoilNi``'s)."""
    s = soilni
    act = _active(s, j)
    L = lambda k: _layers(s, j, f"in.{k}", act)  # noqa: E731
    sc = lambda k: _f(s[f"in.{k}"][j])  # noqa: E731
    date = int(s.date[j])
    n = act.size
    if denit is not None and (jd := denit.at(date, RATE)) is not None:
        dlag = jnp.asarray(np.asarray(denit["in.DLAG"][jd]).astype(np.int32))
        ndw = jnp.asarray(np.asarray(denit["in.NDAYS_WET"][jd]).astype(np.int32))
    else:
        dlag = ndw = jnp.zeros((n,), jnp.int32)
    if nox is not None and (jx := nox.at(date, RATE)) is not None:
        ppt, pl, pm, ph, pflag = nox_rotated(nox, jx)
    else:
        ppt, pl, pm, ph, pflag = (
            jnp.zeros((15,), jnp.float32), jnp.ones((2,), jnp.float32), jnp.ones((6,), jnp.float32),
            jnp.ones((13,), jnp.float32), jnp.zeros((), jnp.int32),
        )  # fmt: skip
    z = jnp.zeros((n,), jnp.float32)
    zs = jnp.zeros((), jnp.float32)
    som = SomNFlux(
        mnr=_f(s["in.MNR"][j][..., 0]), imm=_f(s["in.IMM"][j][..., 0]), ssomc=_f(s["in.SSOMC"][j]),
        litc=_f(s["in.LITC"][j]), somlitc=_f(np.asarray(s["in.SSOMC"][j]) + np.asarray(s["in.LITC"][j])),
    )  # fmt: skip
    state = SolutesState(
        sno3=L("SNO3"), snh4=L("SNH4"), urea=L("UREA"), dltsno3=z, dltsnh4=z, dlturea=z, tfnity=L("TFNITY"),
        dlag=dlag, ndays_wet=ndw, swef=sc("SWEF"), ppt=ppt, pulse_l=pl, pulse_m=pm, pulse_h=ph, pflag=pflag,
        nitrif=z, n2o_nitrif=z, noflux=z, denitrif=z, n2o_denit=z, n2_flux=z, tnitrify=zs, tnofluxd=zs,
        tleachd=zs, nnom_residual=zs, ncheck_gain=zs, no3_plant=z, nh4_plant=z, wtnup=sc("WTNUP"),
        cumsumfert=sc("CUMSUMFERT"), cminern=sc("CMINERN"), cimmobn=sc("CIMMOBN"), cnitrify=sc("CNITRIFY"),
        cn2onitrif=sc("CN2ONITRIF"), cnoflux=sc("CNOFLUX"), cnox=sc("CNOX"), cn2odenit=zs, cn2=zs,
        cleach=sc("CLEACH"), cntiledr=sc("CNTILEDR"), som_flux=som,
        uptake=NodeNUptake(no3=L("UNO3")[None], nh4=L("UNH4")[None]),
        soil_n=SoilMineralN(no3=z, nh4=z), soil_n_conc=SoilNConc(no3_ppm=z, nh4_ppm=z, kg2ppm=z),
        **ox_state(s, j, ox, RATE), **_soil_ports(s, j, act),
    )  # fmt: skip
    if denit is not None and (jd := denit.at(date, RATE)) is not None:
        state = state.replace(cn2odenit=_f(denit["in.CN2ODENIT"][jd]), cn2=_f(denit["in.CN2"][jd]))
    doy = date % 1000
    sp = lambda k: _layers(s, j, f"in.SOILPROP%{k}", act)  # noqa: E731
    fert = int(s["in.FERTDATA%FERTDAY"][j]) == date
    forcing = SolutesForcing(
        drn=L("DRN"), upflow=L("UPFLOW"), rain=_f(s["in.WEATHER%RAIN"][j]), snow=sc("SNOW"), bd=sp("BD"),
        dlayr=sp("DLAYR"), ll=sp("LL"), dul=sp("DUL"), sat=sp("SAT"), kg2ppm_integr=sp("KG2PPM"),
        additions=_additions(s, j, act, fert, doy), **_weather(s, j),
    )  # fmt: skip
    return Inputs(state, _params(s, j), forcing)


def integr_inputs(soilni: CallDump, j: int, ox: CallDump | None = None) -> Inputs:
    """The state, parameters and forcing of the ``SoilNi`` INTEGR call ``j`` from its entry values
    (``SOILPROP`` at the INTEGR entry is the phase ``soil_integr``)."""
    s = soilni
    act = _active(s, j)
    L = lambda k: _layers(s, j, f"in.{k}", act)  # noqa: E731
    sc = lambda k: _f(s[f"in.{k}"][j])  # noqa: E731
    n = act.size
    z = jnp.zeros((n,), jnp.float32)
    zs = jnp.zeros((), jnp.float32)
    zi = jnp.zeros((n,), jnp.int32)
    som = SomNFlux(
        mnr=_f(s["in.MNR"][j][..., 0]), imm=_f(s["in.IMM"][j][..., 0]), ssomc=_f(s["in.SSOMC"][j]),
        litc=_f(s["in.LITC"][j]), somlitc=_f(np.asarray(s["in.SSOMC"][j]) + np.asarray(s["in.LITC"][j])),
    )  # fmt: skip
    state = SolutesState(
        sno3=L("SNO3"), snh4=L("SNH4"), urea=L("UREA"), dltsno3=L("DLTSNO3"), dltsnh4=L("DLTSNH4"),
        dlturea=L("DLTUREA"), tfnity=L("TFNITY"), dlag=zi, ndays_wet=zi, swef=sc("SWEF"),
        ppt=jnp.zeros((15,), jnp.float32), pulse_l=jnp.ones((2,), jnp.float32), pulse_m=jnp.ones((6,), jnp.float32),
        pulse_h=jnp.ones((13,), jnp.float32), pflag=jnp.zeros((), jnp.int32), nitrif=L("NITRIF"),
        n2o_nitrif=L("N2ONITRIF"), noflux=L("NOFLUX"), denitrif=z, n2o_denit=z, n2_flux=z,
        tnitrify=sc("TNITRIFY"), tnofluxd=sc("TNOFLUXD"), tleachd=sc("TLEACHD"), nnom_residual=zs,
        ncheck_gain=zs, no3_plant=z, nh4_plant=z, wtnup=sc("WTNUP"), cumsumfert=sc("CUMSUMFERT"),
        cminern=sc("CMINERN"), cimmobn=sc("CIMMOBN"), cnitrify=sc("CNITRIFY"), cn2onitrif=sc("CN2ONITRIF"),
        cnoflux=sc("CNOFLUX"), cnox=sc("CNOX"), cn2odenit=zs, cn2=zs, cleach=sc("CLEACH"),
        cntiledr=sc("CNTILEDR"), som_flux=som, uptake=NodeNUptake(no3=z[None], nh4=z[None]),
        soil_n=SoilMineralN(no3=z, nh4=z), soil_n_conc=SoilNConc(no3_ppm=z, nh4_ppm=z, kg2ppm=z),
        **ox_state(s, j, ox, INTEGR), **_soil_ports(s, j, act),
    )  # fmt: skip
    sp = lambda k: _layers(s, j, f"in.SOILPROP%{k}", act)  # noqa: E731
    forcing = SolutesForcing(
        drn=L("DRN"), upflow=L("UPFLOW"), rain=_f(s["in.WEATHER%RAIN"][j]), snow=sc("SNOW"), bd=sp("BD"),
        dlayr=sp("DLAYR"), ll=sp("LL"), dul=sp("DUL"), sat=sp("SAT"), kg2ppm_integr=sp("KG2PPM"),
        additions=_additions(s, j, act, False, int(s.date[j]) % 1000, zero=True), **_weather(s, j),
    )  # fmt: skip
    return Inputs(state, _params(s, j), forcing)


# ------------------------------------------------------------------------------- whole seasons
#: the tables of one treatment (``<key>_<name>.npz`` under the tables directory)
TABLES = Path("n") / "dumps" / "tables" / "ceres_n486"
SEASON_TABLES: tuple[str, ...] = ("soil_drivers", "plant_drivers", "soil_n", "spam_n_on", "soil_props_on")
#: the N-on water tables of SPAM's inputs (``<key>_spam_in.npz``: the soil albedo ``MSALB``)
SPAM_IN = Path("n") / "n_on" / "validation" / "aj_det" / "tables"
#: the treatment sets and the day sets
N_SETS = Path("n") / "sets"
#: the key of the N-on treatment set in ``sets.json``
N_ON_SET = "maize_n"
#: printed reference: the one-treatment N-on runs
REF_TRT = Path("n") / "ref_n_on_trt"
#: urea in a layer above which an application switches the hydrolysis on (SOILNI.for:367)
UREA_ON = 1e-4
#: days from a urea application to the day its remaining urea becomes ammonium (SOILNI.for:369)
UREA_DAYS = 21
#: days from a fertiliser day to LFD10 (SOILNI.for:390)
LFD_DAYS = 10


class Driver(NamedTuple):
    """One input of ``solutes.rate``/``solutes.integr``: where it comes from."""

    table: str  # the table (or "derived")
    field: str  # the table's field, or the rule
    phase: str  # the call that reads it and the row
    port: str = "forcing"  # the port record that delivers it, "forcing", "own state" or "season input"


#: every input of the entries with its port (``port``), table, field and phase (the state's ports,
#: the module's own carried ``KG2PPM`` and the forcing; the season constants of ``SoilNInitial``).
#: ``row d``: the RATE-entry row of the day, ``row d-1``: the previous day's row (the first day: its own
#: row, the SEASINIT soil, dSOM = 0 on the first RATE call)
DRIVER_TABLE: dict[str, Driver] = {
    "sw": Driver("soil_drivers", "SW", "RATE, row d (the start-of-day SW)", "P7 soil_water.theta"),
    "soil_temp.st": Driver(
        "soil_drivers", "ST", "RATE, row d (yesterday's STEMP: SOIL RATE before SPAM RATE)",
        "PC3 iface.soil_temp_dssat",
    ),
    "canopy.lai": Driver(
        "spam_n_on", "XHLAI", "P6 lai, lag 1: RATE of d reads the crop's XHLAI of d-1, as SPAM RATE of d, row d",
        "P6 iface.canopy.{slot}",
    ),
    "albedo.msalb": Driver(
        "spam_in", "MSALB_S", "PD2, same day: RATE, row d (today's SOILDYN RATE, SOILDYN.for:1053)",
        "PD2 iface.soil_albedo",
    ),
    "kg2ppm": Driver(
        "derived", "KG2PPM of the previous INTEGR (forcing.kg2ppm_integr of d-1; the first day seasinit.kg2ppm)",
        "own state, carried: yesterday's SOILDYN INTEGR (SOILDYN.for:1368)", "own state",
    ),
    "forcing.drn": Driver("soil_drivers", "DRN", "RATE, row d"),
    "forcing.upflow": Driver("soil_drivers", "UPFLOW", "RATE, row d"),
    "forcing.rain": Driver("soil_drivers", "RAIN_W", "RATE, row d"),
    "forcing.snow": Driver("soil_drivers", "SNOW", "RATE, row d"),
    "forcing.bd": Driver("soil_drivers", "SP_BD", "RATE (phase soil), row d"),
    "forcing.dlayr": Driver("soil_drivers", "SP_DLAYR", "RATE (phase soil), row d"),
    "forcing.ll": Driver("soil_props_on", "LL", "RATE (phase soil), row d-1"),
    "forcing.dul": Driver("soil_props_on", "DUL", "RATE (phase soil), row d-1"),
    "forcing.sat": Driver("soil_props_on", "SAT", "RATE (phase soil), row d-1"),
    "forcing.kg2ppm_integr": Driver("soil_props_on", "KG2PPM", "INTEGR (phase soil_integr), row d"),
    "forcing.yrdoy": Driver("soil_drivers", "date", "RATE, row d"),
    "forcing.es": Driver("soil_drivers", "ES", "RATE, row d (yesterday's SPAM)"),
    "forcing.srad": Driver("soil_drivers", "SRAD_W", "RATE, row d"),
    "forcing.tmax": Driver("soil_drivers", "TMAX_W", "RATE, row d"),
    "forcing.tmin": Driver("soil_drivers", "TMIN_W", "RATE, row d"),
    "additions.add_no3": Driver("soil_drivers", "FERTDATA%ADDSNO3", "RATE, row d"),
    "additions.add_nh4": Driver("soil_drivers", "FERTDATA%ADDSNH4", "RATE, row d"),
    "additions.add_urea": Driver("soil_drivers", "FERTDATA%ADDUREA", "RATE, row d"),
    "additions.add_oxu": Driver("soil_drivers", "FERTDATA%ADDOXU", "RATE, row d"),
    "additions.add_oxh4": Driver("soil_drivers", "FERTDATA%ADDOXH4", "RATE, row d"),
    "additions.add_oxn3": Driver("soil_drivers", "FERTDATA%ADDOXN3", "RATE, row d"),
    "additions.fertype": Driver("soil_drivers", "FERTDATA%FERTYPE", "RATE, row d"),
    "additions.uninco": Driver("soil_drivers", "FERTDATA%UNINCO", "RATE and INTEGR, row d"),
    "additions.fert_day": Driver("derived", "an addition on the row (FERTDAY == YRDOY, SOILNI.for:361)", "RATE"),
    "additions.iuon": Driver("derived", "urea added > 1e-4, cleared on the flush day (SOILNI.for:367-370, 442)", "RATE"),
    "additions.urea_flush": Driver("derived", "DOY == IUOF, IUOF = DOY 21 days after the urea (SOILNI.for:369-370, 433)", "RATE"),
    "additions.lfd10": Driver("derived", "fertiliser day + 10 days, YRSIM before (SOILNI.for:309, 390)", "RATE"),
    "som_flux.mnr": Driver("soil_drivers", "MNR", "RATE, row d (today's SoilOrg RATE)", "PN5 iface.som_n_flux"),
    "som_flux.imm": Driver("soil_drivers", "IMM", "RATE, row d (today's SoilOrg RATE)", "PN5 iface.som_n_flux"),
    "som_flux.ssomc": Driver(
        "soil_drivers", "SSOMC", "RATE, row d (yesterday's SoilOrg INTEGR)", "PN5 iface.som_n_flux"
    ),
    "som_flux.litc": Driver("soil_drivers", "LITC", "RATE, row d (yesterday's SoilOrg INTEGR)", "PN5 iface.som_n_flux"),
    "som_flux.somlitc": Driver(
        "soil_drivers", "SSOMC, LITC", "RATE, row d (SSOMC + LITC of yesterday's SoilOrg INTEGR: the next OC(1))",
        "PN5 iface.som_n_flux",
    ),
    "uptake.no3": Driver(
        "plant_drivers", "UNO3", "RATE of d from the MZ_NUPTAK exit of d-1 (fill rule)", "P22 iface.root_n_uptake.{slot}"
    ),
    "uptake.nh4": Driver(
        "plant_drivers", "UNH4", "RATE of d from the MZ_NUPTAK exit of d-1 (fill rule)", "P22 iface.root_n_uptake.{slot}"
    ),
    "initial.ph": Driver("DSSAT48.INP", "*SOIL first tier, PH (SOILDYN defaults)", "season constant"),
    "initial.cec": Driver("DSSAT48.INP", "*SOIL first tier, CEC (SOILDYN defaults)", "season constant"),
    "initial.adcoef": Driver("DSSAT48.INP", "*SOIL first tier, ADCOEF (SOILDYN defaults)", "season constant"),
    "initial.oc": Driver("DSSAT48.INP", "*SOIL first tier, OC (SOILDYN estimate below 1e-3)", "SEASINIT"),
    "initial.no3_init": Driver("DSSAT48.INP", "*INITIAL CONDITIONS, SNO3 (SoilNi_init.for:97-100)", "SEASINIT"),
    "initial.nh4_init": Driver("DSSAT48.INP", "*INITIAL CONDITIONS, SNH4 (SoilNi_init.for:97-100)", "SEASINIT"),
    "seasinit.dlayr": Driver("soil_props_on", "DLAYR", "SEASINIT soil, row 0"),
    "seasinit.bd": Driver("soil_drivers", "SP_BD", "SEASINIT soil (BD1 of FLOOD_CHEM; KG2PPM), row 0"),
    "seasinit.kg2ppm": Driver(
        "derived", "10 / (BD DLAYR) of seasinit.bd, seasinit.dlayr, formed by soilni_init (SOILDYN.for:997)",
        "SEASINIT", "own state",
    ),
    "seasinit.st": Driver(
        "derived", "SEASINIT_ST = 0 of soilni_init (no soil temperature before STEMP's SEASINIT; asserted on the "
        "dumps)", "SEASINIT", "own state",
    ),
    "state.swef": Driver("soil_props_on", "DLAYR", "SEASINIT DLAYR(1), row 0"),
}  # fmt: skip


def load_tables(data_dir: Path, key: str) -> dict[str, dict[str, np.ndarray]] | None:
    """The season tables of ``key`` as ``{table: {field: array, "date": dates}}`` (``None`` if one is missing)."""
    out: dict[str, dict[str, np.ndarray]] = {}
    for t in SEASON_TABLES:
        p = data_dir / TABLES / f"{key}_{data_name(data_dir, t)}.npz"
        if not p.is_file():
            return None
        z = np.load(p, allow_pickle=False)
        out[t] = {k[2:]: np.asarray(z[k]) for k in z.files if k.startswith("v.")}
        out[t]["date"] = np.asarray(z["date"]).astype(np.int64)
    p = data_dir / SPAM_IN / f"{key}_spam_in.npz"
    if not p.is_file():
        return None
    z = np.load(p, allow_pickle=False)
    out["spam_in"] = {k[2:]: np.asarray(z[k]) for k in z.files if k.startswith("v.")}
    out["spam_in"]["date"] = np.asarray(z["date"]).astype(np.int64)
    return out


def _doy(yyyyddd: int) -> int:
    return int(yyyyddd) % 1000


def _add_days(yyyyddd: int, n: int) -> int:
    import datetime as _dt

    d = _dt.date(int(yyyyddd) // 1000, 1, 1) + _dt.timedelta(days=_doy(yyyyddd) - 1 + n)
    return d.year * 1000 + d.timetuple().tm_yday


class UreaSwitches(NamedTuple):
    fert_day: np.ndarray
    iuon: np.ndarray
    urea_flush: np.ndarray
    lfd10: np.ndarray


def urea_switches(dates: np.ndarray, add_no3: np.ndarray, add_nh4: np.ndarray, add_urea: np.ndarray,
                  yrsim: int) -> UreaSwitches:  # fmt: skip
    """``FERTDAY``, ``IUON`` (as the hydrolysis reads it), the flush day and ``LFD10`` of every RATE day
    from the day's additions (``SOILNI.for:309, 361-391, 432-443``)."""
    n = dates.size
    fert = np.zeros(n, bool)
    iuon_d = np.zeros(n, bool)
    flush = np.zeros(n, bool)
    lfd10 = np.zeros(n, np.int64)
    iuon, iuof, lfd = False, 0, int(yrsim)
    for i, d in enumerate(dates):
        d = int(d)
        fert[i] = bool(np.any(add_no3[i] > 0.0) or np.any(add_nh4[i] > 0.0) or np.any(add_urea[i] > 0.0))
        if fert[i]:
            if np.any(add_urea[i] > UREA_ON):
                iuon = True
                iuof = _doy(_add_days(d, UREA_DAYS))
            lfd = _add_days(d, LFD_DAYS)
        flush[i] = _doy(d) == iuof
        if flush[i]:
            iuon = False
        iuon_d[i] = iuon
        lfd10[i] = lfd
    return UreaSwitches(fert, iuon_d, flush, lfd10)


class UptakeFill(NamedTuple):
    no3: np.ndarray  # [day, layer] the uptake the RATE of each day subtracts
    nh4: np.ndarray
    held: list[int]  # days whose uptake is the held last value
    zero: list[int]  # days without an MZ_NUPTAK call the day before (0)


def uptake_fill(dates: np.ndarray, plant: dict[str, np.ndarray]) -> UptakeFill:
    """``UNO3``/``UNH4`` subtracted by the RATE of each day: the ``MZ_NUPTAK`` exit of the day before
    (so the RATE of the maturity day subtracts the last call's uptake: ``MZ_GROSUB`` returns at
    ``MZ_GROSUB.for:1014-1016`` before ``MZ_NUPTAK`` on that day). Without a call the day before: 0
    before the season's first call (before emergence) and after its last call (``MZ_CERES.for:728``;
    stage 6, ``MZ_GROSUB.for:1594``; measured on the call dumps: the RATE of the day after the
    maturity day subtracts 0); **held** at the last value on a day without a call between two calls
    (the low-``PLTPOP`` stage-5 return, ``MZ_GROSUB.for:1434``, keeps the ``SAVE``d uptake; measured
    on the call dumps of SIAZ9601 t02, BRPI0202 t01 and FLSC8101 t02)."""
    pd_ = {int(d): i for i, d in enumerate(plant["date"])}
    n, nl = dates.size, plant["UNO3"].shape[-1]
    no3 = np.zeros((n, nl), F32)
    nh4 = np.zeros((n, nl), F32)
    held: list[int] = []
    zero: list[int] = [int(dates[0])] if n else []  # SEASINIT leaves no uptake
    last = int(plant["date"][-1]) if plant["date"].size else -1
    keep: int | None = None
    for i in range(1, n):
        prev = int(dates[i - 1])
        if prev in pd_:
            keep = pd_[prev]
            no3[i], nh4[i] = plant["UNO3"][keep], plant["UNH4"][keep]
        elif keep is not None and prev < last:
            no3[i], nh4[i] = plant["UNO3"][keep], plant["UNH4"][keep]
            held.append(int(dates[i]))
        else:
            zero.append(int(dates[i]))
    return UptakeFill(no3, nh4, held, zero)


#: the one-treatment N-on runs with their model input file ``DSSAT48.INP`` (the runs of
#: :data:`REF_TRT`: the same ``SoilNi.OUT``)
INP_RUNS = "n/runs_plain_on"
#: SOILDYN's defaults of the soil chemistry (``S/SoilUtilities/SOILDYN.for:523-560``): pH outside
#: ``(PH_MIN, PH_MAX]``, ``CEC`` and ``ADCOEF`` at or below 0
PH_MIN, PH_MAX, PH_DEFAULT, CEC_DEFAULT = 1.0, 10.0, 7.0, 15.5
#: the value of a layer below ``NLAYR`` in ``SOILPROP`` (``PH``, ``CEC``; ``ADCOEF`` starts at 0)
MISSING = -99.0
#: SOILDYN's estimate of a missing organic carbon (``S/SoilUtilities/SOILDYN.for:676-702``): below
#: ``OC_MIN`` it is ``(OC_TEXTURE (CLAY + SILT) + OC_BASE) / OC_DIV``
OC_MIN, OC_TEXTURE, OC_BASE, OC_DIV = 1e-3, 0.15, 0.69, 10.0


def _fortran_real(field: str) -> np.float32:
    """A Fortran ``F`` input field with its decimal point (a blank field reads 0)."""
    field = field.strip()
    return F32(field) if field else F32(0.0)


def read_inp_soil(path: Path) -> dict[str, np.ndarray]:
    """Host-side: the first-tier soil layers of a ``DSSAT48.INP`` as ``SOILDYN`` reads them
    (``SOILDYN.for:263-299``: three lines after ``*SOIL ``, then ``(F6.0,6X,A200)`` and ``15F6.0``
    until the depth decreases, the blank line between the tiers reading 0): ``DS``, ``PH``, ``CEC``,
    ``ADCOEF`` with the defaults of ``SOILDYN.for:523-560`` and ``OC`` with its estimate of
    ``SOILDYN.for:676-702``."""
    lines = path.read_text(encoding="latin-1").splitlines()
    i = next(k for k, ln in enumerate(lines) if ln.startswith("*SOIL "))
    ds: list[np.float32] = []
    rows: list[list[np.float32]] = []
    for ln in lines[i + 4 :]:
        d = _fortran_real(ln[0:6])
        if ds and d < ds[-1]:
            break
        ds.append(d)
        char = ln[12:].ljust(90)
        rows.append([_fortran_real(char[6 * k : 6 * k + 6]) for k in range(15)])
    r = np.asarray(rows, F32).reshape(-1, 15)
    ph, cec, adcoef = r[:, 11], r[:, 13], r[:, 14]
    ph = np.where((ph <= PH_MIN) | (ph > PH_MAX), F32(PH_DEFAULT), ph)
    cec = np.where(cec <= 0.0, F32(CEC_DEFAULT), cec)
    adcoef = np.where(adcoef <= 0.0, F32(0.0), adcoef)
    oc, clay, silt = r[:, 6], r[:, 7], r[:, 8]
    est = (F32(OC_TEXTURE) * (clay + silt) + F32(OC_BASE)) / F32(OC_DIV)
    oc = np.where(oc < F32(OC_MIN), est, oc).astype(F32)
    return {"DS": np.asarray(ds, F32), "PH": ph, "CEC": cec, "ADCOEF": adcoef, "OC": oc}


def read_inp_initial_n(path: Path, nlayr: int) -> tuple[np.ndarray, np.ndarray]:
    """Host-side: the initial ``NO3``/``NH4`` (mg kg-1) of the ``NLAYR`` layers as ``SoilNi_init``
    reads them (``S/Inorganic_N/SoilNi_init.for:86-100``: the line after ``*INITI``, then
    ``(14X, 2(1X, F5.1))`` per layer; the written decimals override the ``.1``)."""
    lines = path.read_text(encoding="latin-1").splitlines()
    i = next(k for k, ln in enumerate(lines) if ln.startswith("*INITI"))
    body = lines[i + 2 : i + 2 + nlayr]
    assert len(body) == nlayr and not any(ln.startswith("*") for ln in body), f"{path}: {nlayr} layers"
    nh4 = np.asarray([_fortran_real(ln.ljust(26)[15:20]) for ln in body], F32)
    no3 = np.asarray([_fortran_real(ln.ljust(26)[21:26]) for ln in body], F32)
    return no3, nh4


def inp_initial(path: Path, n_layer: int) -> SoilNInitial:
    """The ``SoilNInitial`` of a treatment from its ``DSSAT48.INP`` on ``n_layer`` layers: the initial
    concentrations of :func:`read_inp_initial_n` (0 below ``NLAYR``) and ``PH``, ``CEC``, ``ADCOEF``,
    ``OC`` of :func:`read_inp_soil` (below ``NLAYR`` as ``SOILPROP`` holds them: ``-99``, ``-99``, 0;
    ``OC`` 0)."""
    soil = read_inp_soil(path)
    nl = soil["DS"].size
    no3, nh4 = read_inp_initial_n(path, nl)

    def pad(x: np.ndarray, fill: float) -> Any:
        out = np.full(n_layer, F32(fill))
        out[:nl] = x
        return jnp.asarray(out)

    return SoilNInitial(
        no3_init=pad(no3, 0.0), nh4_init=pad(nh4, 0.0), ph=pad(soil["PH"], MISSING),
        cec=pad(soil["CEC"], MISSING), adcoef=pad(soil["ADCOEF"], 0.0), oc=pad(soil["OC"], 0.0),
    )  # fmt: skip


#: the fertiliser types of ``FERCH048.SDA`` with a urease or nitrification inhibitor (``UIEFF`` or
#: ``NIEFF`` above 1e-6, ``Management/Fert_Place.for:485-498``): the port has no ``UIData``/``NIData``
#: (S/Inorganic_N/SOILNI.for:533, 657), so a season with one of them is outside its scope. Equal to
#: :func:`inhibitor_fertypes` of the reference's fertiliser file (``test_solutes_coefficients_source.py``)
INHIBITOR_FERTYPES = frozenset({202, 203, 204, 205, 208, 905, 906, 907, 908, 909})
#: the inhibitor threshold of ``Fert_Place.for:485, 497``
INHIBITOR_EFF_MIN = 1e-6


def inhibitor_fertypes(path: Path) -> frozenset[int]:
    """Host-side: the fertiliser types of a ``FERCH048.SDA`` with ``UIEFF`` or ``NIEFF`` above
    :data:`INHIBITOR_EFF_MIN`, read as ``FertType_mod.for:107-125`` does: the lines after ``@CDE`` up
    to the next ``*`` line, comment (``!``, ``@``) and blank lines skipped, the type ``(2X,I3)`` and
    ``(6X,A35,3X,8F6.0)`` (``UIEFF`` the fourth, ``NIEFF`` the sixth real)."""
    lines = path.read_text(encoding="latin-1").splitlines()
    i = next(k for k, ln in enumerate(lines) if ln.startswith("@CDE"))
    out: set[int] = set()
    for ln in lines[i + 1 :]:
        if ln[:1] in ("*", "$"):
            break
        if ln[:1] in ("!", "@") or not ln.strip():
            continue
        reals = [_fortran_real(ln.ljust(92)[44 + 6 * k : 50 + 6 * k]) for k in range(8)]
        if reals[3] > INHIBITOR_EFF_MIN or reals[5] > INHIBITOR_EFF_MIN:
            out.add(int(ln[2:5]))
    return frozenset(out)


class Season(NamedTuple):
    """The inputs of a whole season of ``solutes.rate`` + ``solutes.integr`` from ``soilni_init``
    (every RATE day), and the dates."""

    state0: SolutesState
    params: SolutesParams
    forcing: SolutesForcing  # time axis first
    som: SomNFlux  # time axis first
    uptake: NodeNUptake  # time axis first
    dates: np.ndarray  # the RATE days
    held: list[int]
    zero: list[int]
    sw: Any = None  # P7 as the RATE of each day reads it, [T, n_layer]
    soil_temp: DssatSoilTemperature | None = None  # PC3, time axis first
    canopy: CanopyRecord | None = None  # P6 as the RATE of each day reads it (written the day before)
    albedo: SoilAlbedo | None = None  # PD2 of the day


def season_inputs(t: dict[str, dict[str, np.ndarray]], initial: SoilNInitial) -> Season:
    """The season drivers of :data:`DRIVER_TABLE` for one treatment. The season starts from
    ``soilni_init`` on ``initial`` (the ``SoilNInitial`` of the treatment) and the SEASINIT soil
    (``soil_props_on`` row 0, its ``KG2PPM`` formed by ``soilni_init``, soil temperature 0:
    ``SoilNi_init`` runs before STEMP's SEASINIT, so ``TFNITY`` starts at 0); ``DLAG``, ``NDAYS_WET``, the NO pulse buffers and the season
    accumulators start as ``SoilNi``'s SEASINIT sets them. The fertiliser types carry no inhibitor
    (asserted: :data:`INHIBITOR_FERTYPES`)."""
    from agrijax.processes.solutes.init import solutes_initial

    sd, sp, pl = t["soil_drivers"], t["soil_props_on"], t["plant_drivers"]
    dates = sd["date"]
    assert np.array_equal(dates, sp["date"]) and np.array_equal(dates, t["soil_n"]["date"]), (
        "tables on different days"
    )
    spam_row = {int(d): i for i, d in enumerate(t["spam_in"]["date"])}
    missing = [int(d) for d in dates if int(d) not in spam_row]
    assert not missing, f"spam_in has no row on {missing[:5]}"
    msalb = np.asarray(t["spam_in"]["MSALB_S"], F32)[[spam_row[int(d)] for d in dates]]
    sn_row = {int(d): i for i, d in enumerate(t["spam_n_on"]["date"])}
    missing = [int(d) for d in dates if int(d) not in sn_row]
    assert not missing, f"spam_n_on has no row on {missing[:5]}"
    xhlai = np.asarray(t["spam_n_on"]["XHLAI"], F32)[[sn_row[int(d)] for d in dates]]
    fertype = np.asarray(sd["FERTDATA%FERTYPE"]).astype(np.int64).reshape(-1)
    bad = sorted(set(fertype.tolist()) & INHIBITOR_FERTYPES)
    assert not bad, f"fertiliser types with an inhibitor (NIData/UIData not ported): {bad}"
    n, nl = dates.size, sd["SW"].shape[-1]
    nlayr = np.asarray(sp["NLAYR"])
    act = np.arange(nl)[None, :] < nlayr[:, None]
    f = lambda x: jnp.asarray(np.where(act, np.asarray(x, F32), F32(0.0)))  # noqa: E731
    prev = np.r_[0, np.arange(n - 1)]  # row d-1 (the first day: its own row)
    sw = urea_switches(
        dates, sd["FERTDATA%ADDSNO3"], sd["FERTDATA%ADDSNH4"], sd["FERTDATA%ADDUREA"], int(dates[0])
    )
    up = uptake_fill(dates, pl)
    s32 = lambda x: jnp.asarray(np.asarray(x, F32))  # noqa: E731
    additions = SoilNAdditions(
        add_no3=f(sd["FERTDATA%ADDSNO3"]), add_nh4=f(sd["FERTDATA%ADDSNH4"]), add_urea=f(sd["FERTDATA%ADDUREA"]),
        add_oxu=s32(sd["FERTDATA%ADDOXU"]), add_oxh4=s32(sd["FERTDATA%ADDOXH4"]), add_oxn3=s32(sd["FERTDATA%ADDOXN3"]),
        fert_day=jnp.asarray(sw.fert_day), fertype=jnp.asarray(fertype, jnp.int32),
        uninco=jnp.asarray(np.asarray(sd["FERTDATA%UNINCO"], bool)), iuon=jnp.asarray(sw.iuon),
        urea_flush=jnp.asarray(sw.urea_flush), lfd10=jnp.asarray(sw.lfd10, jnp.int32),
    )  # fmt: skip
    forcing = SolutesForcing(
        drn=f(sd["DRN"]), upflow=f(sd["UPFLOW"]), rain=s32(sd["RAIN_W"]), snow=s32(sd["SNOW"]),
        bd=f(sd["SP_BD"]), dlayr=f(sd["SP_DLAYR"]), ll=f(sp["LL"][prev]), dul=f(sp["DUL"][prev]),
        sat=f(sp["SAT"][prev]), kg2ppm_integr=f(sp["KG2PPM"]), additions=additions,
        yrdoy=jnp.asarray(dates, jnp.int32), es=s32(sd["ES"]), srad=s32(sd["SRAD_W"]), tmax=s32(sd["TMAX_W"]),
        tmin=s32(sd["TMIN_W"]),
    )  # fmt: skip
    zt = jnp.zeros((n,), jnp.float32)
    lai = s32(xhlai)[:, None]
    canopy = CanopyRecord(lai=lai, tlai=lai, height=jnp.zeros((n, 1), jnp.float32))
    som = SomNFlux(
        mnr=jnp.asarray(np.asarray(sd["MNR"], F32)[:, :, 0]), imm=jnp.asarray(np.asarray(sd["IMM"], F32)[:, :, 0]),
        ssomc=s32(sd["SSOMC"]), litc=s32(sd["LITC"]), somlitc=s32(np.asarray(sd["SSOMC"]) + np.asarray(sd["LITC"])),
    )  # fmt: skip
    uptake = NodeNUptake(no3=jnp.asarray(up.no3)[:, None], nh4=jnp.asarray(up.nh4)[:, None])
    params = SolutesParams(initial=initial)
    state0 = solutes_initial(params, f(sp["DLAYR"])[0], bd=f(sd["SP_BD"])[0], dtype=jnp.float32)
    return Season(
        state0, params, forcing, som, uptake, dates, up.held, up.zero, sw=f(sd["SW"]),
        soil_temp=DssatSoilTemperature(st=f(sd["ST"]), srftemp=zt), canopy=canopy,
        albedo=SoilAlbedo(msalb=s32(msalb), swalb=zt),
    )  # fmt: skip


def read_soilnibal(path: Path) -> dict[str, tuple[float | None, float | None]]:
    """Host-side: the season terms of a one-treatment ``SoilNiBal.OUT`` as ``{label: (initial,
    final)}`` (kg[N] ha-1, printed with two decimals; ``None`` where a column is empty; a number
    ending before :data:`BAL_FINAL_COLUMN` is in the Initial column), plus ``"dates"``: (the
    Initial and the Final ``YRDOY``)."""
    import re

    out: dict[str, tuple[float | None, float | None]] = {}
    for ln in path.read_text(encoding="latin-1").splitlines():
        if not ln.startswith("!"):
            continue
        dates = re.findall(r"\b(\d{4})/(\d{3})\b", ln)
        if len(dates) == 2:
            y = [float(int(a) * 1000 + int(b)) for a, b in dates]
            out["dates"] = (y[0], y[1])
            continue
        nums = list(re.finditer(r"(?<![\w.])-?\d+\.\d+(?![\w.])", ln))
        if not nums:
            continue
        label = ln[1 : nums[0].start()].strip()
        if not label:
            continue
        ini = fin = None
        for m in nums:
            if m.end() < BAL_FINAL_COLUMN:
                ini = float(m.group())
            else:
                fin = float(m.group())
        out[label] = (ini, fin)
    return out


#: the character column of ``SoilNiBal.OUT`` from which a number is in the Final column (the Initial
#: column ends at 57, the Final at 76)
BAL_FINAL_COLUMN = 65


def run_season(season: Season) -> SolutesState:
    """Run RATE + INTEGR over the season (``lax.scan``), the port records P7, PC3, P6, PD2, PN5, P22 of
    each day set before its RATE call; returns the daily states (time axis first)."""
    import jax

    from agrijax.processes.solutes.integrate import soilni_integr
    from agrijax.processes.solutes.model import soilni_rate

    def body(s: SolutesState, x: Any) -> tuple[SolutesState, SolutesState]:
        f, som, upt, sw, stp, can, alb = x
        s = s.replace(som_flux=som, uptake=upt, sw=sw, soil_temp=stp, canopy=can, albedo=alb)
        s = soilni_integr(soilni_rate(s, season.params, f), season.params, f)
        return s, s

    xs = (
        season.forcing,
        season.som,
        season.uptake,
        season.sw,
        season.soil_temp,
        season.canopy,
        season.albedo,
    )
    _, days = jax.jit(lambda s0, xs: jax.lax.scan(body, s0, xs))(season.state0, xs)
    return days


class Printed(NamedTuple):
    """The daily rows of a ``SoilNi.OUT``: dates, values and decimals by column."""

    dates: np.ndarray
    values: dict[str, np.ndarray]
    decimals: dict[str, np.ndarray]


def read_soilni_out(path: Path) -> Printed:
    """Host-side: the ``@YEAR DOY ...`` table of a one-treatment ``SoilNi.OUT`` with each value's printed
    decimals (the print unit of the comparison)."""
    names: list[str] = []
    rows: list[list[str]] = []
    for ln in path.read_text(encoding="latin-1").splitlines():
        if ln.startswith("@"):
            names = ln[1:].split()
            continue
        if names and ln.strip() and not ln.startswith(("!", "*")) and ln.split()[0].isdigit():
            rows.append(ln.split())
    vals = {k: np.array([float(r[i]) for r in rows]) for i, k in enumerate(names)}
    dec = {
        k: np.array([len(r[i].split(".")[1]) if "." in r[i] else 0 for r in rows])
        for i, k in enumerate(names)
    }
    dates = (vals["YEAR"] * 1000 + vals["DOY"]).astype(np.int64)
    return Printed(dates, vals, dec)
