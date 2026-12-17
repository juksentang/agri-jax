"""Drivers of the CERES soil organic matter port (``agrijax.processes.soil_om``) from the DSSAT-CSM
v4.8.6.0 reference data.

Two sources, both outside the repository under ``<data-dir>/n``:

* **call dumps** (``dumps/tables/ceres_n486/cases/<ROUTINE>/<EXP>_t<NN>.npz``, read with the call-dump
  reader of the inorganic-nitrogen harness): every call of ``SoilOrg``, ``SoilOrg_init`` and
  ``SoilNi_init`` on the dumped treatments with its arguments and ``SAVE``d locals at entry (``in.``)
  and exit (``out.``). :func:`init_inputs`, :func:`rate_inputs` and :func:`integr_inputs` rebuild the
  port's state, parameters and forcing of one call from the entry values; the dump tests compare the
  exit values.
* **daily replay tables** (``dumps/tables/ceres_n486/<key>_{soil_drivers,plant_drivers,soil_n,
  soil_props_on}.npz``): the drivers of whole seasons on every treatment of the nitrogen-on set,
  :func:`season_drivers`; each input of ``soil_om.rate`` is named with its table, field and phase in
  :data:`DRIVER_TABLE`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, NamedTuple

import jax.numpy as jnp
import numpy as np
from solutes_season_harness import CallDump, call_dump

from agrijax.iface.crop import CropResidueOut
from agrijax.iface.nitrogen import SoilNConc, SoilNInitial, SoilOmAdditions, SoilOmInitial, SomNFlux
from agrijax.iface.surface import DssatSoilTemperature
from agrijax.port.data_layout import data_name
from agrijax.processes.soil_om.state import SoilOmForcing, SoilOmParams, SoilOmState

__all__ = [
    "DRIVER_TABLE",
    "DUMPED",
    "TABLES",
    "Inputs",
    "SeasonDrivers",
    "call_dump",
    "chained_season",
    "init_inputs",
    "integr_inputs",
    "rate_inputs",
    "season_drivers",
]

TABLES = Path("n") / "dumps" / "tables" / "ceres_n486"
#: the treatments with call dumps
DUMPED: tuple[str, ...] = (
    "UFGA8201_t01", "UFGA8201_t04", "UFGA8201_t06", "IBWA8301_t01", "IBWA8301_t03", "IUAF9901_t01",
    "SIAZ9501_t03", "SIAZ9601_t02", "SIAZ9601_t07", "BRPI0202_t01", "FLSC8101_t02",
)  # fmt: skip
SEASINIT, RATE, INTEGR = 2, 3, 4
F32 = np.float32
NL = 20
#: each input of ``soil_om.rate`` and where the season driver takes it from: (table, field, phase)
DRIVER_TABLE: dict[str, tuple[str, str, str]] = {
    "sw (P7)": (
        "soil_drivers",
        "SW",
        "SoilNi RATE entry of day d: the start-of-day SW (WATBAL RATE leaves SW)",
    ),
    "soil_temp.st (PC3)": ("soil_drivers", "ST", "SoilNi RATE entry of day d: yesterday's STEMP"),
    "soil_n_conc.no3_ppm (PN7)": ("soil_n", "NO3", "SoilNi INTEGR exit of day d-1"),
    "soil_n_conc.nh4_ppm (PN7)": ("soil_n", "NH4", "SoilNi INTEGR exit of day d-1"),
    "soil_n_conc.kg2ppm (PN7)": ("soil_n", "SP_KG2PPM", "SoilNi INTEGR exit of day d-1"),
    "residue (P18)": ("plant_drivers", "SENESCE%RESWT, SENESCE%RESE", "MZ_NUPTAK exit of day d-1"),
    "dlayr, ll, dul, sat": ("soil_props_on", "DLAYR, LL, DUL, SAT", "SOILDYN INTEGR exit of day d-1"),
}


def _f(x: Any) -> Any:
    return jnp.asarray(np.asarray(x, F32))


class Inputs(NamedTuple):
    """State, parameters and forcing of one call."""

    state: SoilOmState
    params: SoilOmParams
    forcing: Any


def _active(s: CallDump, j: int, key: str = "in.SOILPROP%NLAYR") -> np.ndarray:
    return np.arange(NL) < int(s[key][j])


def _initial(s: CallDump, j: int, side: str = "in") -> SoilOmInitial:
    g = lambda k: s[f"{side}.{k}"][j]  # noqa: E731
    return SoilOmInitial.zeros(NL, jnp.float32).replace(
        sen_frac=_f([g("SEN_PRCHO"), g("SEN_PRCEL"), g("SEN_PRLIG")]), dmod=_f(g("SOILPROP%DMOD"))
    )


def _forcing(s: CallDump, j: int, act: np.ndarray) -> SoilOmForcing:
    L = lambda k: _f(np.where(act, np.asarray(s[f"in.SOILPROP%{k}"][j], F32), F32(0.0)))  # noqa: E731
    yrdoy = int(s["in.CONTROL%YRDOY"][j])
    add = SoilOmAdditions(
        res_day=jnp.asarray(yrdoy == int(s["in.OMADATA%RESDAT"][j])), res_wt=_f(s["in.OMADATA%RESWT"][j]),
        res_n=_f(s["in.OMADATA%RESE"][j][:, 0]), res_frac=_f([s["out.PRCHO"][j], s["out.PRCEL"][j], s["out.PRLIG"][j]]),
        restype=jnp.asarray(0, jnp.int32), cum_res_wt=_f(s["in.OMADATA%CUMRESWT"][j]),
        cum_res_n=_f(s["in.OMADATA%CUMRESE"][j][0]),
    )  # fmt: skip
    return SoilOmForcing(dlayr=L("DLAYR"), ds=L("DS"), ll=L("LL"), dul=L("DUL"), sat=L("SAT"), additions=add)


def _state(s: CallDump, j: int, act: np.ndarray, *, rates: bool) -> SoilOmState:
    """The state at the entry of call ``j`` (``rates``: with the day's rates of the RATE call before)."""
    g = lambda k: s[f"in.{k}"][j]  # noqa: E731
    L = lambda k: _f(np.where(act, np.asarray(g(k), F32), F32(0.0)))  # noqa: E731
    sen = np.asarray(g("SENESCE%RESWT"), F32)
    sene = np.asarray(g("SENESCE%RESE"), F32)[:, 0]
    st = SoilOmState.zeros(NL, 1, jnp.float32).replace(
        fpool=_f(g("FPOOL")), fon=_f(g("FON")), ssomc=_f(g("SSOMC")[1:]), ssome=_f(g("SSOME")[1:, 0]),
        somlit=_f(g("SOMLIT")), swef=_f(g("SWEF")), mulchmass=_f(g("MULCH%MULCHMASS")),
        mulchn=_f(g("MULCH%MULCHN")), cumsenwt=_f(g("CUMSENWT")), cumsenn=_f(g("CUMSENN")), sw=L("SW"),
        soil_temp=DssatSoilTemperature(st=L("ST"), srftemp=_f(0.0)),
        soil_n_conc=SoilNConc(no3_ppm=L("NO3"), nh4_ppm=L("NH4"), kg2ppm=L("SOILPROP%KG2PPM")),
        residue=CropResidueOut(
            surface_dm=_f(sen[:1]), surface_n=_f(sene[:1]), root_dm=_f(sen[None, 1:]),
            root_n=_f(sene[None, 1:]), kind=_f([0.0]),
        ),
    )  # fmt: skip
    if rates:
        st = st.replace(
            dltfpool=_f(g("DLTFPOOL")), dltfon=_f(g("DLTFON")), dlthumc=_f(g("DLTHUMC")[1:]),
            dlthume=_f(g("DLTHUME")[1:, 0]), dltsrf=_f(g("DLTSRF")), dltsrfn=_f(g("DLTSRFN")),
            som_flux=SomNFlux(
                mnr=_f(g("MNR")[:, 0]), imm=_f(g("IMM")[:, 0]), ssomc=_f(g("SSOMC")), litc=_f(g("LITC")),
                somlitc=_f(g("SOMLITC")),
            ),
        )  # fmt: skip
    return st


def _params(s: CallDump, j: int, act: np.ndarray, side: str = "in") -> SoilOmParams:
    ph = _f(np.where(act, np.asarray(s[f"{side}.SOILPROP%PH"][j], F32), F32(0.0)))
    return SoilOmParams(
        initial=_initial(s, j, side), n_initial=SoilNInitial.zeros(NL, jnp.float32).replace(ph=ph)
    )


def rate_inputs(soilorg: CallDump, j: int) -> Inputs:
    """State, parameters and forcing of the ``SoilOrg`` RATE call ``j`` from its entry values."""
    act = _active(soilorg, j)
    return Inputs(_state(soilorg, j, act, rates=False), _params(soilorg, j, act), _forcing(soilorg, j, act))


def integr_inputs(soilorg: CallDump, j: int) -> Inputs:
    """State, parameters and forcing of the ``SoilOrg`` INTEGR call ``j`` from its entry values (the
    rates of the day's RATE call are ``SAVE``d locals)."""
    act = _active(soilorg, j)
    return Inputs(_state(soilorg, j, act, rates=True), _params(soilorg, j, act), _forcing(soilorg, j, act))


def init_inputs(org_init: CallDump, ni_init: CallDump, soilorg: CallDump) -> Inputs:
    """State (empty), parameters and forcing of the SEASINIT call of ``SoilOrg``: the residue and soil
    of the ``SoilOrg_init`` entry (``in.SOILPROP``) and its exit locals (the residue it read, the
    ``IPSOIL`` chemistry of the previous crop), the initial ``NO3``/``NH4`` of the ``SoilNi_init`` exit
    (the concentrations read, floored at 1e-6) and the senesced-matter chemistry of the ``SoilOrg``
    SEASINIT exit."""
    o = org_init
    j = 0
    act = _active(o, j)
    L = lambda k: _f(np.where(act, np.asarray(o[f"in.SOILPROP%{k}"][j], F32), F32(0.0)))  # noqa: E731
    out = lambda k: _f(o[f"out.{k}"][j])  # noqa: E731
    js = int(soilorg.calls(SEASINIT)[0])
    init = SoilOmInitial(
        icrt=out("ICRT"), icnod=out("ICNOD"), icres=out("ICRES"), icren=out("ICREN"), icrip=out("ICRIP"),
        icrid=out("ICRID"), init_frac=_f([o["out.PRCHO"][j], o["out.PRCEL"][j], o["out.PRLIG"][j]]),
        init_rcn=out("RCN"),
        sen_frac=_f([soilorg["out.SEN_PRCHO"][js], soilorg["out.SEN_PRCEL"][js], soilorg["out.SEN_PRLIG"][js]]),
        oc=L("OC"), totn=L("TOTN"), bd=L("BD"), dmod=_f(o["in.SOILPROP%DMOD"][j]),
    )  # fmt: skip
    nact = np.arange(NL) < int(ni_init["out.NLAYR"][0])
    n = lambda k: _f(np.where(nact, np.asarray(ni_init[f"out.{k}"][0], F32), F32(0.0)))  # noqa: E731
    z = jnp.zeros((NL,), jnp.float32)
    nin = SoilNInitial(no3_init=n("NO3"), nh4_init=n("NH4"), ph=L("PH"), cec=z, adcoef=z, oc=L("OC"))
    from types import SimpleNamespace

    return Inputs(
        SoilOmState.zeros(NL, 1, jnp.float32), SoilOmParams(initial=init, n_initial=nin),
        SimpleNamespace(dlayr=L("DLAYR"), ds=L("DS")),
    )  # fmt: skip


def chained_season(data_dir: Path, key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, int] | None:
    """The season of ``soil_om`` chained on its own pools (``soilorg_init``, then ``soilorg_rate`` and
    ``soilorg_integr`` for every dumped RATE and INTEGR call, each fed the ports, the soil and the
    day's application of its dumped call): ``(keys, somlit, somlitc, nlayr)`` of every integration
    (the SEASINIT pass keyed ``10 YRDOY - 5``, an INTEGR call ``10 YRDOY + 5``), ``None`` without the
    dumps. Runs eagerly in float32."""
    from agrijax.processes.soil_om.init import soilorg_init
    from agrijax.processes.soil_om.integrate import soilorg_integr
    from agrijax.processes.soil_om.model import soilorg_rate

    o = call_dump(data_dir, "SOILORG_INIT", key)
    ni = call_dump(data_dir, "SOILNI_INIT", key)
    s = call_dump(data_dir, "SOILORG", key)
    if o is None or ni is None or s is None:
        return None
    ini = init_inputs(o, ni, s)
    st = soilorg_init.fn(*ini)
    params = ini.params
    keys = [10 * int(s.date[int(s.calls(SEASINIT)[0])]) - 5]
    somlit, somlitc = [np.asarray(st.somlit)], [np.asarray(st.som_flux.somlitc)]
    for j in range(s.date.size):
        dyn = int(s.dynamic[j])
        if dyn == RATE:
            day = rate_inputs(s, j)
            st = st.replace(sw=day.state.sw, soil_temp=day.state.soil_temp, soil_n_conc=day.state.soil_n_conc,
                            residue=day.state.residue)  # fmt: skip
            st = soilorg_rate.fn(st, params.replace(n_initial=day.params.n_initial), day.forcing)
        elif dyn == INTEGR:
            st = soilorg_integr.fn(st, params, None)
            keys.append(10 * int(s.date[j]) + 5)
            somlit.append(np.asarray(st.somlit))
            somlitc.append(np.asarray(st.som_flux.somlitc))
    nlayr = int(s["in.SOILPROP%NLAYR"][int(s.calls(SEASINIT)[0])])
    return np.asarray(keys), np.stack(somlit), np.stack(somlitc), nlayr


# ------------------------------------------------------------------------- daily replay tables
class Table:
    """One replay table (``npz``) of one treatment, rows by date."""

    def __init__(self, path: Path) -> None:
        self.z = np.load(path, allow_pickle=False)
        self.date = np.asarray(self.z["date"]).reshape(-1)
        self.files = set(self.z.files)

    def __getitem__(self, k: str) -> np.ndarray:
        return self.z[f"v.{k}"]

    def has(self, k: str) -> bool:
        return f"v.{k}" in self.files


def table(data_dir: Path, key: str, name: str, tables: Path = TABLES) -> Table | None:
    p = data_dir / tables / f"{key}_{data_name(data_dir, name)}.npz"
    return Table(p) if p.is_file() else None


class SeasonDrivers(NamedTuple):
    """The drivers of ``soil_om.rate`` and the reference values of one season, one row per day of the
    ``soil_drivers`` table (``dates``)."""

    dates: np.ndarray
    nlayr: int
    sw: np.ndarray  # [T, NL]
    st: np.ndarray
    no3: np.ndarray  # yesterday's, [T, NL]
    nh4: np.ndarray
    kg2ppm: np.ndarray
    sen_wt: np.ndarray  # yesterday's, [T, NL + 1]
    sen_n: np.ndarray
    dlayr: np.ndarray  # yesterday's SOILDYN INTEGR exit, [T, NL]
    ll: np.ndarray
    dul: np.ndarray
    sat: np.ndarray
    ref_mnr: np.ndarray  # SoilNi RATE entry of day d (today's SoilOrg RATE), [T, NL + 1]
    ref_imm: np.ndarray
    ref_ssomc: np.ndarray  # SoilOrg INTEGR exit of day d, [T, NL + 1]
    ref_litc: np.ndarray
    ref_somlitc: np.ndarray
    ref_mulchmass: np.ndarray  # [T]


def season_drivers(data_dir: Path, key: str) -> SeasonDrivers | None:
    """The season drivers of treatment ``key`` from the replay tables (:data:`DRIVER_TABLE`); ``None``
    when a table is missing. Day ``d`` of the season reads yesterday's soil nitrogen and soil
    properties and yesterday's senescence (zero before the first row of each table)."""
    sd = table(data_dir, key, "soil_drivers")
    sn = table(data_dir, key, "soil_n")
    pd = table(data_dir, key, "plant_drivers")
    sp = table(data_dir, key, "soil_props_on")
    if sd is None or sn is None or pd is None or sp is None:
        return None
    dates = sd.date
    nlayr = int(np.max(sp["NLAYR"]))
    t = dates.size

    def prev(tab: Table, k: str, shape: tuple[int, ...]) -> np.ndarray:
        """Yesterday's row of ``tab`` for each day (the row of the previous date), zeros without one."""
        out = np.zeros((t, *shape), F32)
        pos = {int(d): i for i, d in enumerate(tab.date)}
        v = np.asarray(tab[k], F32)
        for i in range(t):
            if i > 0 and int(dates[i - 1]) in pos:
                out[i] = v[pos[int(dates[i - 1])]]
        return out

    return SeasonDrivers(
        dates=dates, nlayr=nlayr, sw=np.asarray(sd["SW"], F32), st=np.asarray(sd["ST"], F32),
        no3=prev(sn, "NO3", (NL,)), nh4=prev(sn, "NH4", (NL,)), kg2ppm=prev(sn, "SP_KG2PPM", (NL,)),
        sen_wt=prev(pd, "SENESCE%RESWT", (NL + 1,)), sen_n=prev(pd, "SENESCE%RESE", (NL + 1, 3))[..., 0],
        dlayr=prev(sp, "DLAYR", (NL,)), ll=prev(sp, "LL", (NL,)), dul=prev(sp, "DUL", (NL,)),
        sat=prev(sp, "SAT", (NL,)), ref_mnr=np.asarray(sd["MNR"], F32)[..., 0],
        ref_imm=np.asarray(sd["IMM"], F32)[..., 0], ref_ssomc=np.asarray(sd["OM_SSOMC"], F32),
        ref_litc=np.asarray(sd["OM_LITC"], F32), ref_somlitc=np.asarray(sd["OM_SOMLITC"], F32),
        ref_mulchmass=np.asarray(sd["OM_MULCHMASS"], F32),
    )  # fmt: skip


# ------------------------------------------------------------------------------- whole seasons


class OmSeason(NamedTuple):
    """The inputs of a whole season of ``soil_om`` (``soilorg_init``, then ``soilorg_rate`` and
    ``soilorg_integr`` every day of the ``soil_drivers`` table) and the reference values."""

    params: SoilOmParams
    dlayr0: Any  # [NL], the SEASINIT soil
    ds0: Any
    forcing: SoilOmForcing  # time axis first
    sw: Any  # [T, NL], the ports by day
    soil_temp: DssatSoilTemperature
    soil_n_conc: SoilNConc
    residue: CropResidueOut
    dates: np.ndarray
    nlayr: int
    ref: dict[str, np.ndarray]  # the soil_drivers reference fields (MNR, IMM, OM_*), [T, ...]
    last_senesced_n: float  # SUM(SENESCE % ResE(0:NL, N)) of the last day (SoilNoPoBal.for:300-304)


def _prev_by_date(dates: np.ndarray, tab: Table, k: str, shape: tuple[int, ...]) -> np.ndarray:
    """Yesterday's row of ``tab`` for each day of ``dates`` (zeros where the table has no row of the
    day before)."""
    out = np.zeros((dates.size, *shape), F32)
    pos = {int(d): i for i, d in enumerate(tab.date)}
    v = np.asarray(tab[k], F32)
    for i in range(1, dates.size):
        r = pos.get(int(dates[i - 1]))
        if r is not None:
            out[i] = v[r]
    return out


def om_season(
    data_dir: Path,
    eng: Path,
    key: str,
    *,
    tables: Path = TABLES,
    filex: Path | None = None,
    trno: int | None = None,
) -> OmSeason | None:
    """The season of treatment ``key`` (``<EXP>_t<NN>``) of the nitrogen-on set from the replay
    tables (:data:`DRIVER_TABLE`) and the season inputs of the producers (``soil_om_inputs``,
    ``soil_n_inputs`` on the treatment's FileX, its soil profile and the engine's standard data);
    ``None`` when a table or the FileX is missing. The first day reads the season start: the
    concentrations of ``SoilNi``'s SEASINIT (``solutes_initial``) on the SEASINIT ``KG2PPM``.
    ``tables`` is the directory of the replay tables under ``data_dir``, ``filex`` and ``trno`` the
    FileX and treatment (default: the nitrogen-on experiment and the treatment of ``key``)."""
    from agrijax.io.dssat import read_filex
    from agrijax.io.dssat.native_management import switches, treatment_levels
    from agrijax.io.dssat.native_soil import find_soil_profile, native_soil
    from agrijax.processes.solutes.init import solutes_initial
    from agrijax.processes.solutes.state import SolutesParams
    from agrijax.sites.soil_n_inputs import soil_n_inputs
    from agrijax.sites.soil_om_inputs import soil_om_inputs

    sd = table(data_dir, key, "soil_drivers", tables)
    sn = table(data_dir, key, "soil_n", tables)
    pd = table(data_dir, key, "plant_drivers", tables)
    sp = table(data_dir, key, "soil_props_on", tables)
    exp, t = key.split("_t")
    trno = int(t[:2]) if trno is None else trno
    fx = data_dir / "n" / "exp" / "n_on" / exp / f"{exp}.MZX" if filex is None else filex
    if sd is None or sn is None or pd is None or sp is None or not fx.is_file():
        return None
    x = read_filex(fx)
    fl = x["FIELDS"][int(treatment_levels(x, trno)["FL"])]
    prof = find_soil_profile(
        str(fl["ID_SOIL"]).strip(), [eng / "example_data" / "Maize", eng / "example_data" / "Soil"]
    )
    soil = native_soil(prof, switches(x, trno).mesol)
    std = eng / "source" / "Data" / "StandardData"
    dates = np.asarray(sd.date)
    days = [int(d) for d in dates]
    n_ini, _ = soil_n_inputs(fx, trno, prof, soil, days=days, fertilizer_file=std / "FERCH048.SDA",
                             dtype=jnp.float32)  # fmt: skip
    om_ini, adds = soil_om_inputs(
        fx, trno, prof, soil, days=days, crop="MZ", residue_file=std / "RESCH048.SDA",
        fertilizer_file=std / "FERCH048.SDA", dtype=jnp.float32,
    )  # fmt: skip
    nl = soil.nl
    act = np.arange(NL) < nl
    dlayr0 = np.zeros(NL, F32)
    ds0 = np.zeros(NL, F32)
    dlayr0[:nl] = np.asarray(soil.dlayr, F32)[:nl]
    ds0[:nl] = np.asarray(soil.ds, F32)[:nl]
    n = dates.size
    prev = np.r_[0, np.arange(n - 1)]
    m = lambda v: np.where(act, np.asarray(v, F32), F32(0.0))  # noqa: E731
    bd0 = np.asarray(om_ini.bd, F32)
    no3 = _prev_by_date(dates, sn, "NO3", (NL,))
    nh4 = _prev_by_date(dates, sn, "NH4", (NL,))
    kg = _prev_by_date(dates, sn, "SP_KG2PPM", (NL,))
    # the first day: the concentrations of SoilNi's SEASINIT (SoilNi_init and its pass through the
    # integration block, NO3 = SNO3 KG2PPM; S/Inorganic_N/SOILNI.for:888-927), as solutes forms them
    # on the SEASINIT KG2PPM = 10 / (BD DLAYR) (``bd``: the season-start bulk density, also BD1 of
    # FLOOD_CHEM)
    ni0 = solutes_initial(SolutesParams(initial=n_ini), _f(dlayr0), bd=_f(m(bd0)), dtype=jnp.float32)
    no3[0] = m(ni0.soil_n_conc.no3_ppm)
    nh4[0] = m(ni0.soil_n_conc.nh4_ppm)
    kg[0] = m(ni0.soil_n_conc.kg2ppm)
    sen_wt = _prev_by_date(dates, pd, "SENESCE%RESWT", (NL + 1,))
    sen_n = _prev_by_date(dates, pd, "SENESCE%RESE", (NL + 1, 3))[..., 0]
    forcing = SoilOmForcing(
        dlayr=_f(m(sd["SP_DLAYR"])), ds=_f(np.broadcast_to(ds0, (n, NL))), ll=_f(m(sp["LL"][prev])),
        dul=_f(m(sp["DUL"][prev])), sat=_f(m(sp["SAT"][prev])), additions=adds,
    )  # fmt: skip
    last = pos_last = None
    pos = {int(d): i for i, d in enumerate(pd.date)}
    pos_last = pos.get(int(dates[-1]))
    last = float(np.sum(np.asarray(pd["SENESCE%RESE"], F32)[pos_last, :, 0])) if pos_last is not None else 0.0
    ref = {k: np.asarray(sd[k]) for k in ("MNR", "IMM", "OM_SSOMC", "OM_LITC", "OM_SOMLITC", "OM_MULCHMASS")}
    ref["DS"] = np.asarray(sp["DS"], F32)  # the day's SOILPROP % DS after SOILDYN INTEGR (OpSoilOrg's)
    return OmSeason(
        params=SoilOmParams(initial=om_ini, n_initial=n_ini), dlayr0=_f(dlayr0), ds0=_f(ds0), forcing=forcing,
        sw=_f(m(sd["SW"])), soil_temp=DssatSoilTemperature(st=_f(m(sd["ST"])), srftemp=_f(np.zeros(n))),
        soil_n_conc=SoilNConc(no3_ppm=_f(no3), nh4_ppm=_f(nh4), kg2ppm=_f(kg)),
        residue=CropResidueOut(
            surface_dm=_f(sen_wt[:, :1]), surface_n=_f(sen_n[:, :1]), root_dm=_f(sen_wt[:, None, 1:]),
            root_n=_f(sen_n[:, None, 1:]), kind=_f(np.zeros((n, 1))),
        ),
        dates=dates, nlayr=nl, ref=ref, last_senesced_n=last,
    )  # fmt: skip


def run_om(season: OmSeason) -> tuple[SoilOmState, SoilOmState, SoilOmState]:
    """``soilorg_init``, then RATE + INTEGR every day (``lax.scan`` under ``jit``): the initialised
    state, the daily states after RATE and after INTEGR (time axis first)."""
    import jax

    from agrijax.processes.soil_om.init import soil_om_initial
    from agrijax.processes.soil_om.integrate import soilorg_integr
    from agrijax.processes.soil_om.model import soilorg_rate

    s0 = soil_om_initial(season.params, season.dlayr0, season.ds0, dtype=jnp.float32)
    p = season.params

    def body(s: SoilOmState, x: Any) -> tuple[SoilOmState, tuple[SoilOmState, SoilOmState]]:
        f, sw, stp, conc, res = x
        s = s.replace(sw=sw, soil_temp=stp, soil_n_conc=conc, residue=res)
        r = soilorg_rate(s, p, f)
        i = soilorg_integr(r, p, f)
        return i, (r, i)

    xs = (season.forcing, season.sw, season.soil_temp, season.soil_n_conc, season.residue)
    _, (rates, integ) = jax.jit(lambda s, xs: jax.lax.scan(body, s, xs))(s0, xs)
    return s0, rates, integ


def driver_mismatches(data_dir: Path, eng: Path, key: str) -> dict[str, int]:
    """On a dumped treatment, the number of ``SoilOrg`` RATE calls whose dumped entry value differs from
    the season driver of :func:`om_season` (bit for bit), by input: the check that the replay tables
    give each input at its phase (:data:`DRIVER_TABLE`)."""
    s = call_dump(data_dir, "SOILORG", key)
    season = om_season(data_dir, eng, key)
    if s is None or season is None:
        return {}
    pos = {int(d): i for i, d in enumerate(season.dates)}
    nl = season.nlayr
    out: dict[str, int] = {}
    pairs = {
        "SW": lambda i: season.sw[i], "ST": lambda i: season.soil_temp.st[i],
        "NO3": lambda i: season.soil_n_conc.no3_ppm[i], "NH4": lambda i: season.soil_n_conc.nh4_ppm[i],
        "SOILPROP%KG2PPM": lambda i: season.soil_n_conc.kg2ppm[i],
        "SOILPROP%DLAYR": lambda i: season.forcing.dlayr[i], "SOILPROP%LL": lambda i: season.forcing.ll[i],
        "SOILPROP%DUL": lambda i: season.forcing.dul[i], "SOILPROP%SAT": lambda i: season.forcing.sat[i],
    }  # fmt: skip
    for j in s.calls(RATE):
        i = pos.get(int(s.date[int(j)]))
        if i is None:
            out["day missing"] = out.get("day missing", 0) + 1
            continue
        for name, get in pairs.items():
            if not np.array_equal(np.asarray(get(i))[:nl], np.asarray(s[f"in.{name}"][int(j)], F32)[:nl]):
                out[name] = out.get(name, 0) + 1
        sen = np.concatenate(
            [np.asarray(season.residue.surface_dm[i]), np.asarray(season.residue.root_dm[i, 0])]
        )
        if not np.array_equal(sen[: nl + 1], np.asarray(s["in.SENESCE%RESWT"][int(j)], F32)[: nl + 1]):
            out["SENESCE%RESWT"] = out.get("SENESCE%RESWT", 0) + 1
    return out


def run_coupled(om: OmSeason, ni: Any) -> tuple[SoilOmState, SoilOmState, Any]:
    """``soil_om`` and ``solutes`` computed together over the season (``lax.scan`` under ``jit``), in the
    reference's order (S/SOIL.for): ``SoilOrg`` RATE on yesterday's concentrations of ``solutes``
    (PN7), ``SoilNi`` RATE on today's ``MNR``/``IMM`` and yesterday's ``SSOMC``/``LITC`` of ``soil_om``
    (PN5), ``SoilOrg`` INTEGR, ``SoilNi`` INTEGR. ``ni`` is the season of the inorganic-nitrogen harness
    (``solutes_season_harness.season_inputs``; its replayed PN5 is not used, its P7, PC3, P6, PD2 and P22
    records are the ports ``solutes`` reads). Returns the initialised organic matter and the daily
    states of both after INTEGR (time axis first)."""
    import jax

    from agrijax.processes.soil_om.init import soil_om_initial
    from agrijax.processes.soil_om.integrate import soilorg_integr
    from agrijax.processes.soil_om.model import soilorg_rate
    from agrijax.processes.solutes.integrate import soilni_integr
    from agrijax.processes.solutes.model import soilni_rate

    om0 = soil_om_initial(om.params, om.dlayr0, om.ds0, dtype=jnp.float32)
    po, pn = om.params, ni.params

    def body(carry: Any, x: Any) -> tuple[Any, tuple[Any, Any]]:
        so, sn = carry
        fo, sw, stp, res, fn, upt, nsw, nst, can, alb = x
        so = so.replace(sw=sw, soil_temp=stp, soil_n_conc=sn.soil_n_conc, residue=res)
        so = soilorg_rate(so, po, fo)
        sn = sn.replace(som_flux=so.som_flux, uptake=upt, sw=nsw, soil_temp=nst, canopy=can, albedo=alb)
        sn = soilni_rate(sn, pn, fn)
        so = soilorg_integr(so, po, fo)
        sn = soilni_integr(sn, pn, fn)
        return (so, sn), (so, sn)

    xs = (
        om.forcing, om.sw, om.soil_temp, om.residue, ni.forcing, ni.uptake, ni.sw, ni.soil_temp, ni.canopy,
        ni.albedo,
    )  # fmt: skip
    _, (so_days, sn_days) = jax.jit(lambda c, xs: jax.lax.scan(body, c, xs))((om0, ni.state0), xs)
    return om0, so_days, sn_days
