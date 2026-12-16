"""The processes of the nitrogen day's crop-interface adapters ``crops.<slot>.n_remap_in`` (row N2 of
:data:`agrijax.iface.contract.dssat_day_n.N_DAY_TABLE`) and ``crops.<slot>.publish_n_uptake`` (row
N8), and of its ROOTWU entry on the day's soil (row D7n).

In DSSAT-CSM the crop layers are the soil layers: ``PLANT`` receives the soil nitrogen arrays of
``SOIL`` as they are and hands its uptake back on the same layers (``CSM_Main/LAND.for:386``), so
both adapters are identities on equal grids (mass conserving: the layer sums are equal). Kept apart
from :mod:`agrijax.models.day_dssat486_n` (which builds the day) so that the conformance kit's lint,
which checks every function of the process module as a kernel, covers exactly these processes. Both
are unregistered assembly adapters, like :mod:`agrijax.models.day_dssat486_adapters`.

``water_supply.<slot>.rootwu`` of the maize day and of the nitrogen day (:data:`rootwu_day_soil`,
rows D7 and D7n) is ``ROOTWU`` (:func:`~agrijax.processes.water_supply.rootwu_supply`) on the layers
``DLAYR``, ``LL``, ``SAT`` of the day's ``SOILPROP`` when the soil forcing replays ``SOILDYN``: ``SPAM``
passes ``ROOTWU`` the ``SOILPROP`` that the previous day's ``SOILDYN`` INTEGR left, which moves with
the soil organic matter (on 16 of the 72 nitrogen-off reference runs, and with nitrogen on). Kept
here for the same reason (the kit's lint covers it).

The second form of the nitrogen day (computed soil nitrogen,
:data:`agrijax.iface.contract.dssat_day_n.N_DAY_SOIL_TABLE`) builds the forcing records of its soil
modules from the day's state and forcing with the plain helpers here (not entries): every process of a
day receives the same ``forcing_t`` (``core/model.py``), so the wrapper entries of
:mod:`agrijax.models.day_dssat486_n` build their module's forcing from their declared state reads and
``forcing_t``:

* :func:`solutes_day_forcing`, the :class:`~agrijax.processes.solutes.state.SolutesForcing` of
  ``solutes.rate`` and ``solutes.integr`` (:data:`SOLUTES_FORCING_SOURCES` field by field);
* :func:`soil_om_day_forcing`, the :class:`~agrijax.processes.soil_om.state.SoilOmForcing` of
  ``soil_om.rate`` / ``soil_om.integr``;
* :func:`stemp_day_forcing`, the :class:`~agrijax.processes.soil_heat.stemp.SoilTempWeather` of
  ``soil_heat.stemp`` (``TAVG`` of ``HMET``, the day's ``SOILPROP``);
* :func:`stemp_seasinit_weather` (host side), the day ``STEMP`` SEASINIT sees.

The soil properties come from one labelled replay: the nitrogen-on ``SOILPROP`` of the soil forcing
(``forcing["soil"].soil``: ``DS``, ``DLAYR``, ``LL``, ``DUL``, ``SAT`` at the phase ``soil``, as ``WATBAL``
and ``ROOTWU`` read them) and :class:`NSoilForcing` (``BD`` at the phase ``soil``, ``KG2PPM`` at the
phase ``soil_integr``), never the replayed tables of the soil modules' own drivers.
"""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array

from agrijax.core.ports import port
from agrijax.core.process import process
from agrijax.core.state import Forcing, State, field, get_path
from agrijax.core.units import cm_to_mm
from agrijax.forcing.dssat_hourly import dssat_hourly_weather, hourly_geometry, tav_tamp_defaults
from agrijax.forcing.dssat_weather import daylength486
from agrijax.iface.crop import CropNUptake, CropSoilNIn
from agrijax.iface.nitrogen import SoilNAdditions, SoilOmAdditions
from agrijax.iface.soil import NodeNUptake, SoilMineralN
from agrijax.processes.soil_heat.stemp import SoilTempDaySoil, SoilTempWeather
from agrijax.processes.soil_om.state import SoilOmForcing
from agrijax.processes.soil_water.bucket import BucketForcing, BucketSoil
from agrijax.processes.solutes.state import SolutesForcing
from agrijax.processes.water_supply import RootwuParams, RootwuState, rootwu_supply

__all__ = [
    "N_REMAP_IN_KEY",
    "PUBLISH_N_UPTAKE_KEY",
    "ROOTWU_DAY_SOIL_KEY",
    "SOLUTES_FORCING_SOURCES",
    "NRemapInState",
    "NSoilForcing",
    "NSoilSeasinit",
    "PublishNUptakeState",
    "n_remap_in",
    "publish_n_uptake",
    "rootwu_day_soil",
    "soil_om_day_forcing",
    "solutes_day_forcing",
    "solutes_forcing_reads",
    "stemp_day_forcing",
    "stemp_seasinit_weather",
    "stemp_tav_tamp",
]

#: registry key of the ``crops.<slot>.n_remap_in`` adapter (not registered: an assembly adapter)
N_REMAP_IN_KEY = "crop_iface/n_remap_in@dssat-4.8.6.0:faithful"
#: registry key of the ``crops.<slot>.publish_n_uptake`` adapter (not registered: an assembly adapter)
PUBLISH_N_UPTAKE_KEY = "crop_iface/publish_n_uptake@dssat-4.8.6.0:faithful"
#: registry key of the ``water_supply.<slot>.rootwu`` of the maize and nitrogen days (not registered:
#: ``water_supply/rootwu`` with the soil it is passed)
ROOTWU_DAY_SOIL_KEY = "water_supply/rootwu_day_soil@dssat-4.8.6.0:faithful"


class NRemapInState(State):
    """The records of ``crops.<slot>.n_remap_in``: the soil mineral nitrogen of the soil nodes (P19,
    read) and the crop's soil nitrogen record on its layers (P20, written)."""

    soil_n: SoilMineralN = port(description="soil mineral nitrogen after the day's soil INTEGR (P19)")
    soil_n_out: CropSoilNIn = port(description="soil mineral nitrogen on the crop layers (P20): written")


def _n_remap_in(state: NRemapInState, params: Any, forcing_t: Any) -> NRemapInState:
    """``P20 = P19``: the crop's layers are the soil's, so the soil nitrogen amounts ``SNO3``, ``SNH4``
    [kg ha-1] of each layer are handed over unchanged (the layer sums are equal).

    Source: DSSAT-CSM v4.8.6.0 CSM_Main/LAND.for:386 (``CALL PLANT(..., NH4, NO3, ...)``: the soil
    module's arrays on its layers), BSD-3.
    """
    old = state.soil_n_out
    new = CropSoilNIn(no3=state.soil_n.no3.astype(old.no3.dtype), nh4=state.soil_n.nh4.astype(old.nh4.dtype))
    return eqx.tree_at(lambda s: s.soil_n_out, state, new)


#: the adapter as an unregistered process (an assembly adapter, built with a call rather than the
#: decorator, like the maize day's adapters, so the registry's decorated set is unchanged)
n_remap_in = process(
    _n_remap_in,
    name="n_remap_in",
    reads=("soil_n",),
    writes=("soil_n_out",),
    source="DSSAT-CSM v4.8.6.0 CSM_Main/LAND.for (PLANT receives SOIL's NO3, NH4 on its layers; BSD-3)",
    fortran_name="SNO3",
    key=N_REMAP_IN_KEY,
    register=False,
    provenance="translated_bsd3",
    grid="dssat_layers",
    ref_build="dscsm048 v4.8.6.0 (build486)",
    sources=(("the crop reads the soil's mineral nitrogen on the soil layers", "CSM_Main/LAND.for:386"),),
    deviates=(),
)


class PublishNUptakeState(State):
    """The records of ``crops.<slot>.publish_n_uptake``: the crop's nitrogen uptake on its layers (P21,
    read) and the uptake the soil nitrogen subtracts on its nodes (P22, written)."""

    n_uptake: CropNUptake = port(description="nitrogen uptake of the day on the crop layers (P21)")
    root_n_out: NodeNUptake = port(description="nitrogen uptake on the soil nodes (P22): written")


def _publish_n_uptake(state: PublishNUptakeState, params: Any, forcing_t: Any) -> PublishNUptakeState:
    """``P22 = P21``: the uptake ``UNO3``, ``UNH4`` [kg ha-1 d-1] of each crop and layer, on the soil
    layers (the same layers; the sums are equal), for ``SoilNi`` to subtract the next day.

    Source: DSSAT-CSM v4.8.6.0 CSM_Main/LAND.for:386 (PLANT outputs UNO3, UNH4),
    Soil/Inorganic_N/SOILNI.for:351-352 (subtracted in the next RATE call), BSD-3.
    """
    old = state.root_n_out
    up = state.n_uptake
    new = NodeNUptake(no3=up.no3.astype(old.no3.dtype), nh4=up.nh4.astype(old.nh4.dtype))
    return eqx.tree_at(lambda s: s.root_n_out, state, new)


#: the uptake adapter as an unregistered process (an assembly adapter, like :data:`n_remap_in`)
publish_n_uptake = process(
    _publish_n_uptake,
    name="publish_n_uptake",
    reads=("n_uptake",),
    writes=("root_n_out",),
    source="DSSAT-CSM v4.8.6.0 CSM_Main/LAND.for (PLANT outputs UNO3, UNH4 on the soil layers; BSD-3)",
    fortran_name="UNO3",
    key=PUBLISH_N_UPTAKE_KEY,
    register=False,
    provenance="translated_bsd3",
    grid="dssat_layers",
    ref_build="dscsm048 v4.8.6.0 (build486)",
    sources=(
        ("the crop hands its uptake to the soil on the soil layers", "CSM_Main/LAND.for:386"),
        ("SoilNi subtracts the uptake of the previous day", "Soil/Inorganic_N/SOILNI.for:351-352"),
    ),
    deviates=(),
)


def _rootwu_day_soil(state: RootwuState, params: RootwuParams, forcing_t: BucketForcing) -> RootwuState:
    """One ``ROOTWU`` call on the soil layers ``SPAM`` passes it: ``DLAYR``, ``LL``, ``SAT`` of the
    day's ``SOILPROP`` (``forcing_t.soil``, the ``SOILDYN`` replay of the soil forcing) when the
    forcing carries it, else the static soil of ``params`` (then ``rootwu_supply`` bit for bit).
    The choice is on the forcing's structure (``None`` or a record), not on a traced value.
    The free run and the public facade always pass a record (the static site soil tiled over the
    days when there is no ``SOILDYN`` replay), so they read the forcing copy and bypass
    ``params``' ``dlayr``/``ll``/``sat``; a calibration must keep both copies equal, as
    ``calib.day_soil.with_soil`` does.

    Source: DSSAT-CSM v4.8.6.0 SPAM/SPAM.for:106-111 (DLAYR, LL, SAT from SOILPROP), :281-283
    (CALL ROOTWU), Soil/SoilUtilities/SOILDYN.for:1361, 1405 (LL of SOILPROP set at INTEGR),
    SPAM/ROOTWU.for, BSD-3.
    """
    day = forcing_t.soil
    if day is not None:
        params = params.replace(dlayr=day.dlayr, ll=day.ll, sat=day.sat)
    new = rootwu_supply(state, params, forcing_t)
    return eqx.tree_at(lambda s: (s.tss, s.rwu, s.water.trwup), state, (new.tss, new.rwu, new.water.trwup))


#: ROOTWU on the day's soil as an unregistered process (bind it with the soil forcing, ``forcing="soil"``)
rootwu_day_soil = process(
    _rootwu_day_soil,
    name="rootwu_day_soil",
    reads=("tss", "root", "water.sw"),
    writes=("tss", "rwu", "water.trwup"),
    source="DSSAT-CSM v4.8.6.0 SPAM/ROOTWU.for on the SOILPROP SPAM passes it (SPAM/SPAM.for; BSD-3)",
    fortran_name="ROOTWU",
    key=ROOTWU_DAY_SOIL_KEY,
    register=False,
    provenance="translated_bsd3",
    grid="dssat_layers",
    ref_build="dscsm048 v4.8.6.0 (build486)",
    sources=(
        ("ROOTWU receives SOILPROP DLAYR, LL, SAT", "SPAM/SPAM.for:106-111, 281-283"),
        (
            "SOILPROP LL is set at SOILDYN INTEGR; SPAM RATE sees the previous INTEGR's value",
            "Soil/SoilUtilities/SOILDYN.for:1361, 1405",
        ),
        ("layer potential uptake RWU, total TRWUP", "SPAM/ROOTWU.for, RATE (J. T. Ritchie)"),
    ),
    deviates=(
        (
            "DSSAT single precision (REAL*4) is not reproduced",
            "the kernel runs in float64 (float32 with AGRI_JAX_X64=0)",
            "tests/integration/test_day_dssat486_n_replayed_soil.py tolerances",
        ),
    ),
)


# ------------------------------------------------------------------------ the soil modules' forcing views
_TL = ("T", "n_layer")
_L = ("n_layer",)
_LAYERS = "dssat_layers"


def _day_layer(unit: str, description: str, fortran_name: str) -> Any:
    return field(unit=unit, description=description, fortran_name=fortran_name, dims=_TL, grid=_LAYERS)


def _layer(unit: str, description: str, fortran_name: str) -> Any:
    return field(unit=unit, description=description, fortran_name=fortran_name, dims=_L, grid=_LAYERS)


class NSoilForcing(Forcing):
    """The daily inputs of the soil modules that are not state of the day (time axis first, forcing
    ``n_soil`` of the nitrogen day with computed soil nitrogen): the day, the soil properties of the
    labelled nitrogen-on ``SOILPROP`` replay that the soil forcing's ``BucketSoil`` does not carry
    (``BD`` at the phase ``soil``, after yesterday's ``SOILDYN`` INTEGR, and ``KG2PPM`` at the phase
    ``soil_integr``, after today's; Soil/SoilUtilities/SOILDYN.for:1340-1368; the ``KG2PPM`` the next
    ``SoilNi`` RATE reads is the one ``solutes.integr`` stores in ``solutes``' state), and the day's
    fertiliser (``Fert_Place``) and organic-matter (``OM_Place``) additions."""

    yrdoy: Array = field(unit="YYYYDDD", description="the simulated day", fortran_name="YRDOY", dims="T")
    doy: Array = field(unit="d", description="day of year of the simulated day", fortran_name="DOY", dims="T")
    bd: Array = _day_layer("g cm-3", "bulk density of each layer (phase soil)", "BD")
    kg2ppm_integr: Array = _day_layer(
        "mg kg-1 ha kg-1", "kg ha-1 to mg kg-1 of each layer (phase soil_integr)", "KG2PPM"
    )
    additions: SoilNAdditions = field(description="the day's fertiliser additions and urea switches")
    om_additions: SoilOmAdditions = field(description="the day's organic-matter application (OMAData)")


class NSoilSeasinit(State):
    """The season initialisation's inputs of the soil modules (no time axis): the ``SOILPROP`` of SOIL
    SEASINIT (``DS``, ``DLAYR``, ``BD``, ``LL``, ``DUL``; the labelled nitrogen-on replay,
    Soil/SoilUtilities/SOILDYN.for SEASINIT; ``SoilNi`` SEASINIT forms its ``KG2PPM = 10 / (BD DLAYR)``
    itself, SOILDYN.for:997) and the day ``STEMP`` SEASINIT reads (:func:`stemp_seasinit_weather`)."""

    ds: Array = _layer("cm", "depth of the bottom of each layer", "DS")
    dlayr: Array = _layer("cm", "layer thickness (0 on a padded layer)", "DLAYR")
    bd: Array = _layer("g cm-3", "bulk density of each layer", "BD")
    ll: Array = _layer("cm3 cm-3", "lower limit of each layer", "LL")
    dul: Array = _layer("cm3 cm-3", "drained upper limit of each layer", "DUL")
    weather: SoilTempWeather = field(description="the day STEMP SEASINIT reads (doy, srad, tmax, tavg)")


def _day_soil(forcing_t: Any) -> BucketSoil:
    """The day's ``SOILPROP`` of the soil forcing (the labelled nitrogen-on ``SOILDYN`` replay); the
    nitrogen day with computed soil nitrogen always carries one (the soil modules read no static soil).

    Source: DSSAT-CSM v4.8.6.0 Soil/SoilUtilities/SOILDYN.for:1340-1368 (SOILPROP after INTEGR), BSD-3.
    """
    soil = forcing_t["soil"].soil
    if soil is None:
        raise ValueError(
            "the nitrogen day with computed soil nitrogen needs the day's SOILPROP in the soil forcing "
            "(BucketForcing.soil)"
        )
    return soil


#: the fields of :class:`~agrijax.processes.solutes.state.SolutesForcing` that
#: :func:`solutes_day_forcing` builds, with their source in the day (``{slot}`` form; ``state:`` a state
#: path, ``forcing:`` a forcing path) and the DSSAT call order that fixes the phase
SOLUTES_FORCING_SOURCES: dict[str, tuple[str, str]] = {
    "drn": ("state: soil_water.flux.drn", "WATBAL RATE before SoilNi RATE (Soil/SOIL.for:127-167)"),
    "upflow": (
        "state: soil_water.flux.upflow + iface.evaporation.soil_evaporation_layers (summed upward)",
        "MESEV = R: WATBAL RATE's UP_FLOW before SoilNi RATE; MESEV = S: WATBAL calls no UP_FLOW "
        "(Soil/SoilWater/WATBAL.for:412-425) and SoilNi reads the UPFLOW of yesterday's ESR_SoilEvap "
        "(SPAM/ESR_SoilEvap.for:175-179, SPAM RATE after SOIL RATE)",
    ),
    "snow": ("state: soil_water.snow", "WATBAL RATE SNOWFALL before SoilNi RATE (Soil/SOIL.for:127-167)"),
    "es": (
        "state: iface.evaporation.soil_evaporation (cm d-1, times 10)",
        "yesterday's ES: SPAM RATE after SOIL RATE (Inorganic_N/OXLAYER.for:217, 258; SPAM/SPAM.for:364)",
    ),
    "rain": ("forcing: soil.rain", "the day's weather (WEATHR RATE before LAND)"),
    "srad": ("forcing: spam.weather.srad", "the day's weather"),
    "tmax": ("forcing: spam.weather.tmax", "the day's weather"),
    "tmin": ("forcing: spam.weather.tmin", "the day's weather"),
    "yrdoy": ("forcing: n_soil.yrdoy", "the day"),
    "bd": ("forcing: n_soil.bd", "SOILPROP after yesterday's SOILDYN INTEGR (SOILDYN.for:1340-1368)"),
    "dlayr": ("forcing: soil.soil.dlayr", "SOILPROP after yesterday's SOILDYN INTEGR"),
    "ll": ("forcing: soil.soil.ll", "SOILPROP after yesterday's SOILDYN INTEGR"),
    "dul": ("forcing: soil.soil.dul", "SOILPROP after yesterday's SOILDYN INTEGR"),
    "sat": ("forcing: soil.soil.sat", "SOILPROP after yesterday's SOILDYN INTEGR"),
    "kg2ppm_integr": (
        "forcing: n_soil.kg2ppm_integr",
        "SOILPROP at today's SOILDYN INTEGR exit (Soil/SoilUtilities/SOILDYN.for:1368)",
    ),
    "additions": ("forcing: n_soil.additions", "the day's Fert_Place (Management/Fert_Place.for)"),
}  # fmt: skip


def solutes_forcing_reads(slot: str) -> tuple[str, ...]:
    """The state paths :func:`solutes_day_forcing` reads for crop slot ``slot`` (global paths)."""
    paths: list[str] = []
    for src, _ in SOLUTES_FORCING_SOURCES.values():
        if src.startswith("state: "):
            for part in src.split(": ", 1)[1].split(" (", 1)[0].split(" + "):
                paths.append(part.strip().format(slot=slot))
    return tuple(dict.fromkeys(paths))


def solutes_day_forcing(state: Any, forcing_t: Any, *, slot: str, phase: str = "rate") -> SolutesForcing:
    """The day's :class:`~agrijax.processes.solutes.state.SolutesForcing` of ``solutes.rate`` and
    ``solutes.integr`` from the global ``state`` (:func:`solutes_forcing_reads`) and the day's
    ``forcing_t`` (:data:`SOLUTES_FORCING_SOURCES`): today's ``WATBAL`` RATE fluxes and snow,
    yesterday's soil evaporation ``ES`` (``10 PD1``: PD1 holds ``ES / 10`` [cm d-1]; the round trip
    to ``SPAM``'s own mm value is within one float64 ulp, measured on the nitrogen-on set, and
    ``SPAM``'s store is not a port), the day's weather, the labelled ``SOILPROP`` replay and the day's
    fertiliser additions. The start-of-day ``SW`` (P7), yesterday's ``ST`` (PC3) and ``XHLAI`` (P6
    ``lai``), today's ``MSALB`` (PD2) are not in the view: ``soilni_rate`` reads them through its ports
    (bound by :func:`agrijax.models.day_dssat486_n.solutes_entries`), and ``KG2PPM`` of the phase
    ``soil`` is ``solutes``' own carried state. ``phase="integr"``: the view of ``solutes.integr``,
    which reads only ``kg2ppm_integr`` (:data:`agrijax.processes.solutes.integrate.INTEGR_FORCING`): the
    fields of the state are not read and are 0. ``slot``: the crop slot of the day (no read of the
    view depends on it).

    Source: DSSAT-CSM v4.8.6.0 Soil/SOIL.for:127-167 (SoilNi's inputs), Soil/Inorganic_N/SOILNI.for,
    OXLAYER.for:217, 258, SPAM/SPAM.for:364, Soil/SoilUtilities/SOILDYN.for:1340-1368, BSD-3.
    """
    soil = _day_soil(forcing_t)
    n = forcing_t["n_soil"]
    w = forcing_t["spam"]["weather"]
    if phase == "integr":
        lz, sz = jnp.zeros_like(n.bd), jnp.zeros_like(w.srad)
        computed = dict(drn=lz, upflow=lz, snow=sz, es=sz)
    else:
        flux = get_path(state, "soil_water.flux")
        computed = dict(
            drn=flux.drn,
            upflow=flux.upflow + _esr_upflow(get_path(state, "iface.evaporation.soil_evaporation_layers")),
            snow=get_path(state, "soil_water.snow"),
            es=cm_to_mm(get_path(state, "iface.evaporation.soil_evaporation")),
        )
    return SolutesForcing(
        **computed,
        rain=forcing_t["soil"].rain,
        bd=n.bd,
        dlayr=soil.dlayr,
        ll=soil.ll,
        dul=soil.dul,
        sat=soil.sat,
        kg2ppm_integr=n.kg2ppm_integr,
        yrdoy=n.yrdoy,
        srad=w.srad,
        tmax=w.tmax,
        tmin=w.tmin,
        additions=n.additions,
    )


def _esr_upflow(es_lyr: Any) -> Array:
    """``UPFLOW`` of ``ESR_SoilEvap`` [cm d-1] from its layer evaporation ``ES_LYR`` [cm d-1]: the flux
    through the top of each layer, summed from the bottom (0 where the day's soil evaporation leaves
    layer 1 only, ``MESEV = R``).

    Source: DSSAT-CSM v4.8.6.0 SPAM/ESR_SoilEvap.for:175-179 (UPFLOW(L) = UPFLOW(L+1) + ES_LYR(L) / 10),
    BSD-3.
    """
    e = jnp.asarray(es_lyr)
    return jnp.flip(jnp.cumsum(jnp.flip(e, axis=-1), axis=-1), axis=-1)


def soil_om_day_forcing(forcing_t: Any) -> SoilOmForcing:
    """The day's :class:`~agrijax.processes.soil_om.state.SoilOmForcing` of ``soil_om.rate`` and
    ``soil_om.integr``: ``DLAYR``, ``DS``, ``LL``, ``DUL``, ``SAT`` of the labelled ``SOILPROP`` replay
    of the soil forcing (phase ``soil``) and the day's organic-matter application (``n_soil``).

    Source: DSSAT-CSM v4.8.6.0 Soil/CERES_OrganicMatter/SoilOrg.for:314-756 (SOILPROP of the day),
    Soil/SoilUtilities/SOILDYN.for:1340-1368, BSD-3.
    """
    soil = _day_soil(forcing_t)
    return SoilOmForcing(
        dlayr=soil.dlayr,
        ds=soil.ds,
        ll=soil.ll,
        dul=soil.dul,
        sat=soil.sat,
        additions=forcing_t["n_soil"].om_additions,
    )


def stemp_day_forcing(forcing_t: Any) -> SoilTempWeather:
    """The day's :class:`~agrijax.processes.soil_heat.stemp.SoilTempWeather` of ``soil_heat.stemp``: the
    day of year, ``SRAD`` and ``TMAX`` of the weather, ``TAVG`` of ``HMET`` (the 24-hour mean ``TGROAV``
    of P16, ``forcing["hourly"]``; ``METMP = D``) and the day's ``SOILPROP`` (``DS``, ``DLAYR``, ``LL``,
    ``DUL`` of the soil forcing's replay, ``BD`` of ``n_soil``), which ``STEMP`` RATE reads every call.

    Source: DSSAT-CSM v4.8.6.0 SPAM/STEMP.for:210-240 (SOILPROP BD, DUL, LL, DLAYR at :213-220),
    SPAM/SPAM.for:248-261, Weather/HMET.for:107-118 (TAVG), InputModule/IPSIM.for:701 (METMP = D), BSD-3.
    """
    soil = _day_soil(forcing_t)
    w = forcing_t["spam"]["weather"]
    n = forcing_t["n_soil"]
    return SoilTempWeather(
        doy=n.doy,
        srad=w.srad,
        tmax=w.tmax,
        tavg=forcing_t["hourly"].tgroav,
        soil=SoilTempDaySoil(ds=soil.ds, dlayr=soil.dlayr, bd=n.bd, ll=soil.ll, dul=soil.dul),
    )


def stemp_seasinit_weather(
    *,
    start_doy: int,
    next_doy: int,
    xlat: float,
    tmax: Any,
    tmin: Any,
    srad: Any,
    par: Any,
    tdew: Any,
    windsp: Any,
    refht: float | None = None,
    windht: float | None = None,
    rhum: Any = None,
    dew_source: Any = None,
    dtype: Any = None,
) -> SoilTempWeather:
    """Host side: the day ``STEMP`` SEASINIT reads, by the ``HMET`` SEASINIT convention of
    ``WEATHR``: SEASINIT (``Weather/weathr.for:147-303``) reads the weather of the simulation start
    day (``start_doy``: ``TMAX``, ``TMIN``, ``SRAD``, ``PAR``, ``TDEW``, ``WINDSP`` of that day) but
    calls ``DAYLEN`` (``:250``), ``SOLAR`` (``:268``) and ``HMET`` (``:303``) with the day length,
    declination, sunrise and sunset of the first simulated day (``next_doy``; measured on the HMET
    dumps of the instrumented reference runs), so ``TAVG`` is the 24-hour mean of ``HMET`` on the start
    day's temperatures with the next day's ``DAYL``, ``DEC``, ``SNUP``, ``SNDN``. ``STEMP`` SEASINIT
    reads ``CONTROL % YRDOY``, the first simulated day (``doy = next_doy``), and the start day's
    ``SRAD`` and ``TMAX``. ``xlat`` is the weather file's latitude (``HDAY`` of ``STEMP``); the wind
    heights are the file's (``None``: the ``IPWTH`` defaults). The ``TAV`` / ``TAMP`` of the file's header
    go to ``SoilTempParams`` through :func:`agrijax.forcing.dssat_hourly.tav_tamp_defaults` (20 / 5 degC
    for a missing value or one <= 0, ``Weather/IPWTH_alt.for:460-475``; re-exported here as
    :func:`stemp_tav_tamp`).

    Source: DSSAT-CSM v4.8.6.0 Weather/weathr.for:147-303 (SEASINIT: DAYLEN :250, SOLAR :268, HMET
    :303), Weather/HMET.for:39-130, SPAM/STEMP.for:139-200, SPAM/SPAM.for:180-182, BSD-3.
    """
    sun = daylength486([next_doy], xlat)
    geom = hourly_geometry([start_doy], xlat, refht, windht, sun=sun)
    day = lambda x: jnp.reshape(jnp.asarray(x, dtype), (1,))  # noqa: E731
    hourly = dssat_hourly_weather(
        geom,
        day(tmax),
        day(tmin),
        day(srad),
        day(par),
        day(tdew),
        day(windsp),
        rhum=None if rhum is None else day(rhum),
        dew_source=None if dew_source is None else jnp.reshape(jnp.asarray(dew_source), (1,)),
    )
    t = day(tmax).dtype
    return SoilTempWeather(
        doy=jnp.asarray(next_doy, t),
        srad=jnp.asarray(srad, t),
        tmax=jnp.asarray(tmax, t),
        tavg=hourly.tgroav[0],
    )


#: ``TAV`` / ``TAMP`` of a weather file header as ``IPWTH`` hands them to ``STEMP``
#: (:func:`agrijax.forcing.dssat_hourly.tav_tamp_defaults`)
stemp_tav_tamp = tav_tamp_defaults
