"""The DSSAT-CSM v4.8.6.0 day with nitrogen on: the maize day of :mod:`agrijax.models.day_dssat486` with
CERES-Maize plant nitrogen and the soil mineral nitrogen of the soil module.

The day of ``dscsm048`` for the maize treatments with ``ISWNIT = Y``, in the order of
``CSM_Main/LAND.for`` (:data:`agrijax.iface.contract.dssat_day_n.N_DAY_TABLE`): the RATE calls of SOIL,
SPAM and PLANT, then the INTEGR calls of SOIL (``Soil/SOIL.for``: ``SOILDYN`` :127, ``WATBAL``,
``SoilOrg`` :155, ``SoilNi`` :164), SPAM and PLANT. So the whole soil nitrogen INTEGR is done before
the crop's first nitrogen call and the crop reads the day's soil nitrogen. Every row of the maize day
runs its own process, imported unchanged from :mod:`agrijax.models.day_dssat486`, except the
CERES-Maize rows, which are the crop module of the nitrogen day
(:mod:`agrijax.processes.crop.ceres_maize.n_model`: the maize entries bound to the crop state with the
nitrogen ports, and the plant nitrogen entries in the ``MZ_GROSUB`` order around them):

==========================================  ==============================================  =============
entry                                       process                                         ports out
==========================================  ==============================================  =============
(the maize day's weather, SOIL and SPAM)    the maize day's (:func:`day_processes`)         as the maize day
``water_supply.<s>.rootwu``                 ROOTWU on the day's ``SOILPROP``                P1 trwup
``soil_water.integrate``                    tipping bucket INTEGR                           P7
``solutes.forcing_replay``                  ``solutes/forcing_replay@none:replay``          P19, PN7
``crops.<s>.layers_in``                     as the maize day                                P1 sw, P9
``crops.<s>.phenology``, ``.stress``        CERES-Maize (``MZ_PHENOL``, water stress)       --
``crops.<s>.n_remap_in``                    :func:`n_remap_in_entry` (identity)             P20
``crops.<s>.n_conc``                        morning tissue nitrogen                         PN4
``n_supply.<s>.ceres_maize_nfacto``         ``MZ_NFACTO``, ``NPOOL``                        P10, PN6
``crops.<s>.growth``                        growth with the factors of P10                  --
``crops.<s>.n_tissue``                      grain nitrogen                                  --
``crops.<s>.n_uptake``                      ``MZ_NUPTAK``                                   P21, P18
``crops.<s>.n_floor``                       ``STOVN = MAX(0, STOVN)``                       --
``crops.<s>.roots``                         ``MZ_ROOTGR`` with ``RNFAC``                    --
``crops.<s>.publish``                       CERES-Maize outputs                             P2
``crops.<s>.publish_n_uptake``              :func:`publish_n_uptake_entry` (identity)       P22
``crops.<s>.canopy``, ``ledger.close``      as the maize day                                P6, P11
==========================================  ==============================================  =============

**What is a replay (labelled).** In this form of the day (the first of the nitrogen day) the soil
mineral nitrogen is a replay of the nitrogen-on reference run (``solutes.forcing_replay``: ``SNO3``,
``SNH4`` [kg N ha-1], ``NO3``, ``NH4`` [ppm] and ``KG2PPM`` after the day's ``SoilNi`` INTEGR, forcing
``soil_n``, :class:`~agrijax.processes.solutes.replay.SoilNReplayForcing`), until the soil nitrogen
module (``solutes``) replaces it; there is no ``SoilOrg`` and no ``SoilNi`` RATE in it, so the root
senescence (P18) and the uptake on the soil layers (P22) are written and read by no entry. The
labelled replays of the maize day stay (residue record, ``SOILDYN`` soil properties in the soil
forcing, ``TAVG``); with nitrogen on the soil properties of the soil forcing are those of the
nitrogen-on reference run (``SOILDYN`` changes them with the organic matter that nitrogen drives),
while the crop reads the static soil, as in the maize day.

**Nitrogen off.** ``day_dssat486_n(slot, nitrogen=False)`` and ``n_day_processes(...,
nitrogen=False)`` are the maize day itself (its :class:`~agrijax.core.day.Day`, its processes); no
switch of DSSAT's ``ISWNIT`` is ported into the nitrogen entries: DSSAT's nitrogen-off path is what
the faithful maize day computes (``tests/integration/test_n_replay_crosscheck.py``).

**One crop.** The day runs one crop in its slot (``n_crop = 1``): two crops sharing the soil nitrogen
of one profile are not specified (:func:`n_initial_state` refuses another count).

Global state, beyond the maize day's (paths from the contract)::

    crops.<s>              CeresMaizeNState (the maize state and the tissue nitrogen leaf n)
    n_supply.<s>           CeresNfactoState (ports only)      solutes   SoilNReplayState (ports only)
    iface.soil_n           SoilMineralN P19                   iface.soil_n_conc   SoilNConc PN7
    iface.crop_soil_n.<s>  CropSoilNIn P20                    iface.n_uptake.<s>  CropNUptake P21
    iface.root_n_uptake.<s> NodeNUptake P22                   iface.crop_residue.<s> CropResidueOut P18
    iface.crop_tissue_n.<s> CropTissueN PN4                   iface.crop_nfac.<s> CropNFactor PN6
    iface.crop_n.<s>       CropNIn P10

Global params (:func:`n_day_params`): those of the maize day with ``crop`` a
:class:`~agrijax.processes.crop.ceres_maize.n_state.CeresMaizeNParams`, and ``n_supply`` (the
``MZ_NFACTO`` literals, :class:`~agrijax.processes.n_supply.ceres_maize_nfacto.CeresNfactoParams`).
Global forcing: the maize day's and ``soil_n``.

Source: DSSAT-CSM v4.8.6.0 CSM_Main/LAND.for (RATE lines 288-352, INTEGR 355-410), Soil/SOIL.for:127-167,
Plant/CERES-Maize/MZ_CERES.for:638, 661, 740, Plant/CERES-Maize/MZ_GROSUB.for, BSD-3.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jax.numpy as jnp

from agrijax.core.day import Day, Phase
from agrijax.core.ports import bind, detach
from agrijax.core.process import Process, process
from agrijax.core.state import get_path, set_path
from agrijax.iface.contract.dssat_day_n import (
    N_DAY_REF,
    N_DAY_SOIL_REF,
    N_SLOT,
    SOIL_N_FORMS,
    n_allowed_lags,
    n_day_entries,
)
from agrijax.iface.crop import CropNUptake
from agrijax.iface.soil import NodeNUptake, SoilMineralN
from agrijax.models.day_dssat486 import (
    CROP_ENTRIES,
    DssatSite,
    SoilEvaporation,
    day_dssat486,
    day_outputs,
    day_params,
    day_processes,
    initial_state,
)
from agrijax.models.day_dssat486_n_adapters import (
    NRemapInState,
    NSoilSeasinit,
    PublishNUptakeState,
    n_remap_in,
    publish_n_uptake,
    rootwu_day_soil,
    soil_om_day_forcing,
    solutes_day_forcing,
    solutes_forcing_reads,
    stemp_day_forcing,
)
from agrijax.processes.crop.ceres_maize import CeresMaizeParams
from agrijax.processes.crop.ceres_maize.n_coefficients import CeresNCoefficients
from agrijax.processes.crop.ceres_maize.n_model import n_crop_entries
from agrijax.processes.crop.ceres_maize.n_state import N_PORTS as CROP_N_PORTS
from agrijax.processes.crop.ceres_maize.n_state import CeresMaizeNParams, CeresMaizeNState
from agrijax.processes.crop.ceres_maize.n_tissue import n_readouts
from agrijax.processes.n_supply.ceres_maize_nfacto import (
    CeresNfactoParams,
    CeresNfactoState,
    ceres_maize_nfacto,
)
from agrijax.processes.soil_heat.stemp import SoilTempParams, stemp_dssat486, stemp_initial
from agrijax.processes.soil_om.init import soil_om_initial
from agrijax.processes.soil_om.integrate import soilorg_integr
from agrijax.processes.soil_om.model import soilorg_rate
from agrijax.processes.soil_om.state import SoilOmParams
from agrijax.processes.soil_water.bucket import BucketState
from agrijax.processes.soil_water.bucket_evap import SoilEvapState
from agrijax.processes.solutes.init import solutes_initial
from agrijax.processes.solutes.integrate import soilni_integr
from agrijax.processes.solutes.model import soilni_rate
from agrijax.processes.solutes.replay import SoilNReplayState, soil_n_replay
from agrijax.processes.solutes.state import SolutesParams
from agrijax.processes.water_supply import RootwuState

__all__ = [
    "N_SLOT",
    "SOIL_N_PORTS",
    "day_dssat486_n",
    "n_day_outputs",
    "n_day_params",
    "n_day_processes",
    "n_initial_state",
    "n_remap_in_entry",
    "publish_n_uptake_entry",
    "rootwu_day_soil_entry",
    "soil_heat_stemp_entry",
    "soil_om_entries",
    "solutes_entries",
]

#: the output ports of the soil nitrogen replay and their global paths (P19, PN7)
SOIL_N_PORTS: dict[str, str] = {"soil_n_out": "iface.soil_n", "soil_n_conc_out": "iface.soil_n_conc"}

_SOIL_N = "iface.soil_n"


def _p(slot: str) -> dict[str, str]:
    """Global paths of the per-crop nitrogen ports of ``slot``."""
    return {
        "crop_soil_n": f"iface.crop_soil_n.{slot}",
        "n_uptake": f"iface.n_uptake.{slot}",
        "root_n_uptake": f"iface.root_n_uptake.{slot}",
        "crop_n": f"iface.crop_n.{slot}",
        "crop": f"crops.{slot}",
        "n_supply": f"n_supply.{slot}",
    }


def _soil_n(soil_n: str) -> str:
    if soil_n not in SOIL_N_FORMS:
        raise ValueError(f"soil_n={soil_n!r}: one of {SOIL_N_FORMS}")
    return soil_n


def day_dssat486_n(slot: str = N_SLOT, *, nitrogen: bool = True, soil_n: str = "computed") -> Day:
    """The nitrogen day for crop ``slot`` with its allowed lags and the contract's port owners and
    declared phased writes (``contract_slot``). ``soil_n`` picks the table (the same default as the
    other functions of the day, which must agree with it): ``"replay"`` the first form
    (:data:`~agrijax.iface.contract.dssat_day_n.N_DAY_TABLE`, the contract ``dssat-4.8.6.0+ceres_n``:
    the soil mineral nitrogen replayed), ``"computed"`` the second
    (:data:`~agrijax.iface.contract.dssat_day_n.N_DAY_SOIL_TABLE`, ``dssat-4.8.6.0+ceres_n_soil``: the
    soil organic matter, the inorganic soil nitrogen and the soil temperature computed). With
    ``nitrogen=False`` the maize day itself (:func:`~agrijax.models.day_dssat486.day_dssat486`), for
    either ``soil_n``."""
    _soil_n(soil_n)
    if not nitrogen:
        return day_dssat486(slot)
    return Day(
        ref=N_DAY_REF if soil_n == "replay" else N_DAY_SOIL_REF,
        phases=tuple(Phase(ph, entries) for ph, entries in n_day_entries(slot, soil_n=soil_n)),
        lags=n_allowed_lags(slot, soil_n=soil_n),
        contract_slot=slot,
    )


# ------------------------------------------------------------------------ adapters
def n_remap_in_entry(slot: str = N_SLOT) -> Process:
    """``crops.<slot>.n_remap_in``: :func:`~agrijax.models.day_dssat486_n_adapters.n_remap_in` on the
    global state (P19 ``iface.soil_n`` -> P20 ``iface.crop_soil_n.<slot>``, the identity of equal
    grids)."""
    target = _p(slot)["crop_soil_n"]

    def _n_remap_in(state: Any, params: Any, forcing_t: Any) -> Any:
        """The crop's soil mineral nitrogen on its layers from the soil's (identity map).

        Source: DSSAT-CSM v4.8.6.0 CSM_Main/LAND.for:386 (PLANT receives SOIL's NO3, NH4), BSD-3.
        """
        view = NRemapInState(soil_n=get_path(state, _SOIL_N), soil_n_out=get_path(state, target))
        return set_path(state, target, n_remap_in(view, params, forcing_t).soil_n_out)

    return process(
        _n_remap_in,
        reads=(_SOIL_N,),
        writes=(target,),
        name=f"crops.{slot}.n_remap_in",
        register=False,
        source="DSSAT-CSM v4.8.6.0 CSM_Main/LAND.for (PLANT receives SOIL's NO3, NH4 on its layers)",
    )


def publish_n_uptake_entry(slot: str = N_SLOT) -> Process:
    """``crops.<slot>.publish_n_uptake``:
    :func:`~agrijax.models.day_dssat486_n_adapters.publish_n_uptake` on the global state (P21
    ``iface.n_uptake.<slot>`` -> P22 ``iface.root_n_uptake.<slot>``, the identity of equal grids)."""
    p = _p(slot)
    source, target = p["n_uptake"], p["root_n_uptake"]

    def _publish_n_uptake(state: Any, params: Any, forcing_t: Any) -> Any:
        """The day's uptake of the crop on the soil's layers (identity map), for SoilNi the next day.

        Source: DSSAT-CSM v4.8.6.0 CSM_Main/LAND.for:386 (PLANT outputs UNO3, UNH4),
        Soil/Inorganic_N/SOILNI.for:351-352, BSD-3.
        """
        view = PublishNUptakeState(n_uptake=get_path(state, source), root_n_out=get_path(state, target))
        return set_path(state, target, publish_n_uptake(view, params, forcing_t).root_n_out)

    return process(
        _publish_n_uptake,
        reads=(source,),
        writes=(target,),
        name=f"crops.{slot}.publish_n_uptake",
        register=False,
        source="DSSAT-CSM v4.8.6.0 CSM_Main/LAND.for (PLANT outputs UNO3, UNH4 on the soil layers)",
    )


# ------------------------------------------------------------------------ ROOTWU on the day's soil
def rootwu_day_soil_entry(slot: str = N_SLOT) -> Process:
    """``water_supply.<slot>.rootwu`` reading the day's ``SOILPROP``:
    :data:`~agrijax.models.day_dssat486_n_adapters.rootwu_day_soil` bound as the maize day binds its
    ROOTWU (own ``water_supply.<slot>``, ports P1 and the root record, params ``rootwu``) and with the
    soil forcing (``forcing["soil"]``): the soil layers ``DLAYR``, ``LL``, ``SAT`` of the ``SOILDYN``
    replay when the day carries one, else the static params (``rootwu_supply`` bit for bit); the maize
    day's entry binds the same kernel (row D7).

    ``SPAM`` passes ``ROOTWU`` the ``SOILPROP`` of the previous day's ``SOILDYN`` INTEGR, which moves
    with the soil organic matter; with nitrogen on the organic matter moves in every nitrogen-on maize
    treatment of the acceptance set, and on the days a rooted layer is held at its lower limit the
    uptake ``(SW - LL)`` is of the order of that change (a few 1e-6 cm3 cm-3 of ``LL``), so the static
    ``LL`` changes ``TRWUP`` by up to 15 % on such days (measured: FLSC8101
    t02, 1981172). The crop itself still reads the static soil, as in the maize day (a labelled
    deviation, :data:`~agrijax.iface.contract.dssat_day_n.N_CROP_STATIC_SOIL`).

    Source: DSSAT-CSM v4.8.6.0 SPAM/SPAM.for:106-111, 281-283, Soil/SoilUtilities/SOILDYN.for:1361,
    1405, BSD-3.
    """
    return bind(
        rootwu_day_soil,
        own=f"water_supply.{slot}",
        ports={"root": f"iface.root.{slot}", "water": f"iface.crop_water.{slot}"},
        params="rootwu",
        forcing="soil",
        name=f"water_supply.{slot}.rootwu",
    )


# ------------------------------------------------------------------------ the soil modules (computed soil N)
#: the global paths of the soil modules' ports (``{slot}`` form): P7, PC3, P6, PD2, PN5, P22, P19, PN7
#: of ``solutes``
SOLUTES_PORTS: dict[str, str] = {
    "sw": "soil_water.theta",
    "soil_temp": "iface.soil_temp_dssat",
    "canopy": "iface.canopy.{slot}",
    "albedo": "iface.soil_albedo",
    "som_flux": "iface.som_n_flux",
    "uptake": "iface.root_n_uptake.{slot}",
    "soil_n": "iface.soil_n",
    "soil_n_conc": "iface.soil_n_conc",
}
#: P7, PC3, PN7, P18, PN5 of ``soil_om``
SOIL_OM_PORTS: dict[str, str] = {
    "sw": "soil_water.theta",
    "soil_temp": "iface.soil_temp_dssat",
    "soil_n_conc": "iface.soil_n_conc",
    "residue": "iface.crop_residue.{slot}",
    "som_flux": "iface.som_n_flux",
}
#: P7, PD2, PC3 of ``soil_heat``
SOIL_HEAT_PORTS: dict[str, str] = {
    "sw": "soil_water.theta",
    "albedo": "iface.soil_albedo",
    "soil_temp": "iface.soil_temp_dssat",
}
_PC3 = "iface.soil_temp_dssat"
_PN5 = "iface.som_n_flux"


def _ports(table: Mapping[str, str], slot: str) -> dict[str, str]:
    return {k: v.format(slot=slot) for k, v in table.items()}


def _forcing_view(
    inner: Process, *, key: str, build: Any, state_reads: tuple[str, ...], name: str, what: str
) -> Process:
    """``inner`` (a bound process reading the forcing ``key``) with that forcing built for the day by
    ``build(state, forcing_t)`` from its ``state_reads`` and the day's forcing: every entry of a day
    gets the same ``forcing_t`` (``core/model.py``), so the module's forcing record is a view of the
    day's state and forcing formed in the entry itself. Reads: ``inner``'s and ``state_reads``;
    writes: ``inner``'s (copied back one by one, as :func:`~agrijax.core.ports.bind` scatters them).
    ``what`` names the reference call for the source line."""

    def _view(state: Any, params: Any, forcing_t: Any) -> Any:
        """The module's process on its forcing record of the day (built from the declared state reads
        and the day's forcing).

        Source: DSSAT-CSM v4.8.6.0 Soil/SOIL.for:127-167, SPAM/SPAM.for:248-261 (the inputs each soil
        routine receives in the day), BSD-3.
        """
        new = inner(state, params, {**forcing_t, key: build(state, forcing_t)})
        out = state
        for w in inner.writes:  # static loop over the declared writes: the bound process's only
            out = set_path(out, w, get_path(new, w))
        return out

    return process(
        _view,
        reads=tuple(dict.fromkeys((*inner.reads, *state_reads))),
        writes=inner.writes,
        name=name,
        register=False,
        source=f"{inner.source} on its forcing view of the day ({what})",
    )


def solutes_entries(slot: str = N_SLOT) -> dict[str, Process]:
    """``solutes.rate`` and ``solutes.integr`` of the second form: ``SoilNi`` RATE
    (:func:`~agrijax.processes.solutes.model.soilni_rate`, with ``OXLAYER``) and INTEGR
    (:func:`~agrijax.processes.solutes.integrate.soilni_integr`) bound at ``solutes`` (ports
    :data:`SOLUTES_PORTS`, params ``solutes``: RATE reads the start-of-day ``SW`` of P7, yesterday's
    ``ST`` of PC3, the canopy's ``lai`` of P6 (yesterday's ``XHLAI``) and today's ``MSALB`` of PD2
    through them, and ``KG2PPM`` from ``solutes``' own carried state), each on the
    :class:`~agrijax.processes.solutes.state.SolutesForcing` that
    :func:`~agrijax.models.day_dssat486_n_adapters.solutes_day_forcing` builds from the day's state and
    forcing (RATE: its state reads :func:`~agrijax.models.day_dssat486_n_adapters.solutes_forcing_reads`;
    INTEGR reads only ``kg2ppm_integr`` of the forcing, so its view reads no state)."""
    ports = _ports(SOLUTES_PORTS, slot)
    rate = bind(
        soilni_rate, own="solutes", ports=ports, params="solutes", forcing="solutes", name="solutes.rate"
    )
    integr = bind(
        soilni_integr, own="solutes", ports=ports, params="solutes", forcing="solutes", name="solutes.integr"
    )
    return {
        "solutes.rate": _forcing_view(
            rate,
            key="solutes",
            build=lambda s, f: solutes_day_forcing(s, f, slot=slot),
            state_reads=solutes_forcing_reads(slot),
            name="solutes.rate",
            what="SoilNi RATE, Soil/SOIL.for:164",
        ),
        "solutes.integr": _forcing_view(
            integr,
            key="solutes",
            build=lambda s, f: solutes_day_forcing(s, f, slot=slot, phase="integr"),
            state_reads=(),
            name="solutes.integr",
            what="SoilNi INTEGR, Soil/SOIL.for:164",
        ),
    }


def soil_om_entries(slot: str = N_SLOT) -> dict[str, Process]:
    """``soil_om.rate`` and ``soil_om.integr`` of the second form: ``SoilOrg`` RATE
    (:func:`~agrijax.processes.soil_om.model.soilorg_rate`) and INTEGR
    (:func:`~agrijax.processes.soil_om.integrate.soilorg_integr`) bound at ``soil_om`` (ports
    :data:`SOIL_OM_PORTS`, params ``soil_om``); RATE on the
    :class:`~agrijax.processes.soil_om.state.SoilOmForcing` of
    :func:`~agrijax.models.day_dssat486_n_adapters.soil_om_day_forcing` (the labelled ``SOILPROP``
    replay and the day's organic-matter application; INTEGR reads no forcing)."""
    ports = _ports(SOIL_OM_PORTS, slot)
    rate = bind(
        soilorg_rate, own="soil_om", ports=ports, params="soil_om", forcing="soil_om", name="soil_om.rate"
    )
    return {
        "soil_om.rate": _forcing_view(
            rate,
            key="soil_om",
            build=lambda s, f: soil_om_day_forcing(f),
            state_reads=(),
            name="soil_om.rate",
            what="SoilOrg RATE, Soil/SOIL.for:155",
        ),
        "soil_om.integr": bind(
            soilorg_integr, own="soil_om", ports=ports, params="soil_om", name="soil_om.integr"
        ),
    }


def soil_heat_stemp_entry() -> Process:
    """``soil_heat.stemp`` of the second form: ``STEMP`` RATE
    (:func:`~agrijax.processes.soil_heat.stemp.stemp_dssat486`) bound at ``soil_heat`` (ports
    :data:`SOIL_HEAT_PORTS`, params ``soil_heat``) on the
    :class:`~agrijax.processes.soil_heat.stemp.SoilTempWeather` of
    :func:`~agrijax.models.day_dssat486_n_adapters.stemp_day_forcing` (``TAVG`` of ``HMET``, the day's
    ``SOILPROP`` from the labelled replay: ``STEMP`` reads ``BD``, ``DUL``, ``LL``, ``DLAYR`` of the day,
    ``SPAM/STEMP.for:213-220``)."""
    inner = bind(
        stemp_dssat486, own="soil_heat", ports=SOIL_HEAT_PORTS, params="soil_heat", forcing="soil_heat",
        name="soil_heat.stemp",
    )  # fmt: skip
    return _forcing_view(
        inner,
        key="soil_heat",
        build=lambda s, f: stemp_day_forcing(f),
        state_reads=(),
        name="soil_heat.stemp",
        what="STEMP, SPAM/SPAM.for:248-261",
    )


# ------------------------------------------------------------------------ assembly
def n_day_processes(
    slot: str = N_SLOT,
    *,
    mesev: str | None = None,
    soil_evaporation: str | Process | SoilEvaporation | None = None,
    nitrogen: bool = True,
    soil_n: str = "computed",
    replace: Mapping[str, Process] | None = None,
) -> dict[str, Process]:
    """``{entry: process}`` of the nitrogen day for crop ``slot`` (feed to
    ``day_dssat486_n(slot, soil_n=soil_n).compile``): the maize day's weather, SOIL, SPAM, ``layers_in``,
    canopy and ledger entries (:func:`~agrijax.models.day_dssat486.day_processes`, with its ``mesev`` /
    ``soil_evaporation`` choice), the two adapters and the crop module of
    :func:`~agrijax.processes.crop.ceres_maize.n_model.n_crop_entries` (crop params ``crop``, forcing
    ``crop``; the P10 producer's params ``n_supply``), and with ``soil_n="replay"`` the soil nitrogen
    replay (forcing ``soil_n``), with ``soil_n="computed"`` the soil modules (:func:`soil_om_entries`,
    :func:`solutes_entries`, :func:`soil_heat_stemp_entry`; params ``soil_om``, ``solutes``,
    ``soil_heat``, forcing ``n_soil`` and ``hourly``). ``replace`` swaps entries as in the maize day.
    With ``nitrogen=False`` the maize day's processes."""
    _soil_n(soil_n)
    if not nitrogen:
        return day_processes(slot, mesev=mesev, soil_evaporation=soil_evaporation, replace=replace)
    base = day_processes(slot, mesev=mesev, soil_evaporation=soil_evaporation)
    maize_crop = {f"crops.{slot}.{n}" for n in CROP_ENTRIES}
    procs = {k: v for k, v in base.items() if k not in maize_crop}
    rootwu = f"water_supply.{slot}.rootwu"
    procs[rootwu] = rootwu_day_soil_entry(slot)
    if soil_n == "replay":
        procs["solutes.forcing_replay"] = bind(
            soil_n_replay, own="solutes", ports=SOIL_N_PORTS, forcing="soil_n", name="solutes.forcing_replay"
        )
    else:
        procs.update(soil_om_entries(slot))
        procs.update(solutes_entries(slot))
        procs["soil_heat.stemp"] = soil_heat_stemp_entry()
    procs[f"crops.{slot}.n_remap_in"] = n_remap_in_entry(slot)
    procs[f"crops.{slot}.publish_n_uptake"] = publish_n_uptake_entry(slot)
    procs.update(
        n_crop_entries(ceres_maize_nfacto, slot, params="crop", forcing="crop", nfacto_params="n_supply")
    )
    for k, v in (replace or {}).items():
        if k not in procs:
            raise KeyError(f"no entry {k!r} in the DSSAT nitrogen day")
        procs[k] = v
    return procs


def n_day_params(
    site: DssatSite,
    crop: CeresMaizeParams,
    *,
    ksevap: Any,
    ktrans: Any,
    soil_values: str = "real4",
    rootwu: Any = None,
    soil_evaporation: str | Process | SoilEvaporation | None = None,
    c4: bool = True,
    n_coefficients: CeresNCoefficients | None = None,
    nfacto: CeresNfactoParams | None = None,
    solutes: SolutesParams | None = None,
    soil_om: SoilOmParams | None = None,
    soil_heat: SoilTempParams | None = None,
) -> dict[str, Any]:
    """The global params of the nitrogen day for one run: the maize day's
    (:func:`~agrijax.models.day_dssat486.day_params`, same arguments) with the crop's nitrogen
    coefficients (``crop`` as :class:`CeresMaizeNParams`, ``n_coefficients``: ``None`` the DSSAT-CSM
    v4.8.6.0 values; a ``CeresMaizeNParams`` keeps its own) and the P10 producer's params ``n_supply``
    (``nfacto``, default the DSSAT values). The second form (``soil_n="computed"``) needs the soil
    modules' params too: ``solutes`` (the season's ``SoilNInitial``), ``soil_om`` (``SoilOmInitial``)
    and ``soil_heat`` (``STEMP``'s site and static soil); give all three or none."""
    soil = {"solutes": solutes, "soil_om": soil_om, "soil_heat": soil_heat}
    given = [k for k, v in soil.items() if v is not None]
    if given and len(given) != len(soil):
        raise ValueError(
            f"give the soil modules' params solutes, soil_om and soil_heat together (got {given})"
        )
    if not isinstance(crop, CeresMaizeNParams):
        crop = CeresMaizeNParams.of(crop, n_coefficients)
    out = day_params(
        site,
        crop,
        ksevap=ksevap,
        ktrans=ktrans,
        soil_values=soil_values,
        rootwu=rootwu,
        soil_evaporation=soil_evaporation,
        c4=c4,
    )
    out["n_supply"] = CeresNfactoParams() if nfacto is None else nfacto
    if given:
        out.update(soil)
    return out


def _insert(tree: dict[str, Any], path: str, value: Any) -> dict[str, Any]:
    """``tree`` (nested dicts) with ``value`` added at the new ``path`` (copied along the path)."""
    head, _, rest = path.partition(".")
    out = dict(tree)
    if not rest:
        if head in out:
            raise KeyError(f"{path!r} is already in the state")
        out[head] = value
        return out
    node = out.get(head, {})
    if not isinstance(node, dict):
        raise KeyError(f"{path!r} passes through a module state")
    out[head] = _insert(node, rest, value)
    return out


def n_initial_state(
    *,
    bucket: BucketState,
    soil_evap: SoilEvapState,
    crop: CeresMaizeNState,
    rootwu: RootwuState,
    salb: Any,
    storage0: Any,
    records: Mapping[str, Any] | None = None,
    slot: str = N_SLOT,
    soil_n: str = "computed",
    params: Mapping[str, Any] | None = None,
    seasinit: NSoilSeasinit | None = None,
) -> dict[str, Any]:
    """The global morning state of the nitrogen day: the maize day's
    (:func:`~agrijax.models.day_dssat486.initial_state`, same arguments) with ``crop`` a
    :class:`CeresMaizeNState` with nitrogen on
    (``CeresMaizeNState.initial(params, 1, nitrogen=True)``: its nitrogen ports' initial records are
    placed at their paths), the empty state of the P10 producer and P22 with no uptake; with
    ``soil_n="replay"`` the empty state of the soil nitrogen replay and P19 with no mineral nitrogen.
    With ``soil_n="computed"`` the season initialisation of the soil modules, in the reference's order
    (:data:`~agrijax.iface.contract.dssat_day_n.N_SOIL_SEASINIT`), on the global ``params`` (``solutes``,
    ``soil_om``, ``soil_heat``) and the SEASINIT inputs ``seasinit``: ``SoilOrg`` SEASINIT
    (:func:`~agrijax.processes.soil_om.init.soil_om_initial`: the pools and PN5), ``SoilNi`` SEASINIT
    (:func:`~agrijax.processes.solutes.init.solutes_initial` on the SEASINIT ``DLAYR`` and ``BD``: its
    ``KG2PPM = 10 / (BD DLAYR)`` and ``TFNITY`` at the soil temperature 0, since SOIL SEASINIT runs
    before SPAM's; P19 and PN7), then ``STEMP`` SEASINIT
    (:func:`~agrijax.processes.soil_heat.stemp.stemp_initial` on the initial ``SW``, the initial
    ``MSALB`` of PD2, ``seasinit.weather`` and the SEASINIT ``SOILPROP``; PC3). Raises for another crop
    count than one and for a crop state without the nitrogen leaf."""
    if crop.n is None or crop.tissue_n_out is None:
        raise ValueError("the nitrogen day needs CeresMaizeNState.initial(params, 1, nitrogen=True)")
    n_crop = int(crop.growth.lai.shape[-1])
    if n_crop != 1:
        raise NotImplementedError(
            f"the DSSAT nitrogen day runs one crop (n_crop = {n_crop}): two crops sharing the soil "
            "nitrogen of one profile are not specified"
        )
    p = _p(slot)
    out = initial_state(
        bucket=bucket,
        soil_evap=soil_evap,
        crop=crop,
        rootwu=rootwu,
        salb=salb,
        storage0=storage0,
        records=records,
        slot=slot,
    )
    sw = jnp.asarray(bucket.sw)
    dt, n_layer = sw.dtype, int(sw.shape[-1])
    entries: dict[str, Any] = {
        p["crop_n"]: crop.n_in,
        **{path.format(slot=slot): getattr(crop, name) for name, path in CROP_N_PORTS.items()},
        p["n_supply"]: detach(CeresNfactoState.initial(n_crop, dt)),
        p["root_n_uptake"]: NodeNUptake.zeros(n_crop, n_layer, dt),
    }
    if _soil_n(soil_n) == "replay":
        entries["solutes"] = detach(SoilNReplayState.initial(n_layer, dt))
        entries[_SOIL_N] = SoilMineralN.zeros(n_layer, dt)
    else:
        if params is None or seasinit is None:
            raise ValueError("the computed soil nitrogen's morning state needs params= and seasinit=")
        # PN7 at its path is SoilNi's initial record, not the crop's empty port record
        entries.update(_soil_seasinit(params, seasinit, sw, out["iface"]["soil_albedo"].msalb, n_crop, dt))
    for path, value in entries.items():  # static loop over the nitrogen records
        out = _insert(out, path, value)
    return out


_CONC = "iface.soil_n_conc"


def _soil_seasinit(
    params: Mapping[str, Any], seasinit: NSoilSeasinit, sw: Any, msalb: Any, n_crop: int, dtype: Any
) -> dict[str, Any]:
    """``{global path: value}`` of the soil modules' season initialisation (:func:`n_initial_state`):
    ``soil_om`` and PN5, ``solutes``, P19 and PN7, ``soil_heat`` and PC3.

    Source: DSSAT-CSM v4.8.6.0 CSM_Main/LAND.for:239, 254 (SOIL, then SPAM SEASINIT), Soil/SOIL.for:155,
    164, SPAM/SPAM.for:180-182, BSD-3.
    """
    si = seasinit
    om = soil_om_initial(params["soil_om"], si.dlayr, si.ds, n_crop=n_crop, dtype=dtype)
    ni = solutes_initial(params["solutes"], si.dlayr, bd=si.bd, n_crop=n_crop, dtype=dtype)
    heat = params["soil_heat"].replace(ds=si.ds, dlayr=si.dlayr, bd=si.bd, ll=si.ll, dul=si.dul)
    own, st = stemp_initial(heat, sw, msalb, si.weather)
    return {
        "soil_om": detach(om),
        _PN5: om.som_flux,
        "solutes": detach(ni),
        _SOIL_N: ni.soil_n,
        _CONC: ni.soil_n_conc,
        "soil_heat": own,
        _PC3: st,
    }


def n_day_outputs(slot: str = N_SLOT, *, soil_n: str = "computed") -> Any:
    """The daily outputs of the nitrogen day: the maize day's
    (:func:`~agrijax.models.day_dssat486.day_outputs`), the crop's ``mdate``, its plant nitrogen
    output quantities (:func:`~agrijax.processes.crop.ceres_maize.n_tissue.n_readouts`: ``wtnup``,
    ``wtncan``, ``wtnsd``, ``pcnveg`` ... [g N m-2, %]), the day's nitrogen factors P10 (``nstres``,
    ``agefac``, ``ndef3``, ``npool``) and ``nfac`` (PN6), the uptake P21 (``uno3``, ``unh4`` by
    layer [kg N ha-1 d-1]), the root senescence P18 (``root_n``, ``root_dm`` by layer) and the soil
    mineral nitrogen P19 (``sno3``, ``snh4`` by layer [kg N ha-1]). With ``soil_n="computed"`` also the
    soil modules at the end of the day: the states ``solutes`` and ``soil_om`` (records, without their
    ports), the concentrations PN7 (``no3_ppm``, ``nh4_ppm``, ``kg2ppm``), the soil temperature PC3
    (``st``, ``srftemp``) and the day's ``mnr``, ``imm`` and the record ``som_flux`` (PN5)."""
    _soil_n(soil_n)
    p = _p(slot)
    base = day_outputs(slot)

    def outputs(state: Any, params: Any, forcing_t: Any) -> dict[str, Any]:
        out = dict(base(state, params, forcing_t))
        crop = get_path(state, p["crop"])
        coef = get_path(params, "crop").n_coef()
        cn = get_path(state, p["crop_n"])
        up: CropNUptake = get_path(state, p["n_uptake"])
        res = get_path(state, f"iface.crop_residue.{slot}")
        soil: SoilMineralN = get_path(state, _SOIL_N)
        out.update(n_readouts(crop, coef))
        out.update(
            mdate=crop.phen.mdate,
            nstres=cn.nstres,
            agefac=cn.agefac,
            ndef3=cn.ndef3,
            npool=cn.npool,
            nfac=get_path(state, f"iface.crop_nfac.{slot}").nfac,
            uno3=up.no3,
            unh4=up.nh4,
            root_n=res.root_n,
            root_dm=res.root_dm,
            sno3=soil.no3,
            snh4=soil.nh4,
            crop_sno3=get_path(state, p["crop_soil_n"]).no3,
        )
        if soil_n == "computed":
            conc = get_path(state, _CONC)
            st = get_path(state, _PC3)
            flux = get_path(state, _PN5)
            out.update(
                solutes=get_path(state, "solutes"),
                soil_om=get_path(state, "soil_om"),
                no3_ppm=conc.no3_ppm,
                nh4_ppm=conc.nh4_ppm,
                kg2ppm=conc.kg2ppm,
                st=st.st,
                srftemp=st.srftemp,
                mnr=flux.mnr,
                imm=flux.imm,
                som_flux=flux,
            )
        return out

    return outputs
