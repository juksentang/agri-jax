"""The soil half of the DSSAT-CSM v4.8.6.0 day with nitrogen on, shared by the nitrogen day of every
crop: its entries, the global paths of their ports, the morning state of the soil side, its params and
its daily outputs. A crop's nitrogen day (``models/day_dssat486_<crop>_n``) adds its own entries,
state, params and outputs to these; the contract rows are
:data:`agrijax.iface.contract.dssat_day_soil_n.SOIL_N_ROWS`.

The soil side's entries (:func:`soil_n_processes`), by the form of the day's soil nitrogen
(:data:`~agrijax.iface.contract.dssat_day_soil_n.SOIL_N_FORMS`):

==========================================  ==============================================  =============
entry                                       process                                         ports out
==========================================  ==============================================  =============
``solutes.forcing_replay`` (replay)         ``solutes/forcing_replay@none:replay``          P19, PN7
``soil_om.rate``, ``soil_om.integr``        ``SoilOrg`` RATE, INTEGR (computed)             PN5
``solutes.rate``, ``solutes.integr``        ``SoilNi`` RATE (with ``OXLAYER``), INTEGR      P19, PN7
``soil_heat.stemp``                         ``STEMP`` (computed)                            PC3
``crops.<s>.n_remap_in``                    the identity of equal grids                     P20
``crops.<s>.publish_n_uptake``              the identity of equal grids                     P22
``solutes.plant_n`` (computed, optional)    ``NO3_plant``, ``NH4_plant`` at ``SoilNi`` RATE   PN8
==========================================  ==============================================  =============

``solutes.plant_n`` (:func:`soil_n_plant_entry`) is added only for a crop that reads the plant-available
nitrogen at RATE (``plant_n=True``; row N14 of
:data:`~agrijax.iface.contract.dssat_day_soil_n.SOIL_N_PLANT_ROWS`, record
:class:`~agrijax.iface.nitrogen.SoilNPlant`).

What a crop's day supplies: the uptake by layer (P21, ``iface.n_uptake.<s>``, :class:`~agrijax.iface.
crop.CropNUptake`) before ``publish_n_uptake``, the senescence by layer (P18,
``iface.crop_residue.<s>``) and the canopy's ``lai`` (P6, read by ``OXLAYER`` the next day). What it
gets: the soil mineral nitrogen on its layers (P20) and the concentrations with ``KG2PPM`` (PN7) after
the day's soil INTEGR, and the soil temperature (PC3).

**One crop.** The soil nitrogen of one profile is shared by one crop: two crops taking up the nitrogen
of one profile are not specified (:func:`check_one_crop`).

Nothing here names a crop or imports one (``tests/unit/test_soil_n_shared.py``).

Source: DSSAT-CSM v4.8.6.0 CSM_Main/LAND.for (SEASINIT 239, 254; RATE 288-352, INTEGR 355-410),
Soil/SOIL.for:127-167, SPAM/SPAM.for:180-182, 248-261, BSD-3.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jax.numpy as jnp

from agrijax.core.ports import bind, detach
from agrijax.core.process import Process, process
from agrijax.core.state import get_path, set_path
from agrijax.iface.contract.dssat_day_soil_n import SOIL_N_FORMS, SOILPROP_FORMS
from agrijax.iface.crop import CropNUptake, CropSoilNIn
from agrijax.iface.nitrogen import SoilNConc, SoilNPlant
from agrijax.iface.soil import NodeNUptake, SoilMineralN
from agrijax.iface.soil_prop import SomMass
from agrijax.models.day_dssat486_soil_n_adapters import (
    NRemapInState,
    NSoilSeasinit,
    PublishNUptakeState,
    n_remap_in,
    publish_n_uptake,
    soil_om_day_forcing,
    solutes_day_forcing,
    solutes_forcing_reads,
    stemp_day_forcing,
)
from agrijax.processes.soil_heat.stemp import SoilTempParams, stemp_dssat486, stemp_initial
from agrijax.processes.soil_om.init import soil_om_initial
from agrijax.processes.soil_om.integrate import soilorg_integr
from agrijax.processes.soil_om.model import soilorg_rate
from agrijax.processes.soil_om.state import SoilOmParams
from agrijax.processes.solutes.init import solutes_initial
from agrijax.processes.solutes.integrate import soilni_integr
from agrijax.processes.solutes.model import soilni_rate
from agrijax.processes.solutes.plant_n import SoilNPlantState, solutes_plant_n
from agrijax.processes.solutes.replay import SoilNReplayState, soil_n_replay
from agrijax.processes.solutes.state import SolutesParams

__all__ = [
    "SOIL_HEAT_PORTS",
    "SOIL_N_PORTS",
    "SOIL_OM_PORTS",
    "SOLUTES_PORTS",
    "check_one_crop",
    "insert_paths",
    "n_remap_in_entry",
    "publish_n_uptake_entry",
    "soil_heat_stemp_entry",
    "soil_n_form",
    "soil_n_initial_entries",
    "soil_n_outputs",
    "soil_n_params",
    "soil_n_paths",
    "soil_n_plant_entry",
    "soil_n_processes",
    "soil_n_replay_entry",
    "soil_om_entries",
    "solutes_entries",
    "som_mass_entry",
]

#: the output ports of the soil nitrogen replay and their global paths (P19, PN7)
SOIL_N_PORTS: dict[str, str] = {"soil_n_out": "iface.soil_n", "soil_n_conc_out": "iface.soil_n_conc"}

_SOIL_N = "iface.soil_n"
_CONC = "iface.soil_n_conc"
_PC3 = "iface.soil_temp_dssat"
_PN5 = "iface.som_n_flux"
_PN8 = "iface.soil_n_plant"
_PS1 = "iface.soil_prop"
_PS2 = "iface.som_mass"


def soil_n_paths(slot: str) -> dict[str, str]:
    """Global paths of the per-crop nitrogen ports of the soil side for crop ``slot``: the soil
    nitrogen on the crop layers (P20), the crop's uptake (P21), the uptake on the soil layers (P22)
    and the crop's senescence (P18)."""
    return {
        "crop_soil_n": f"iface.crop_soil_n.{slot}",
        "n_uptake": f"iface.n_uptake.{slot}",
        "root_n_uptake": f"iface.root_n_uptake.{slot}",
        "crop_residue": f"iface.crop_residue.{slot}",
    }


def soil_n_form(soil_n: str) -> str:
    """``soil_n`` if it names a form of the day's soil nitrogen, else :class:`ValueError`."""
    if soil_n not in SOIL_N_FORMS:
        raise ValueError(f"soil_n={soil_n!r}: one of {SOIL_N_FORMS}")
    return soil_n


def check_one_crop(n_crop: int) -> None:
    """Refuse another crop count than one: two crops taking up the soil nitrogen of one profile are
    not specified."""
    if n_crop != 1:
        raise NotImplementedError(
            f"the DSSAT nitrogen day runs one crop (n_crop = {n_crop}): two crops sharing the soil "
            "nitrogen of one profile are not specified"
        )


# ------------------------------------------------------------------------ adapters
def n_remap_in_entry(slot: str) -> Process:
    """``crops.<slot>.n_remap_in``: :func:`~agrijax.models.day_dssat486_soil_n_adapters.n_remap_in` on
    the global state (P19 ``iface.soil_n`` -> P20 ``iface.crop_soil_n.<slot>``, the identity of equal
    grids)."""
    target = soil_n_paths(slot)["crop_soil_n"]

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


def publish_n_uptake_entry(slot: str) -> Process:
    """``crops.<slot>.publish_n_uptake``:
    :func:`~agrijax.models.day_dssat486_soil_n_adapters.publish_n_uptake` on the global state (P21
    ``iface.n_uptake.<slot>`` -> P22 ``iface.root_n_uptake.<slot>``, the identity of equal grids)."""
    p = soil_n_paths(slot)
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


# ------------------------------------------------------------------------ the soil modules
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


def soil_n_replay_entry() -> Process:
    """``solutes.forcing_replay`` of the replay form: the soil mineral nitrogen of the nitrogen-on
    reference run (forcing ``soil_n``, :class:`~agrijax.processes.solutes.replay.SoilNReplayForcing`)
    bound at ``solutes`` with its outputs P19 and PN7 (:data:`SOIL_N_PORTS`)."""
    return bind(
        soil_n_replay, own="solutes", ports=SOIL_N_PORTS, forcing="soil_n", name="solutes.forcing_replay"
    )


def _soilprop_view(soilprop: str) -> tuple[tuple[str, ...], Any]:
    """The state reads and the record getter of a soil module's forcing view: with ``soilprop="computed"``
    the record PS1 ``iface.soil_prop`` the entry sees (the day with ``SOILDYN`` computed), else none
    (the slot's series of the forcing)."""
    if soilprop not in SOILPROP_FORMS:
        raise ValueError(f"soilprop={soilprop!r}: one of {SOILPROP_FORMS}")
    if soilprop == "series":
        return (), lambda s: None
    return (_PS1,), lambda s: get_path(s, _PS1)


def solutes_entries(slot: str, *, soilprop: str = "series") -> dict[str, Process]:
    """``solutes.rate`` and ``solutes.integr`` of the computed form: ``SoilNi`` RATE
    (:func:`~agrijax.processes.solutes.model.soilni_rate`, with ``OXLAYER``) and INTEGR
    (:func:`~agrijax.processes.solutes.integrate.soilni_integr`) bound at ``solutes`` (ports
    :data:`SOLUTES_PORTS`, params ``solutes``: RATE reads the start-of-day ``SW`` of P7, yesterday's
    ``ST`` of PC3, the canopy's ``lai`` of P6 (yesterday's ``XHLAI``) and today's ``MSALB`` of PD2
    through them, and ``KG2PPM`` from ``solutes``' own carried state), each on the
    :class:`~agrijax.processes.solutes.state.SolutesForcing` that
    :func:`~agrijax.models.day_dssat486_soil_n_adapters.solutes_day_forcing` builds from the day's
    state and forcing (RATE: its state reads
    :func:`~agrijax.models.day_dssat486_soil_n_adapters.solutes_forcing_reads`; INTEGR reads only
    ``kg2ppm_integr`` of the forcing, so its view reads no state). With ``soilprop="computed"`` both
    views read the soil properties from PS1 (``iface.soil_prop``: yesterday's record at RATE, today's
    ``KG2PPM`` at INTEGR) and none from the forcing."""
    sp_reads, sp = _soilprop_view(soilprop)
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
            build=lambda s, f: solutes_day_forcing(s, f, slot=slot, soil=sp(s)),
            state_reads=(*solutes_forcing_reads(slot), *sp_reads),
            name="solutes.rate",
            what="SoilNi RATE, Soil/SOIL.for:164",
        ),
        "solutes.integr": _forcing_view(
            integr,
            key="solutes",
            build=lambda s, f: solutes_day_forcing(s, f, slot=slot, phase="integr", soil=sp(s)),
            state_reads=sp_reads,
            name="solutes.integr",
            what="SoilNi INTEGR, Soil/SOIL.for:164",
        ),
    }


def soil_om_entries(slot: str, *, soilprop: str = "series") -> dict[str, Process]:
    """``soil_om.rate`` and ``soil_om.integr`` of the computed form: ``SoilOrg`` RATE
    (:func:`~agrijax.processes.soil_om.model.soilorg_rate`) and INTEGR
    (:func:`~agrijax.processes.soil_om.integrate.soilorg_integr`) bound at ``soil_om`` (ports
    :data:`SOIL_OM_PORTS`, params ``soil_om``); RATE on the
    :class:`~agrijax.processes.soil_om.state.SoilOmForcing` of
    :func:`~agrijax.models.day_dssat486_soil_n_adapters.soil_om_day_forcing` (the labelled ``SOILPROP``
    replay and the day's organic-matter application; INTEGR reads no forcing). With
    ``soilprop="computed"`` RATE reads the soil properties from PS1 (``iface.soil_prop``, yesterday's
    record) and ``soil_om.som_mass`` (:func:`som_mass_entry`) publishes PS2 after INTEGR."""
    sp_reads, sp = _soilprop_view(soilprop)
    ports = _ports(SOIL_OM_PORTS, slot)
    rate = bind(
        soilorg_rate, own="soil_om", ports=ports, params="soil_om", forcing="soil_om", name="soil_om.rate"
    )
    out = {
        "soil_om.rate": _forcing_view(
            rate,
            key="soil_om",
            build=lambda s, f: soil_om_day_forcing(f, sp(s)),
            state_reads=sp_reads,
            name="soil_om.rate",
            what="SoilOrg RATE, Soil/SOIL.for:155",
        ),
        "soil_om.integr": bind(
            soilorg_integr, own="soil_om", ports=ports, params="soil_om", name="soil_om.integr"
        ),
    }
    if soilprop == "computed":
        out["soil_om.som_mass"] = som_mass_entry()
    return out


def _som_mass(state: Any, params: Any, forcing_t: Any) -> Any:
    """PS2 (``iface.som_mass``): ``SomLit`` of the organic matter module after its INTEGR.

    Source: DSSAT-CSM v4.8.6.0 Soil/CERES_OrganicMatter/SoilOrg.for:772 (SomLit), Soil/SOIL.for:127-160
    (SOIL hands it to the next day's SOILDYN RATE), BSD-3.
    """
    return set_path(state, _PS2, SomMass(somlit=get_path(state, "soil_om.somlit")))


def som_mass_entry() -> Process:
    """``soil_om.som_mass`` (row N12m of the third form): publishes ``soil_om.somlit`` as the record PS2
    ``iface.som_mass``, which ``soil_dyn.som_rate`` reads the next day (an unregistered adapter)."""
    return process(
        _som_mass,
        reads=("soil_om.somlit",),
        writes=(_PS2,),
        name="soil_om.som_mass",
        register=False,
        source="DSSAT-CSM v4.8.6.0 Soil/CERES_OrganicMatter/SoilOrg.for:772 (SomLit handed to SOILDYN)",
    )


def soil_heat_stemp_entry(*, soilprop: str = "series") -> Process:
    """``soil_heat.stemp`` of the computed form: ``STEMP`` RATE
    (:func:`~agrijax.processes.soil_heat.stemp.stemp_dssat486`) bound at ``soil_heat`` (ports
    :data:`SOIL_HEAT_PORTS`, params ``soil_heat``) on the
    :class:`~agrijax.processes.soil_heat.stemp.SoilTempWeather` of
    :func:`~agrijax.models.day_dssat486_soil_n_adapters.stemp_day_forcing` (``TAVG`` of ``HMET``, the
    day's ``SOILPROP`` from the labelled replay: ``STEMP`` reads ``BD``, ``DUL``, ``LL``, ``DLAYR`` of
    the day, ``SPAM/STEMP.for:213-220``; with ``soilprop="computed"`` the record PS1, ``iface.soil_prop``,
    of yesterday's ``SOILDYN`` INTEGR)."""
    sp_reads, sp = _soilprop_view(soilprop)
    inner = bind(
        stemp_dssat486, own="soil_heat", ports=SOIL_HEAT_PORTS, params="soil_heat", forcing="soil_heat",
        name="soil_heat.stemp",
    )  # fmt: skip
    return _forcing_view(
        inner,
        key="soil_heat",
        build=lambda s, f: stemp_day_forcing(f, sp(s)),
        state_reads=sp_reads,
        name="soil_heat.stemp",
        what="STEMP, SPAM/SPAM.for:248-261",
    )


def soil_n_plant_entry() -> Process:
    """``solutes.plant_n``: :func:`~agrijax.processes.solutes.plant_n.solutes_plant_n` on the global
    state (the ``solutes`` state ``solutes.rate`` leaves -> PN8 ``iface.soil_n_plant``); placed right
    after ``solutes.rate`` (row N14)."""
    reads = tuple(f"solutes.{k}" for k in ("sno3", "snh4", "dltsno3", "dltsnh4", "kg2ppm"))

    def _plant_n(state: Any, params: Any, forcing_t: Any) -> Any:
        """The plant-available nitrate and ammonium of each layer at ``SoilNi`` RATE.

        Source: DSSAT-CSM v4.8.6.0 Soil/Inorganic_N/SOILNI.for:873-876, CSM_Main/LAND.for:342, BSD-3.
        """
        own = get_path(state, "solutes")
        view = SoilNPlantState(
            sno3=own.sno3, snh4=own.snh4, dltsno3=own.dltsno3, dltsnh4=own.dltsnh4, kg2ppm=own.kg2ppm,
            plant_out=get_path(state, _PN8),
        )  # fmt: skip
        return set_path(state, _PN8, solutes_plant_n(view, params, forcing_t).plant_out)

    return process(
        _plant_n,
        reads=(*reads, _PN8),
        writes=(_PN8,),
        name="solutes.plant_n",
        register=False,
        source="DSSAT-CSM v4.8.6.0 Soil/Inorganic_N/SOILNI.for:873-876 (NO3_plant, NH4_plant at RATE)",
    )


def soil_n_processes(
    slot: str, *, soil_n: str, plant_n: bool, stemp: bool, soilprop: str = "series"
) -> dict[str, Process]:
    """``{entry: process}`` of the soil side for crop ``slot``, in this order: with ``soil_n="replay"``
    the soil nitrogen replay (forcing ``soil_n``), with ``soil_n="computed"`` the soil modules
    (:func:`soil_om_entries`, :func:`solutes_entries`, :func:`soil_heat_stemp_entry`; params
    ``soil_om``, ``solutes``, ``soil_heat``, forcing ``n_soil`` and ``hourly``) and, when the crop
    reads the plant-available nitrogen at RATE (``plant_n``; computed form only),
    :func:`soil_n_plant_entry`, and when the soil side runs STEMP (``stemp``; computed form only: the
    crop's day has no soil temperature of its own) :func:`soil_heat_stemp_entry`; then the two adapters
    of the crop interface. The crop's day places them by its contract table
    (:func:`~agrijax.iface.contract.dssat_day_soil_n.soil_n_day_table`, with the same ``plant_n`` and
    ``stemp``). ``soilprop="computed"`` (computed form only): the soil modules read the soil properties
    from PS1 and ``soil_om`` publishes PS2 (the day with ``SOILDYN`` computed)."""
    procs: dict[str, Process] = {}
    _soilprop_view(soilprop)
    if soil_n_form(soil_n) == "replay":
        _replay_flags(plant_n=plant_n, stemp=stemp)
        if soilprop != "series":
            raise ValueError("soilprop='computed' needs the computed soil nitrogen")
        procs["solutes.forcing_replay"] = soil_n_replay_entry()
    else:
        procs.update(soil_om_entries(slot, soilprop=soilprop))
        procs.update(solutes_entries(slot, soilprop=soilprop))
        if plant_n:
            procs["solutes.plant_n"] = soil_n_plant_entry()
        if stemp:
            procs["soil_heat.stemp"] = soil_heat_stemp_entry(soilprop=soilprop)
    procs[f"crops.{slot}.n_remap_in"] = n_remap_in_entry(slot)
    procs[f"crops.{slot}.publish_n_uptake"] = publish_n_uptake_entry(slot)
    return procs


def _replay_flags(*, plant_n: bool, stemp: bool) -> None:
    if plant_n or stemp:
        raise ValueError(
            "plant_n and stemp need the computed soil nitrogen (the replay runs no SoilNi RATE and no STEMP)"
        )


# ------------------------------------------------------------------------ params, state, outputs
def soil_n_params(
    *,
    solutes: SolutesParams | None,
    soil_om: SoilOmParams | None,
    soil_heat: SoilTempParams | None,
    stemp: bool,
) -> dict[str, Any]:
    """The soil modules' global params of the computed form (``solutes``: the season's
    ``SoilNInitial``; ``soil_om``: ``SoilOmInitial``; with ``stemp`` also ``soil_heat``: ``STEMP``'s
    site and static soil; without, the crop's day has its own STEMP params and ``soil_heat`` must be
    ``None``): all of them, or none (``{}``: the replay form needs none); a part is refused."""
    if not stemp and soil_heat is not None:
        raise ValueError("stemp=False: the crop's day runs STEMP with its own params, give soil_heat=None")
    soil: dict[str, Any] = {"solutes": solutes, "soil_om": soil_om}
    if stemp:
        soil["soil_heat"] = soil_heat
    given = [k for k, v in soil.items() if v is not None]
    if given and len(given) != len(soil):
        raise ValueError(f"give the soil modules' params {sorted(soil)} together (got {given})")
    return soil if given else {}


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


def insert_paths(tree: dict[str, Any], entries: Mapping[str, Any]) -> dict[str, Any]:
    """``tree`` (a global state of nested dicts) with every ``{path: value}`` of ``entries`` added at
    its new path, in order (a path already in the state, or one through a module state, is refused)."""
    out = tree
    for path, value in entries.items():  # static loop over the records to place
        out = _insert(out, path, value)
    return out


def soil_n_initial_entries(
    state: Mapping[str, Any],
    *,
    slot: str,
    soil_n: str,
    sw: Any,
    n_crop: int,
    plant_n: bool,
    stemp: bool,
    params: Mapping[str, Any] | None = None,
    seasinit: NSoilSeasinit | None = None,
) -> dict[str, Any]:
    """``{global path: value}`` of the soil side's morning state, to add to the crop day's morning
    ``state`` (which holds the albedo PD2; ``sw`` is the initial soil water): P22 with no uptake;
    with ``soil_n="replay"`` the empty state of the soil nitrogen replay and P19 with no mineral
    nitrogen; with ``soil_n="computed"`` the season initialisation of the soil modules in the
    reference's order (:func:`~agrijax.iface.contract.dssat_day_soil_n.soil_n_seasinit`), on the global
    ``params`` (``solutes``, ``soil_om``, ``soil_heat``) and the SEASINIT inputs ``seasinit``:
    ``SoilOrg`` SEASINIT (:func:`~agrijax.processes.soil_om.init.soil_om_initial`: the pools and PN5),
    ``SoilNi`` SEASINIT (:func:`~agrijax.processes.solutes.init.solutes_initial` on the SEASINIT
    ``DLAYR`` and ``BD``: its ``KG2PPM = 10 / (BD DLAYR)`` and ``TFNITY`` at the soil temperature 0,
    since SOIL SEASINIT runs before SPAM's; P19 and PN7), then ``STEMP`` SEASINIT
    (:func:`~agrijax.processes.soil_heat.stemp.stemp_initial` on the initial ``SW``, the initial
    ``MSALB`` of PD2, ``seasinit.weather`` and the SEASINIT ``SOILPROP``; PC3); with ``plant_n`` also
    PN8 as ``SoilNi`` SEASINIT leaves it (``NO3_plant = NO3``, ``SOILNI.for:998-999``). Without
    ``stemp`` (computed form) the crop's day runs STEMP: no ``soil_heat`` state and no PC3 here, and the
    crop's ``state`` must already hold its PC3. In both forms the crop's record P20 with no mineral
    nitrogen (written by ``n_remap_in`` every day before the crop reads it), and in the replay form PN7
    with none (written by the replay every day). ``n_crop`` must be 1 (:func:`check_one_crop`)."""
    check_one_crop(n_crop)
    sw = jnp.asarray(sw)
    dt, n_layer = sw.dtype, int(sw.shape[-1])
    paths = soil_n_paths(slot)
    out: dict[str, Any] = {
        paths["root_n_uptake"]: NodeNUptake.zeros(n_crop, n_layer, dt),
        paths["crop_soil_n"]: CropSoilNIn.zeros(n_layer, dt),
    }
    if soil_n_form(soil_n) == "replay":
        _replay_flags(plant_n=plant_n, stemp=stemp)
        out["solutes"] = detach(SoilNReplayState.initial(n_layer, dt))
        out[_SOIL_N] = SoilMineralN.zeros(n_layer, dt)
        out[_CONC] = SoilNConc.zeros(n_layer, dt)
        return out
    if params is None or seasinit is None:
        raise ValueError("the computed soil nitrogen's morning state needs params= and seasinit=")
    if not stemp and not _has_path(state, _PC3):
        raise ValueError(f"stemp=False: the crop's morning state must hold its STEMP's PC3 at {_PC3!r}")
    msalb = get_path(state, "iface.soil_albedo").msalb
    out.update(_soil_seasinit(params, seasinit, sw, msalb, n_crop, dt, stemp=stemp))
    if plant_n:
        ni = out["solutes"]
        out[_PN8] = SoilNPlant(no3_plant_ppm=ni.no3_plant, nh4_plant_ppm=ni.nh4_plant)
    return out


def _has_path(state: Mapping[str, Any], path: str) -> bool:
    node: Any = state
    for part in path.split("."):  # static walk over the path's parts
        if not isinstance(node, Mapping) or part not in node:
            return False
        node = node[part]
    return True


def _soil_seasinit(
    params: Mapping[str, Any],
    seasinit: NSoilSeasinit,
    sw: Any,
    msalb: Any,
    n_crop: int,
    dtype: Any,
    *,
    stemp: bool,
) -> dict[str, Any]:
    """``{global path: value}`` of the soil modules' season initialisation
    (:func:`soil_n_initial_entries`): ``soil_om`` and PN5, ``solutes``, P19 and PN7, with ``stemp``
    ``soil_heat`` and PC3.

    Source: DSSAT-CSM v4.8.6.0 CSM_Main/LAND.for:239, 254 (SOIL, then SPAM SEASINIT), Soil/SOIL.for:155,
    164, SPAM/SPAM.for:180-182, BSD-3.
    """
    si = seasinit
    om = soil_om_initial(params["soil_om"], si.dlayr, si.ds, n_crop=n_crop, dtype=dtype)
    ni = solutes_initial(params["solutes"], si.dlayr, bd=si.bd, n_crop=n_crop, dtype=dtype)
    out = {
        "soil_om": detach(om),
        _PN5: om.som_flux,
        "solutes": detach(ni),
        _SOIL_N: ni.soil_n,
        _CONC: ni.soil_n_conc,
    }
    if stemp:  # SPAM SEASINIT after SOIL's (LAND.for:254 after :239)
        if si.weather is None:
            raise ValueError("stemp=True: the soil side's STEMP SEASINIT needs seasinit.weather")
        heat = params["soil_heat"].replace(ds=si.ds, dlayr=si.dlayr, bd=si.bd, ll=si.ll, dul=si.dul)
        out["soil_heat"], out[_PC3] = stemp_initial(heat, sw, msalb, si.weather)
    return out


def soil_n_outputs(state: Any, *, slot: str, soil_n: str) -> dict[str, Any]:
    """The soil side's daily outputs of crop ``slot`` from the end-of-day ``state``: the uptake P21
    (``uno3``, ``unh4`` by layer [kg N ha-1 d-1]), the senescence by layer P18 (``root_n``,
    ``root_dm``), the soil mineral nitrogen P19 (``sno3``, ``snh4`` by layer [kg N ha-1]) and on the
    crop layers P20 (``crop_sno3``). With ``soil_n="computed"`` also the soil modules at the end of
    the day: the states ``solutes`` and ``soil_om`` (records, without their ports), the concentrations
    PN7 (``no3_ppm``, ``nh4_ppm``, ``kg2ppm``), the soil temperature PC3 (``st``, ``srftemp``) and the
    day's ``mnr``, ``imm`` and the record ``som_flux`` (PN5)."""
    p = soil_n_paths(slot)
    up: CropNUptake = get_path(state, p["n_uptake"])
    res = get_path(state, p["crop_residue"])
    soil: SoilMineralN = get_path(state, _SOIL_N)
    out: dict[str, Any] = dict(
        uno3=up.no3,
        unh4=up.nh4,
        root_n=res.root_n,
        root_dm=res.root_dm,
        sno3=soil.no3,
        snh4=soil.nh4,
        crop_sno3=get_path(state, p["crop_soil_n"]).no3,
    )
    if soil_n_form(soil_n) == "computed":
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
