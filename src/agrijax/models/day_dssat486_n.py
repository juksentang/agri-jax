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
``soil_n``, :class:`~agrijax.processes.solutes.replay.SoilNReplayForcing`), a cross-check of the
instrumented reference; the computed form (``soil_n="computed"``) runs the soil nitrogen and organic
matter modules (``solutes``, ``soil_om``) instead. There is no ``SoilOrg`` and no ``SoilNi`` RATE in it,
so the root senescence (P18) and the uptake on the soil layers (P22) are written and read by no entry.
The labelled replays of the maize day stay (residue record, ``SOILDYN`` soil properties in the soil
forcing, ``TAVG``); with nitrogen on the soil properties of the soil forcing are those of the
nitrogen-on reference run (``SOILDYN`` changes them with the organic matter that nitrogen drives), while
the crop reads the static soil, as in the maize day.

**The soil properties computed** (``soilprop="computed"``, with ``soil_n="computed"`` only; the
default ``soilprop="series"`` keeps the slot's series, replayed or static, unchanged): ``SOILDYN``
runs in the day (:data:`~agrijax.iface.contract.dssat_day_n.N_DAY_SOILDYN_TABLE`,
:func:`soil_dyn_entries`): its RATE half first in SOIL RATE on yesterday's ``SomLit`` (PS2, published
by ``soil_om.som_mass`` after ``SoilOrg`` INTEGR), its INTEGR first in SOIL INTEGR (``OC`` on
yesterday's ``SomLitC`` and the record of before the update; ``BD``, ``DLAYR``, ``LL``, ``DUL``,
``SAT``, ``SWCN``; then ``DS`` and ``KG2PPM``). The day's record PS1 (``iface.soil_prop``) is what
every soil and SPAM reader reads: the soil albedo, the soil modules, ``STEMP``, the soil evaporation,
``ROOTWU`` and ``XTRACT`` through a view of their forcing (:data:`PS1_FORCING_READERS`,
:func:`ps1_soil_view`), yesterday's record in RATE and the day's in INTEGR; the soil forcing's soil
rows and ``n_soil``'s ``BD`` and ``KG2PPM`` are not read. The baseline is params ``soil_dyn``
(:class:`~agrijax.processes.soil_dyn.SoilDynParams`, from the season's first record) and the morning
state is ``SOILDYN``'s initial state (:func:`n_initial_state`). The crop rows keep the static soil
(:data:`~agrijax.iface.contract.dssat_day_n.N_CROP_STATIC_SOIL`).

**Nitrogen off.** ``day_dssat486_n(slot, nitrogen=False)`` and ``n_day_processes(...,
nitrogen=False)`` are the maize day itself (its :class:`~agrijax.core.day.Day`, its processes); no
switch of DSSAT's ``ISWNIT`` is ported into the nitrogen entries: DSSAT's nitrogen-off path is what
the faithful maize day computes (``tests/integration/test_n_replay_crosscheck.py``).

**One crop.** The day runs one crop in its slot (``n_crop = 1``): two crops sharing the soil nitrogen
of one profile are not specified (:func:`n_initial_state` refuses another count).

**The soil half is shared.** The soil nitrogen entries, the two adapters of the crop interface, the
soil side's morning state, params and outputs are those of :mod:`agrijax.models.day_dssat486_soil_n`
(which names no crop), re-exported here under their names with this day's default slot; this module
adds the CERES-Maize entries, state, params and outputs.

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
``MZ_NFACTO`` literals, :class:`~agrijax.processes.crop.ceres_maize.nfacto.CeresNfactoParams`).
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
from agrijax.core.process import Process
from agrijax.core.state import get_path, set_path
from agrijax.iface.contract.dssat_day_n import (
    N_DAY_REF,
    N_DAY_SOIL_REF,
    N_DAY_SOILDYN_REF,
    N_SLOT,
    form_key,
    n_allowed_lags,
    n_day_entries,
)
from agrijax.iface.soil_prop import SoilProperties, SomMass
from agrijax.models import day_dssat486_soil_n as soil_side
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
from agrijax.models.day_dssat486_n_adapters import NSoilSeasinit, rootwu_day_soil
from agrijax.models.day_dssat486_soil_n import SOIL_HEAT_PORTS as SOIL_HEAT_PORTS
from agrijax.models.day_dssat486_soil_n import (
    SOIL_N_PORTS,
    check_one_crop,
    insert_paths,
    soil_heat_stemp_entry,
    soil_n_form,
    soil_n_initial_entries,
    soil_n_outputs,
    soil_n_params,
    soil_n_processes,
)
from agrijax.models.day_dssat486_soil_n import SOIL_OM_PORTS as SOIL_OM_PORTS
from agrijax.models.day_dssat486_soil_n import SOLUTES_PORTS as SOLUTES_PORTS
from agrijax.models.day_dssat486_soil_n import _ports as _ports
from agrijax.processes.crop.ceres_maize import CeresMaizeParams
from agrijax.processes.crop.ceres_maize.n_coefficients import CeresNCoefficients
from agrijax.processes.crop.ceres_maize.n_model import n_crop_entries
from agrijax.processes.crop.ceres_maize.n_state import N_PORTS as CROP_N_PORTS
from agrijax.processes.crop.ceres_maize.n_state import CeresMaizeNParams, CeresMaizeNState
from agrijax.processes.crop.ceres_maize.n_tissue import n_readouts
from agrijax.processes.crop.ceres_maize.nfacto import (
    CeresNfactoParams,
    CeresNfactoState,
    ceres_maize_nfacto,
)
from agrijax.processes.n_supply import crop_n_replay as crop_n_replay  # the swappable P10 replay
from agrijax.processes.soil_dyn import SoilDynParams, soildyn_integr, soildyn_som_rate
from agrijax.processes.soil_dyn import initial as soil_dyn_initial
from agrijax.processes.soil_heat.stemp import SoilTempParams
from agrijax.processes.soil_om.state import SoilOmParams
from agrijax.processes.soil_water.bucket import BucketSoil, BucketState
from agrijax.processes.soil_water.bucket_evap import SoilEvapState
from agrijax.processes.solutes.state import SolutesParams
from agrijax.processes.water_supply import RootwuState

__all__ = [
    "N_SLOT",
    "PS1_FORCING_READERS",
    "SOIL_N_PORTS",
    "bucket_soil_of",
    "day_dssat486_n",
    "n_day_outputs",
    "n_day_params",
    "n_day_processes",
    "n_initial_state",
    "n_remap_in_entry",
    "ps1_soil_view",
    "publish_n_uptake_entry",
    "rootwu_day_soil_entry",
    "soil_dyn_entries",
    "soil_heat_stemp_entry",
    "soil_om_entries",
    "solutes_entries",
]


def _p(slot: str) -> dict[str, str]:
    """Global paths of CERES-Maize's nitrogen ports and module states of ``slot``."""
    return {"crop_n": f"iface.crop_n.{slot}", "crop": f"crops.{slot}", "n_supply": f"n_supply.{slot}"}


def day_dssat486_n(
    slot: str = N_SLOT, *, nitrogen: bool = True, soil_n: str = "computed", soilprop: str = "series"
) -> Day:
    """The nitrogen day for crop ``slot`` with its allowed lags and the contract's port owners and
    declared phased writes (``contract_slot``). ``soil_n`` picks the table (the same default as the
    other functions of the day, which must agree with it): ``"replay"`` the first form
    (:data:`~agrijax.iface.contract.dssat_day_n.N_DAY_TABLE`, the contract ``dssat-4.8.6.0+ceres_n``:
    the soil mineral nitrogen replayed), ``"computed"`` the second
    (:data:`~agrijax.iface.contract.dssat_day_n.N_DAY_SOIL_TABLE`, ``dssat-4.8.6.0+ceres_n_soil``: the
    soil organic matter, the inorganic soil nitrogen and the soil temperature computed). With
    ``nitrogen=False`` the maize day itself (:func:`~agrijax.models.day_dssat486.day_dssat486`), for
    either ``soil_n``. ``soilprop`` picks the soil properties (the same default in every function of
    the day): ``"series"`` the slot's daily series of the forcing (a reference run's tables or the soil
    file's static soil), ``"computed"`` ``SOILDYN`` itself on the computed soil organic matter (the
    third table, :data:`~agrijax.iface.contract.dssat_day_n.N_DAY_SOILDYN_TABLE`, contract
    ``dssat-4.8.6.0+ceres_n_soildyn``; computed soil nitrogen only)."""
    soil_n_form(soil_n)
    form = form_key(soil_n, soilprop)
    if not nitrogen:
        if soilprop != "series":
            raise ValueError("soilprop='computed' needs nitrogen on (SOILDYN reads the computed SoilOrg)")
        return day_dssat486(slot)
    ref = {"replay": N_DAY_REF, "computed": N_DAY_SOIL_REF, "soildyn": N_DAY_SOILDYN_REF}[form]
    return Day(
        ref=ref,
        phases=tuple(
            Phase(ph, entries) for ph, entries in n_day_entries(slot, soil_n=soil_n, soilprop=soilprop)
        ),
        lags=n_allowed_lags(slot, soil_n=soil_n, soilprop=soilprop),
        contract_slot=slot,
    )


# ------------------------------------------------------------------------ the soil side, this day's slot
def n_remap_in_entry(slot: str = N_SLOT) -> Process:
    """``crops.<slot>.n_remap_in`` of the soil side
    (:func:`~agrijax.models.day_dssat486_soil_n.n_remap_in_entry`)."""
    return soil_side.n_remap_in_entry(slot)


def publish_n_uptake_entry(slot: str = N_SLOT) -> Process:
    """``crops.<slot>.publish_n_uptake`` of the soil side
    (:func:`~agrijax.models.day_dssat486_soil_n.publish_n_uptake_entry`)."""
    return soil_side.publish_n_uptake_entry(slot)


def solutes_entries(slot: str = N_SLOT) -> dict[str, Process]:
    """``solutes.rate`` and ``solutes.integr`` of the soil side
    (:func:`~agrijax.models.day_dssat486_soil_n.solutes_entries`)."""
    return soil_side.solutes_entries(slot)


def soil_om_entries(slot: str = N_SLOT) -> dict[str, Process]:
    """``soil_om.rate`` and ``soil_om.integr`` of the soil side
    (:func:`~agrijax.models.day_dssat486_soil_n.soil_om_entries`)."""
    return soil_side.soil_om_entries(slot)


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


# ------------------------------------------------------------------------ SOILDYN computed
#: the global paths of the records PS1 and PS2, and the slot's own state
_PS1 = "iface.soil_prop"
_PS2 = "iface.som_mass"
_SD_PORTS = {"soil_prop": _PS1, "som_mass": _PS2, "som_flux": "iface.som_n_flux"}
#: the maize day's entries that read the day's ``SOILPROP`` from the soil forcing's row
#: (``forcing["soil"].soil``); with ``SOILDYN`` computed they read PS1 instead
#: (:data:`~agrijax.iface.contract.dssat_day_n.SOILDYN_PS1_READERS`)
PS1_FORCING_READERS: tuple[str, ...] = (
    "soil_water.albedo",
    "spam.soil_evaporation",
    "water_supply.{slot}.rootwu",
    "spam.xtract",
)


def soil_dyn_entries() -> dict[str, Process]:
    """``soil_dyn.som_rate`` and ``soil_dyn.integr`` of the day with ``SOILDYN`` computed: the two
    registered processes (:func:`~agrijax.processes.soil_dyn.soildyn_som_rate`,
    :func:`~agrijax.processes.soil_dyn.soildyn_integr`) bound at ``soil_dyn`` with PS1
    (``iface.soil_prop``, written), PS2 (``iface.som_mass``, read the next day) and PN5
    (``iface.som_n_flux``: ``somlitc`` read the next day), params ``soil_dyn``
    (:class:`~agrijax.processes.soil_dyn.SoilDynParams`)."""
    return {
        f"soil_dyn.{n}": bind(proc, own="soil_dyn", ports=_SD_PORTS, params="soil_dyn", name=f"soil_dyn.{n}")
        for n, proc in (("som_rate", soildyn_som_rate), ("integr", soildyn_integr))
    }


def bucket_soil_of(record: SoilProperties) -> BucketSoil:
    """The soil row of the soil forcing (:class:`~agrijax.processes.soil_water.bucket.BucketSoil`) that
    the record PS1 ``record`` holds.

    Source: DSSAT-CSM v4.8.6.0 Utilities/ModuleDefs.for (SoilType: the fields of SOILPROP), BSD-3.
    """
    return BucketSoil(
        dlayr=record.dlayr, ds=record.ds, ll=record.ll, dul=record.dul, sat=record.sat, swcn=record.swcn,
        cn=record.cn, swcon=record.swcon,
    )  # fmt: skip


def ps1_soil_view(inner: Process) -> Process:
    """``inner`` (an entry reading the day's ``SOILPROP`` from ``forcing["soil"].soil``) on the soil
    forcing whose row is the record PS1 of the state (``iface.soil_prop``; at RATE yesterday's
    ``SOILDYN`` INTEGR, as ``SPAM`` and ``SOILDYN`` RATE read it): the soil forcing's own row is not
    read. Reads ``inner``'s and PS1; writes ``inner``'s."""
    return soil_side._forcing_view(
        inner,
        key="soil",
        build=lambda s, f: f["soil"].replace(soil=bucket_soil_of(get_path(s, _PS1))),
        state_reads=(_PS1,),
        name=inner.name,
        what="SOILPROP of the record PS1",
    )


# ------------------------------------------------------------------------ assembly
def n_day_processes(
    slot: str = N_SLOT,
    *,
    mesev: str | None = None,
    soil_evaporation: str | Process | SoilEvaporation | None = None,
    nitrogen: bool = True,
    soil_n: str = "computed",
    soilprop: str = "series",
    replace: Mapping[str, Process] | None = None,
) -> dict[str, Process]:
    """``{entry: process}`` of the nitrogen day for crop ``slot`` (feed to
    ``day_dssat486_n(slot, soil_n=soil_n).compile``): the maize day's weather, SOIL, SPAM, ``layers_in``,
    canopy and ledger entries (:func:`~agrijax.models.day_dssat486.day_processes`, with its ``mesev`` /
    ``soil_evaporation`` choice), ROOTWU on the day's soil, the soil side's entries
    (:func:`~agrijax.models.day_dssat486_soil_n.soil_n_processes`: with ``soil_n="replay"`` the soil
    nitrogen replay, forcing ``soil_n``; with ``soil_n="computed"`` the soil modules, params
    ``soil_om``, ``solutes``, ``soil_heat``, forcing ``n_soil`` and ``hourly``; and the two adapters) and
    the crop module of :func:`~agrijax.processes.crop.ceres_maize.n_model.n_crop_entries` (crop params
    ``crop``, forcing ``crop``; the P10 producer's params ``n_supply``). ``replace`` swaps entries as in
    the maize day. With ``nitrogen=False`` the maize day's processes. With ``soilprop="computed"``
    (:func:`day_dssat486_n`) the two ``SOILDYN`` processes (:func:`soil_dyn_entries`, params
    ``soil_dyn``), every reader of the day's ``SOILPROP`` on PS1 (:data:`PS1_FORCING_READERS` through
    :func:`ps1_soil_view`, the soil modules' forcing views) and the publisher of PS2; the crop rows keep
    the static soil (:data:`~agrijax.iface.contract.dssat_day_n.N_CROP_STATIC_SOIL`)."""
    soil_n_form(soil_n)
    computed_sp = form_key(soil_n, soilprop) == "soildyn"
    if not nitrogen:
        if computed_sp:
            raise ValueError("soilprop='computed' needs nitrogen on (SOILDYN reads the computed SoilOrg)")
        return day_processes(slot, mesev=mesev, soil_evaporation=soil_evaporation, replace=replace)
    base = day_processes(slot, mesev=mesev, soil_evaporation=soil_evaporation)
    maize_crop = {f"crops.{slot}.{n}" for n in CROP_ENTRIES}
    procs = {k: v for k, v in base.items() if k not in maize_crop}
    rootwu = f"water_supply.{slot}.rootwu"
    procs[rootwu] = rootwu_day_soil_entry(slot)
    # CERES-Maize reads no PN8, and the maize day has no STEMP of its own: the soil side's runs
    computed = soil_n_form(soil_n) == "computed"
    procs.update(soil_n_processes(slot, soil_n=soil_n, plant_n=False, stemp=computed, soilprop=soilprop))
    if computed_sp:
        procs.update(soil_dyn_entries())
        for e in PS1_FORCING_READERS:  # static loop over the four readers of the soil forcing's row
            k = e.format(slot=slot)
            procs[k] = ps1_soil_view(procs[k])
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
    soil_dyn: SoilDynParams | None = None,
) -> dict[str, Any]:
    """The global params of the nitrogen day for one run: the maize day's
    (:func:`~agrijax.models.day_dssat486.day_params`, same arguments) with the crop's nitrogen
    coefficients (``crop`` as :class:`CeresMaizeNParams`, ``n_coefficients``: ``None`` the DSSAT-CSM
    v4.8.6.0 values; a ``CeresMaizeNParams`` keeps its own) and the P10 producer's params ``n_supply``
    (``nfacto``, default the DSSAT values). The second form (``soil_n="computed"``) needs the soil
    modules' params too (:func:`~agrijax.models.day_dssat486_soil_n.soil_n_params`): ``solutes`` (the
    season's ``SoilNInitial``), ``soil_om`` (``SoilOmInitial``) and ``soil_heat`` (``STEMP``'s site and
    static soil); give all three or none. ``soil_dyn``: the baseline of ``SOILDYN``
    (:class:`~agrijax.processes.soil_dyn.SoilDynParams`), needed by the day with ``SOILDYN`` computed
    (``soilprop="computed"``)."""
    soil = soil_n_params(solutes=solutes, soil_om=soil_om, soil_heat=soil_heat, stemp=True)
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
    out.update(soil)
    if soil_dyn is not None:
        out["soil_dyn"] = soil_dyn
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
    soilprop: str = "series",
) -> dict[str, Any]:
    """The global morning state of the nitrogen day: the maize day's
    (:func:`~agrijax.models.day_dssat486.initial_state`, same arguments) with ``crop`` a
    :class:`CeresMaizeNState` with nitrogen on
    (``CeresMaizeNState.initial(params, 1, nitrogen=True)``: its nitrogen ports' initial records are
    placed at their paths) and the empty state of the P10 producer, and the soil side's morning state
    (:func:`~agrijax.models.day_dssat486_soil_n.soil_n_initial_entries`: P22 with no uptake; with
    ``soil_n="replay"`` the empty state of the soil nitrogen replay and P19 with no mineral nitrogen;
    with ``soil_n="computed"`` the season initialisation of the soil modules, in the reference's order,
    on the global ``params`` and the SEASINIT inputs ``seasinit``). With ``soilprop="computed"`` the
    slot's state is ``SOILDYN``'s SEASINIT on ``params["soil_dyn"]``
    (:func:`~agrijax.processes.soil_dyn.initial`, with ``SomLit_init`` and the carbon of PN5 those of the
    ``SoilOrg`` initialisation, the values the first RATE and INTEGR calls read), PS1 its record and PS2
    ``SomLit`` of that initialisation; the bucket's ``soil_prop`` must be that record. Raises for another
    crop count than one and for a crop state without the nitrogen leaf."""
    if crop.n is None or crop.tissue_n_out is None:
        raise ValueError("the nitrogen day needs CeresMaizeNState.initial(params, 1, nitrogen=True)")
    n_crop = int(crop.growth.lai.shape[-1])
    check_one_crop(n_crop)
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
    dt = sw.dtype
    entries: dict[str, Any] = {
        p["crop_n"]: crop.n_in,
        # the crop's port records it writes; P20 and PN7 are placed by the soil side
        **{
            path.format(slot=slot): getattr(crop, name)
            for name, path in CROP_N_PORTS.items()
            if name not in ("soil_n_in", "soil_n_conc_in")
        },
        p["n_supply"]: detach(CeresNfactoState.initial(n_crop, dt)),
    }
    entries.update(
        soil_n_initial_entries(
            out,
            slot=slot,
            soil_n=soil_n,
            sw=sw,
            n_crop=n_crop,
            plant_n=False,
            stemp=soil_n_form(soil_n) == "computed",
            params=params,
            seasinit=seasinit,
        )
    )
    out = insert_paths(out, entries)
    if form_key(soil_n, soilprop) == "soildyn":
        out = _soildyn_initial(out, params)
    return out


def _soildyn_initial(state: dict[str, Any], params: Mapping[str, Any] | None) -> dict[str, Any]:
    """The morning state with ``SOILDYN``'s SEASINIT (:func:`n_initial_state`): the slot's state, PS1
    and PS2.

    Source: DSSAT-CSM v4.8.6.0 Soil/SoilUtilities/SOILDYN.for:974-1014 (SEASINIT), 1026-1049 (the first
    RATE call's SomLit_init), CSM_Main/LAND.for:239 (SOIL SEASINIT), BSD-3.
    """
    sp = None if params is None else params.get("soil_dyn")
    if not isinstance(sp, SoilDynParams):
        raise ValueError(
            "soilprop='computed' needs params['soil_dyn'] (SoilDynParams, the baseline of SOILDYN)"
        )
    om = get_path(state, "soil_om")
    flux = get_path(state, "iface.som_n_flux")
    sd = soil_dyn_initial(sp, om.somlit, flux.somlitc)
    state = set_path(state, "soil_dyn", detach(sd))
    state = set_path(state, _PS1, sd.soil_prop)
    return insert_paths(state, {_PS2: SomMass(somlit=jnp.asarray(om.somlit))})


def n_day_outputs(slot: str = N_SLOT, *, soil_n: str = "computed", soilprop: str = "series") -> Any:
    """The daily outputs of the nitrogen day: the maize day's
    (:func:`~agrijax.models.day_dssat486.day_outputs`), the crop's ``mdate``, its plant nitrogen
    output quantities (:func:`~agrijax.processes.crop.ceres_maize.n_tissue.n_readouts`: ``wtnup``,
    ``wtncan``, ``wtnsd``, ``pcnveg`` ... [g N m-2, %]), the day's nitrogen factors P10 (``nstres``,
    ``agefac``, ``ndef3``, ``npool``) and ``nfac`` (PN6), and the soil side's
    (:func:`~agrijax.models.day_dssat486_soil_n.soil_n_outputs`: the uptake P21, the root senescence
    P18, the soil mineral nitrogen P19 and on the crop layers P20; with ``soil_n="computed"`` the soil
    modules at the end of the day); with ``soilprop="computed"`` also the record PS1 at the end of the
    day (``soil_prop``, :class:`~agrijax.iface.soil_prop.SoilProperties`)."""
    soil_n_form(soil_n)
    computed_sp = form_key(soil_n, soilprop) == "soildyn"
    p = _p(slot)
    base = day_outputs(slot)

    def outputs(state: Any, params: Any, forcing_t: Any) -> dict[str, Any]:
        out = dict(base(state, params, forcing_t))
        crop = get_path(state, p["crop"])
        coef = get_path(params, "crop").n_coef()
        cn = get_path(state, p["crop_n"])
        out.update(n_readouts(crop, coef))
        out.update(
            mdate=crop.phen.mdate,
            nstres=cn.nstres,
            agefac=cn.agefac,
            ndef3=cn.ndef3,
            npool=cn.npool,
            nfac=get_path(state, f"iface.crop_nfac.{slot}").nfac,
        )
        out.update(soil_n_outputs(state, slot=slot, soil_n=soil_n))
        if computed_sp:
            out["soil_prop"] = get_path(state, _PS1)
        return out

    return outputs
