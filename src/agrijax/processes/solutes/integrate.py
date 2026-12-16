"""``SoilNi`` INTEGR of DSSAT-CSM v4.8.6.0: the entry ``solutes.integr``.

After the soil water (``WATBAL`` INTEGR) and today's ``SOILDYN`` INTEGR, ``SoilNi`` INTEGR
(``S/Inorganic_N/SOILNI.for:888-999``):

1. the oxidation layer's INTEGR call (``:903-908``; :mod:`.oxlayer`): ``OXU``, ``OXH4``, ``OXN3`` plus
   the day's ``DLTOX*``, which are set to 0 (it reads no forcing);
2. ``SNO3 += DLTSNO3``, ``SNH4 += DLTSNH4``, ``UREA += DLTUREA``; ``NO3 = SNO3 KG2PPM``, ``NH4 = SNH4
   KG2PPM`` with the phase-``soil_integr`` ``KG2PPM`` (``:912-929``);
3. ``NCHECK_inorg`` sets negative pools to 0 (``:932-933``);
4. the day's mineralisation and immobilisation (``MNR``, ``IMM`` of the surface layer and the soil
   layers) and the day's nitrification, N2O of the nitrification and NO are added to the season
   totals (``:936-971``).

It writes P19 (``iface.soil_n``: ``SNO3``, ``SNH4``) and PN7 (``iface.soil_n_conc``: ``NO3``, ``NH4``,
``KG2PPM``), which the crop reads the same day and ``SoilOrg`` the next, and keeps the day's
``KG2PPM`` as its own carried state (``kg2ppm``): ``SOILDYN`` sets it only at RUNINIT, SEASINIT and
INTEGR (``S/SoilUtilities/SOILDYN.for:742, 997, 1368``), so tomorrow's ``SoilNi`` RATE reads this one.

Source: DSSAT-CSM v4.8.6.0 Soil/Inorganic_N/SOILNI.for:888-999, NCHECK_inorg.for (BSD-3).
"""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax.numpy as jnp

from agrijax.core.process import process
from agrijax.iface.nitrogen import SoilNConc
from agrijax.iface.soil import SoilMineralN

from .init import ncheck_inorg
from .oxlayer import OxCarry, oxlayer_integr
from .state import SolutesParams, SolutesState

__all__ = ["INTEGR_FORCING", "INTEGR_READS", "INTEGR_WRITES", "soilni_integr"]

#: the forcing fields ``solutes.integr`` reads
INTEGR_FORCING: tuple[str, ...] = ("kg2ppm_integr",)
#: the state paths ``solutes.integr`` reads
INTEGR_READS: tuple[str, ...] = (
    "sno3", "snh4", "urea", "dltsno3", "dltsnh4", "dlturea", "tnitrify", "n2o_nitrif", "tnofluxd",
    "cminern", "cimmobn", "cnitrify", "cn2onitrif", "cnoflux", "som_flux.mnr", "som_flux.imm", "oxu", "oxh4",
    "oxn3", "dltoxu", "dltoxh4", "dltoxn3",
)  # fmt: skip
#: the state paths ``solutes.integr`` writes
INTEGR_WRITES: tuple[str, ...] = (
    "sno3", "snh4", "urea", "dltsno3", "dltsnh4", "dlturea", "ncheck_gain", "cminern", "cimmobn",
    "cnitrify", "cn2onitrif", "cnoflux", "soil_n", "soil_n_conc", "oxu", "oxh4", "oxn3", "dltoxu", "dltoxh4",
    "dltoxn3", "kg2ppm",
)  # fmt: skip


@process(
    reads=INTEGR_READS,
    writes=INTEGR_WRITES,
    source="DSSAT-CSM v4.8.6.0 Soil/Inorganic_N/SOILNI.for INTEGR, NCHECK_inorg.for (BSD-3)",
    fortran_name="SoilNi",
    key="solutes/soilni_integr@dssat-4.8.6.0:faithful",
    provenance="translated_bsd3",
    grid="dssat_layers",
    ref_build=(
        "dscsm048 v4.8.6.0 (gfortran, instrumented build that dumps the SoilNi entry and exit values; "
        "its printed outputs equal those of the plain build)"
    ),
    sources=(
        ("oxidation layer INTEGR", "Soil/Inorganic_N/SOILNI.for:903-908; OXLAYER.for:437-465"),
        ("pools plus the day's rates, concentrations", "Soil/Inorganic_N/SOILNI.for:912-929"),
        ("negative pools to 0", "Soil/Inorganic_N/NCHECK_inorg.for:35-65; SOILNI.for:932-933"),
        ("season totals", "Soil/Inorganic_N/SOILNI.for:936-971"),
        ("KG2PPM of today's SOILDYN INTEGR, read by the next RATE", "Soil/SoilUtilities/SOILDYN.for:1368"),
    ),
    deviates=(
        (
            "the season totals add the day's sum, not layer by layer (REAL*4 rounding of the totals)",
            "the kernel runs in the precision of its inputs; the totals are outputs, not state of a rate",
            "tests/integration/test_solutes_integr_dssat.py tolerances",
        ),
    ),
)
def soilni_integr(state: SolutesState, params: SolutesParams, forcing_t: Any) -> SolutesState:
    """``SoilNi`` INTEGR (forcing fields read: :data:`INTEGR_FORCING`).

    Source: DSSAT-CSM v4.8.6.0 Soil/Inorganic_N/SOILNI.for:888-971 (BSD-3).
    """
    del params
    dt = state.sno3.dtype
    kg2ppm = jnp.asarray(forcing_t.kg2ppm_integr, dt)
    ox = oxlayer_integr(OxCarry(*(getattr(state, k) for k in OxCarry._fields)))
    dltsno3, dltsnh4, dlturea = state.dltsno3, state.dltsnh4, state.dlturea
    chk = ncheck_inorg(state.sno3 + dltsno3, state.snh4 + dltsnh4, state.urea + dlturea)
    no3 = chk.sno3 * kg2ppm
    nh4 = chk.snh4 * kg2ppm
    mnr = jnp.asarray(state.som_flux.mnr, dt)
    imm = jnp.asarray(state.som_flux.imm, dt)
    new = dict(
        sno3=chk.sno3, snh4=chk.snh4, urea=chk.urea, dltsno3=dltsno3, dltsnh4=dltsnh4, dlturea=dlturea,
        ncheck_gain=chk.gain, cminern=state.cminern + jnp.sum(mnr), cimmobn=state.cimmobn + jnp.sum(imm),
        cnitrify=state.cnitrify + state.tnitrify, cn2onitrif=state.cn2onitrif + jnp.sum(state.n2o_nitrif),
        cnoflux=state.cnoflux + state.tnofluxd,
        soil_n=SoilMineralN(no3=chk.sno3, nh4=chk.snh4),
        soil_n_conc=SoilNConc(no3_ppm=no3, nh4_ppm=nh4, kg2ppm=kg2ppm), oxu=ox.oxu, oxh4=ox.oxh4,
        oxn3=ox.oxn3, dltoxu=ox.dltoxu, dltoxh4=ox.dltoxh4, dltoxn3=ox.dltoxn3, kg2ppm=kg2ppm,
    )  # fmt: skip
    names = tuple(new)
    return eqx.tree_at(lambda s: tuple(getattr(s, k) for k in names), state, tuple(new.values()))
