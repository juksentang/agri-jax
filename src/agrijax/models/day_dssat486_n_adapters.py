"""The process of the DSSAT-CSM v4.8.6.0 days' ROOTWU entry on the day's soil (row D7 of the maize
day, row D7n of the nitrogen day), and the names of the soil nitrogen half's adapters and forcing
views, which live in :mod:`agrijax.models.day_dssat486_soil_n_adapters` and are re-exported here for
the modules, tests and users that import them from this module.

``water_supply.<slot>.rootwu`` of the maize day and of the nitrogen day (:data:`rootwu_day_soil`,
rows D7 and D7n) is ``ROOTWU`` (:func:`~agrijax.processes.water_supply.rootwu_supply`) on the layers
``DLAYR``, ``LL``, ``SAT`` of the day's ``SOILPROP`` when the soil forcing replays ``SOILDYN``: ``SPAM``
passes ``ROOTWU`` the ``SOILPROP`` that the previous day's ``SOILDYN`` INTEGR left, which moves with
the soil organic matter (on 16 of the 72 nitrogen-off reference runs, and with nitrogen on). Kept
apart from the day modules so that the conformance kit's lint, which checks every function of the
process module as a kernel, covers it; an unregistered assembly adapter, like
:mod:`agrijax.models.day_dssat486_adapters`.
"""

from __future__ import annotations

import equinox as eqx

from agrijax.core.process import process
from agrijax.models.day_dssat486_soil_n_adapters import (
    N_REMAP_IN_KEY,
    PUBLISH_N_UPTAKE_KEY,
    SOLUTES_FORCING_SOURCES,
    NRemapInState,
    NSoilForcing,
    NSoilSeasinit,
    PublishNUptakeState,
    n_remap_in,
    publish_n_uptake,
    soil_om_day_forcing,
    solutes_day_forcing,
    solutes_forcing_reads,
    stemp_day_forcing,
    stemp_seasinit_weather,
    stemp_tav_tamp,
)
from agrijax.processes.soil_water.bucket import BucketForcing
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

#: registry key of the ``water_supply.<slot>.rootwu`` of the maize and nitrogen days (not registered:
#: ``water_supply/rootwu`` with the soil it is passed)
ROOTWU_DAY_SOIL_KEY = "water_supply/rootwu_day_soil@dssat-4.8.6.0:faithful"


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
