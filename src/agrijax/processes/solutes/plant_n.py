"""Plant-available mineral nitrogen at the soil nitrogen RATE (record PN8,
:class:`~agrijax.iface.nitrogen.SoilNPlant`): ``SoilNi``'s pseudo-integration of the day's nitrate and
ammonium for the plant RATE call.

``SoilNi`` RATE, after subtracting yesterday's uptake (``SOILNI.for:351-352``) and forming the day's
changes ``DLTSNO3``/``DLTSNH4``, ends with (``SOILNI.for:873-876``)::

    DO L = 1, NLAYR
      NO3_plant(L) = (SNO3(L) + DLTSNO3(L)) * KG2PPM(L)
      NH4_plant(L) = (SNH4(L) + DLTSNH4(L)) * KG2PPM(L)
    ENDDO

and ``LAND`` hands ``NO3_plant``, ``NH4_plant`` to ``PLANT`` at RATE (``CSM_Main/LAND.for:342``). This
process forms the same values from the solutes state that ``solutes.rate`` leaves (its ``sno3``,
``snh4`` after the uptake, ``dltsno3``, ``dltsnh4`` and the carried ``kg2ppm`` it used) and writes them
to PN8. It runs right after ``solutes.rate`` and before ``solutes.integr`` (which replaces ``kg2ppm``),
and only in a day whose crop reads PN8 at RATE.

It is not registered (built with a call, like the day's adapters): it adds nothing to the registry of
an assembly that does not use it.

Source: DSSAT-CSM v4.8.6.0 Soil/Inorganic_N/SOILNI.for:873-876, :998-999 (``NO3_plant = NO3`` at
SEASINIT and INTEGR), CSM_Main/LAND.for:342, BSD-3 (Copyright 1998-2026 DSSAT Foundation, University of
Florida, International Fertilizer Development Center).
"""

from __future__ import annotations

from typing import Any

import equinox as eqx
from jaxtyping import Array

from agrijax.core.ports import port
from agrijax.core.process import process
from agrijax.core.state import State, field
from agrijax.iface.nitrogen import SoilNPlant

__all__ = ["PLANT_N_KEY", "PLANT_N_READS", "SoilNPlantState", "solutes_plant_n"]

#: registry key of the process (not registered)
PLANT_N_KEY = "solutes/plant_n@dssat-4.8.6.0:faithful"
#: the fields of ``solutes``' state the process reads
PLANT_N_READS: tuple[str, ...] = ("sno3", "snh4", "dltsno3", "dltsnh4", "kg2ppm")

_L = ("n_layer",)
_LAYERS = "dssat_layers"


class SoilNPlantState(State):
    """What ``solutes.plant_n`` reads from ``solutes`` after its RATE, and its record PN8."""

    sno3: Array = field(
        unit="kg ha-1", description="nitrate nitrogen of each layer after the day's uptake (RATE)",
        fortran_name="SNO3", dims=_L, grid=_LAYERS,
    )  # fmt: skip
    snh4: Array = field(
        unit="kg ha-1", description="ammonium nitrogen of each layer after the day's uptake (RATE)",
        fortran_name="SNH4", dims=_L, grid=_LAYERS,
    )  # fmt: skip
    dltsno3: Array = field(
        unit="kg ha-1 d-1", description="the day's change of SNO3 (RATE)", fortran_name="DLTSNO3",
        dims=_L, grid=_LAYERS,
    )  # fmt: skip
    dltsnh4: Array = field(
        unit="kg ha-1 d-1", description="the day's change of SNH4 (RATE)", fortran_name="DLTSNH4",
        dims=_L, grid=_LAYERS,
    )  # fmt: skip
    kg2ppm: Array = field(
        unit="mg kg-1 ha kg-1", description="kg ha-1 to mg kg-1 of each layer as the RATE used it",
        fortran_name="KG2PPM", dims=_L, grid=_LAYERS,
    )  # fmt: skip
    plant_out: SoilNPlant = port(description="plant-available mineral nitrogen at RATE (PN8): written")


def _plant_n(state: SoilNPlantState, params: Any, forcing_t: Any) -> SoilNPlantState:
    """``NO3_plant = (SNO3 + DLTSNO3) KG2PPM``, ``NH4_plant = (SNH4 + DLTSNH4) KG2PPM`` of each layer.

    Source: DSSAT-CSM v4.8.6.0 Soil/Inorganic_N/SOILNI.for:873-876, BSD-3.
    """
    old = state.plant_out
    no3 = (state.sno3 + state.dltsno3) * state.kg2ppm
    nh4 = (state.snh4 + state.dltsnh4) * state.kg2ppm
    new = SoilNPlant(
        no3_plant_ppm=no3.astype(old.no3_plant_ppm.dtype), nh4_plant_ppm=nh4.astype(old.nh4_plant_ppm.dtype)
    )
    return eqx.tree_at(lambda s: s.plant_out, state, new)


#: the process, unregistered (bound by a day whose crop reads PN8 as the entry ``solutes.plant_n``)
solutes_plant_n = process(
    _plant_n,
    name="solutes_plant_n",
    reads=PLANT_N_READS,
    writes=("plant_out",),
    source="DSSAT-CSM v4.8.6.0 Soil/Inorganic_N/SOILNI.for:873-876 (NO3_plant, NH4_plant; BSD-3)",
    fortran_name="NO3_plant",
    key=PLANT_N_KEY,
    register=False,
    provenance="translated_bsd3",
    grid="dssat_layers",
    ref_build="dscsm048 v4.8.6.0 (build486)",
    sources=(("the plant-available nitrate and ammonium at RATE", "Soil/Inorganic_N/SOILNI.for:873-876"),),
    deviates=(),
)
