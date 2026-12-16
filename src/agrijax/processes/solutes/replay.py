"""Replay producer of the soil mineral nitrogen ports (P19 and PN7): a reference run's soil nitrogen
after its soil INTEGR, from a forcing series.

The module state holds only its output ports: ``soil_n_out`` (P19,
:class:`~agrijax.iface.soil.SoilMineralN`, ``iface.soil_n``: ``SNO3``, ``SNH4`` [kg N ha-1] by
layer) and ``soil_n_conc_out`` (PN7, :class:`~agrijax.iface.nitrogen.SoilNConc`,
``iface.soil_n_conc``: ``NO3``, ``NH4`` [ppm] and ``KG2PPM`` by layer). The forcing carries the
reference run's daily values of all five after the day's ``SoilNi`` INTEGR, so the crop reads the
concentrations the reference formed (``NO3 = SNO3 KG2PPM``), not a recomputation. In the DSSAT
nitrogen day the nodes of P19 are the DSSAT layers. Reading the series from a reference run is the
caller's job (io), not this module's. The computed producer of both ports is the soil nitrogen
module's INTEGR entry; swapping them changes only the producer.

``kg2ppm`` is the ``KG2PPM`` of the nitrogen-on reference run (``10 / (BD DLAYR)`` of its soil
layers): with the soil organic matter simulated, the layer bulk density and thickness change with
the organic matter (Soil/SoilUtilities/SOILDYN.for:1052-1121: ``DLAYR_SOM`` :1101, ``BD_SOM`` and
its limits :1113-1121; applied at INTEGR :1340-1368), so it is replayed from that run, not formed
from the static soil. The crop reads only ``kg2ppm`` of PN7 and forms its concentrations from P19's amounts
on its layers (P20).
"""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array

from agrijax.core.ports import port
from agrijax.core.process import process
from agrijax.core.state import Forcing, State, field
from agrijax.iface.nitrogen import SoilNConc
from agrijax.iface.soil import SoilMineralN

__all__ = ["SoilNReplayForcing", "SoilNReplayState", "soil_n_replay"]

_TN = ("T", "n_node")
_TL = ("T", "n_layer")


class SoilNReplayForcing(Forcing):
    """The daily soil mineral nitrogen to replay (time axis first; layers padded to a static count)."""

    sno3: Array = field(
        unit="kg ha-1",
        description="replay: nitrate nitrogen of each layer after the soil INTEGR",
        fortran_name="SNO3",
        dims=_TN,
    )
    snh4: Array = field(
        unit="kg ha-1",
        description="replay: ammonium nitrogen of each layer after the soil INTEGR",
        fortran_name="SNH4",
        dims=_TN,
    )
    no3_ppm: Array = field(
        unit="mg kg-1",
        description="replay: nitrate concentration of each layer",
        fortran_name="NO3",
        dims=_TL,
    )
    nh4_ppm: Array = field(
        unit="mg kg-1",
        description="replay: ammonium concentration of each layer",
        fortran_name="NH4",
        dims=_TL,
    )
    kg2ppm: Array = field(
        unit="mg kg-1 ha kg-1",
        description="replay: conversion of an amount to a concentration in each layer",
        fortran_name="KG2PPM",
        dims=_TL,
    )


class SoilNReplayState(State):
    """State of the replay producer: only its output ports."""

    soil_n_out: SoilMineralN = port(description="soil mineral nitrogen written each day (P19)")
    soil_n_conc_out: SoilNConc = port(
        description="soil mineral nitrogen concentrations written each day (PN7)"
    )

    @classmethod
    def initial(cls, n_layer: int, dtype: Any = None) -> SoilNReplayState:
        """The producer with its records filled (no mineral nitrogen), for a run without binding."""
        return cls(
            soil_n_out=SoilMineralN.zeros(n_layer, dtype), soil_n_conc_out=SoilNConc.zeros(n_layer, dtype)
        )


@process(
    reads=(),
    writes=("soil_n_out", "soil_n_conc_out"),
    source="replay of a reference run's soil mineral nitrogen after its soil INTEGR (ports P19, PN7)",
    fortran_name="",
    key="solutes/forcing_replay@none:replay",
    provenance="equations_only",
    grid="dssat_layers",
    sources=(
        (
            "soil SNO3, SNH4 [kg N ha-1], NO3, NH4 [ppm] and KG2PPM copied from the forcing",
            "ports P19 (iface.soil_n) and PN7 (iface.soil_n_conc): the soil nitrogen the DSSAT-CSM crop "
            "reads after the day's soil INTEGR (CSM_Main/LAND.for order)",
        ),
    ),
    deviates=(),
)
def soil_n_replay(state: SoilNReplayState, params: Any, forcing_t: SoilNReplayForcing) -> SoilNReplayState:
    """Write ``soil_n_out`` (``no3``, ``nh4`` = today's ``SNO3``, ``SNH4``) and ``soil_n_conc_out``
    (``no3_ppm``, ``nh4_ppm``, ``kg2ppm``) from the forcing, in the records' dtypes. Forcing read:
    ``sno3``, ``snh4``, ``no3_ppm``, ``nh4_ppm``, ``kg2ppm``.

    Source: replay of the reference run's soil nitrogen through ports P19 and PN7.
    """
    f = forcing_t
    a, b = state.soil_n_out, state.soil_n_conc_out
    soil_n = SoilMineralN(no3=jnp.asarray(f.sno3, a.no3.dtype), nh4=jnp.asarray(f.snh4, a.nh4.dtype))
    conc = SoilNConc(
        no3_ppm=jnp.asarray(f.no3_ppm, b.no3_ppm.dtype),
        nh4_ppm=jnp.asarray(f.nh4_ppm, b.nh4_ppm.dtype),
        kg2ppm=jnp.asarray(f.kg2ppm, b.kg2ppm.dtype),
    )
    return eqx.tree_at(lambda s: (s.soil_n_out, s.soil_n_conc_out), state, (soil_n, conc))
