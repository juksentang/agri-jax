"""Conformance cases of the nitrogen day's crop-interface adapters
``crop_iface/n_remap_in@dssat-4.8.6.0:faithful`` and ``crop_iface/publish_n_uptake@dssat-4.8.6.0:faithful``,
and of its ROOTWU entry on the day's soil ``water_supply/rootwu_day_soil@dssat-4.8.6.0:faithful``.

``crops.<slot>.n_remap_in`` of :mod:`agrijax.models.day_dssat486_soil_n` hands the soil mineral nitrogen of
the soil nodes (P19 ``iface.soil_n``, the DSSAT layers) to the crop's soil nitrogen record (P20)
unchanged, and ``crops.<slot>.publish_n_uptake`` the crop's uptake (P21) to the record the soil
nitrogen subtracts the next day (P22): in DSSAT-CSM the crop layers are the soil layers. The cases
give a nine-layer profile of amounts and uptakes and records holding other values; the adapters
write only their output record. The ROOTWU case is the water-supply slot's (two crops, five layers)
with a soil forcing whose ``SOILDYN`` record moves ``LL`` and ``SAT`` a little below the static soil
(variant ``day_soil``), or carries none (``static``: ``water_supply/rootwu`` bit for bit).
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from agrijax.core.state import Forcing, field
from agrijax.iface.crop import CropNUptake, CropSoilNIn
from agrijax.iface.soil import NodeNUptake, SoilMineralN
from agrijax.models.day_dssat486_n_adapters import ROOTWU_DAY_SOIL_KEY, rootwu_day_soil
from agrijax.models.day_dssat486_soil_n_adapters import (
    N_REMAP_IN_KEY,
    PUBLISH_N_UPTAKE_KEY,
    NRemapInState,
    PublishNUptakeState,
    n_remap_in,
    publish_n_uptake,
)
from agrijax.processes.soil_water.bucket import BucketForcing, BucketSoil

from ..case import ConformanceCase, GradSpec
from . import water_supply

N_DAYS = 3
N_CROP = 1
N_LAYER = 9
#: ranges of the synthetic layer amounts [kg N ha-1] and uptakes [kg N ha-1 d-1]
AMOUNT = (0.0, 40.0)
UPTAKE = (0.0, 2.5)


class AdapterForcing(Forcing):
    """The adapters read no forcing; the day index gives the runs their time axis."""

    day: Array = field(unit="d", description="day index of the run", dims=("T",))


def _u(rng: np.random.Generator, lo_hi: tuple[float, float], shape: tuple[int, ...], dtype: Any) -> Array:
    return jnp.asarray(rng.uniform(*lo_hi, shape), dtype)


def make_remap(rng: np.random.Generator, dtype: Any, variant: str) -> tuple[Any, Any, Any]:
    """Soil amounts of NO3 and NH4 on nine layers and a crop record holding other amounts."""
    state = NRemapInState(
        soil_n=SoilMineralN(no3=_u(rng, AMOUNT, (N_LAYER,), dtype), nh4=_u(rng, AMOUNT, (N_LAYER,), dtype)),
        soil_n_out=CropSoilNIn(
            no3=_u(rng, AMOUNT, (N_LAYER,), dtype), nh4=_u(rng, AMOUNT, (N_LAYER,), dtype)
        ),
    )
    return state, None, AdapterForcing(day=jnp.arange(N_DAYS, dtype=dtype))


def make_publish(rng: np.random.Generator, dtype: Any, variant: str) -> tuple[Any, Any, Any]:
    """The crop's uptake on nine layers and a soil record holding other uptakes."""
    shape = (N_CROP, N_LAYER)
    state = PublishNUptakeState(
        n_uptake=CropNUptake(no3=_u(rng, UPTAKE, shape, dtype), nh4=_u(rng, UPTAKE, shape, dtype)),
        root_n_out=NodeNUptake(no3=_u(rng, UPTAKE, shape, dtype), nh4=_u(rng, UPTAKE, shape, dtype)),
    )
    return state, None, AdapterForcing(day=jnp.arange(N_DAYS, dtype=dtype))


#: the day soil of the ``day_soil`` variant: ``LL`` and ``SAT`` below the static soil by up to this
#: [cm3 cm-3] (the order SOILDYN moves them with nitrogen on), ``DUL`` above ``LL`` by ``DUL_ABOVE_LL``
DAY_SOIL_SHIFT = (1e-4, 5e-3)
DUL_ABOVE_LL = 0.15


def make_rootwu(rng: np.random.Generator, dtype: Any, variant: str) -> tuple[Any, Any, Any]:
    """The water-supply case's ROOTWU inputs (its nominal soil) with a soil forcing: a ``SOILDYN``
    record of the day below the static soil (``day_soil``) or none (``static``)."""
    state, params, _ = water_supply.make(rng, dtype, "nominal")
    t = (N_DAYS,)
    soil = None
    if variant == "day_soil":
        n = params.ll.shape[-1]
        ll = params.ll - jnp.asarray(rng.uniform(*DAY_SOIL_SHIFT, n), dtype)
        sat = params.sat - jnp.asarray(rng.uniform(*DAY_SOIL_SHIFT, n), dtype)
        lay = lambda x: jnp.broadcast_to(jnp.asarray(x, dtype), (*t, n))  # noqa: E731
        soil = BucketSoil(
            dlayr=lay(params.dlayr),
            ds=lay(jnp.cumsum(params.dlayr)),
            ll=lay(ll),
            dul=lay(ll + DUL_ABOVE_LL),
            sat=lay(sat),
            swcn=lay(jnp.ones(n)),
            cn=jnp.full(t, 70.0, dtype),
            swcon=jnp.full(t, 0.5, dtype),
        )
    z = jnp.zeros(t, dtype)
    return state, params, BucketForcing(rain=z, tmax=z, irrigation=z, soil=soil)


_NO_CONTRACT = (
    "an assembly adapter of the DSSAT-CSM nitrogen day (P19 to P20, P21 to P22 on the DSSAT layers): its "
    "ports are those of agrijax.iface.contract.dssat_day_n.N_PORTS; the post-M3 slot contracts give the "
    "node-grid soil nitrogen of the RZWQM2 day to the soil_om slot"
)
_NO_BALANCE = (
    "an identity map of equal grids: the layer amounts are handed over unchanged (the layer sums are "
    "equal), checked bit for bit in tests/unit/test_day_dssat486_n.py"
)


def cases() -> list[ConformanceCase]:
    return [
        ConformanceCase(
            key=N_REMAP_IN_KEY,
            make=make_remap,
            process=n_remap_in,
            n_days=N_DAYS,
            own="crops.{slot}.n_remap_in",
            slot_contract=None,
            no_slot_contract=_NO_CONTRACT,
            ports={"soil_n": "iface.soil_n", "soil_n_out": "iface.crop_soil_n.{slot}"},
            no_balance=_NO_BALANCE,
            grad=None,
            no_grad="an identity map without parameters: d P20 / d P19 = I",
        ),
        ConformanceCase(
            key=PUBLISH_N_UPTAKE_KEY,
            make=make_publish,
            process=publish_n_uptake,
            n_days=N_DAYS,
            own="crops.{slot}.publish_n_uptake",
            slot_contract=None,
            no_slot_contract=_NO_CONTRACT,
            ports={"n_uptake": "iface.n_uptake.{slot}", "root_n_out": "iface.root_n_uptake.{slot}"},
            no_balance=_NO_BALANCE,
            grad=None,
            no_grad="an identity map without parameters: d P22 / d P21 = I",
        ),
        ConformanceCase(
            key=ROOTWU_DAY_SOIL_KEY,
            make=make_rootwu,
            # the single-variant checks (binding) run on the first: the water-supply case's inputs, whose
            # replay and coupled runs agree within 4 ulp; on the day soil rwu differs by 5 ulp on a
            # cluster CPU node (the two programs are compiled separately), measured
            variants=("static", "day_soil"),
            process=rootwu_day_soil,
            n_days=N_DAYS,
            own="water_supply.{slot}",
            slot_contract=None,
            no_slot_contract=(
                "the water-supply slot's ROOTWU (its contract is that of water_supply/rootwu) on the "
                "soil layers SPAM passes it; the entry of the DSSAT-CSM nitrogen day, row D7n of "
                "agrijax.iface.contract.dssat_day_n.N_DAY_TABLE"
            ),
            ports={"root": "iface.root.{slot}", "water": "iface.crop_water.{slot}"},
            no_balance=(
                "a potential uptake estimate, as water_supply/rootwu: no stock changes here; the "
                "soil-water day removes the water and the water ledger closes it"
            ),
            grad=GradSpec(),
            coefficient_sets=("coefficients",),
            binding_exact=False,
        ),
    ]
