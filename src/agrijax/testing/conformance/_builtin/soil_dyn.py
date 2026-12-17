"""Conformance cases of the soil-dynamics slot of a DSSAT day: ``SOILDYN`` without tillage
(``processes/soil_dyn``): ``soil_dyn/som_rate`` and ``soil_dyn/integr`` ``@dssat-4.8.6.0:faithful``.

Synthetic soil on six DSSAT layers and two padded layers (``dlayr = 0``), the season start of
:func:`~agrijax.processes.soil_dyn.initial` on a season-start organic matter ``SomLit_init`` of
2e4-5e4 kg ha-1 a layer, and the organic matter of the day (PS2 ``som_mass``): layers 1, 2, 4 and 6
have gained 40-400 kg ha-1 (the ``dSOM >= 0.01`` branch), layers 3 and 5 have lost 5-50 kg ha-1
(reset to the baseline); layers 1 and 4 coarse. The carbon of the day before (PN5 ``som_flux``) is
0.4-0.6 of the organic matter. No forcing. Variants: ``nominal``; ``clamp`` (layer 2 with its
baseline ``DUL`` above ``SAT`` and layer 5 with ``LL`` above ``DUL``: the two protections of INTEGR,
which no reference run reaches); ``off`` (``MEINF = N``: the block of RATE does not run). The ``BD``
limits are reached by a gain of three times the organic matter (``limits``, checked for finite
gradients only: a limit is a kink of the bulk density).
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np

from agrijax.processes.soil_dyn import process as _process  # noqa: F401  (registers the processes)
from agrijax.processes.soil_dyn.coefficients import SOILDYN_COEFFICIENTS
from agrijax.processes.soil_dyn.state import SoilDynParams, SomMass, initial

from ..case import ConformanceCase, GradSpec

N_DAYS = 3
DLAYR = np.array([5.0, 10.0, 15.0, 15.0, 30.0, 30.0, 0.0, 0.0])
DS = np.where(DLAYR > 0, np.cumsum(DLAYR), 0.0)
NL = DLAYR.size
ACT = DLAYR > 0
#: the day's organic matter relative to the season start: + a gain, - a loss (kg ha-1), per layer
GAIN = np.array([1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 0.0, 0.0])
COARSE = np.array([True, False, False, True, False, False, False, False])

NO_SLOT_CONTRACT = (
    "SOILDYN is the DSSAT day's soil-property module on the DSSAT layers; the RZWQM2 slot contracts "
    "have no such slot. Its ports PS1 (iface.soil_prop) and PS2 (iface.som_mass) are declared as data in "
    "agrijax.iface.soil_prop and enter the contract table of each DSSAT day with the unit that binds "
    "them there"
)
_UNITS = (
    "PS1 (iface.soil_prop), PS2 (iface.som_mass) and PN5 (iface.som_n_flux) are not ports of the coupling "
    "contract yet (the day contract tables add them); every field's unit is checked"
)


def make(rng: np.random.Generator, dtype: Any, variant: str) -> tuple[Any, Any, Any]:
    """The season-start state with its ports filled and the parameters (no forcing)."""
    a = lambda x: jnp.asarray(np.asarray(x, dtype=float), dtype)  # noqa: E731
    L = lambda x: np.where(ACT, x, 0.0)  # noqa: E731
    bd = L(rng.uniform(1.25, 1.55, NL))
    ll = L(rng.uniform(0.06, 0.12, NL))
    dul = L(ll + rng.uniform(0.12, 0.2, NL))
    sat = L(dul + rng.uniform(0.08, 0.15, NL))
    if variant == "clamp":
        dul[1] = sat[1] + 0.02  # DUL above SAT: SAT = DUL + 0.01 at the first INTEGR
        ll[4] = dul[4] + 0.03  # LL above DUL: LL = DUL - 0.01
    params = SoilDynParams(
        dlayr_init=a(DLAYR), ds_init=a(DS), ll_init=a(ll), dul_init=a(dul), sat_init=a(sat),
        swcn_init=a(L(rng.uniform(0.2, 2.0, NL))), bd_init=a(bd), oc_init=a(L(np.linspace(1.6, 0.2, NL))),
        cn_init=a(72.0), swcon=a(0.4), coarse=jnp.asarray(COARSE), meinf="N" if variant == "off" else "R",
        coefficients=SOILDYN_COEFFICIENTS.as_arrays(dtype),
    )  # fmt: skip
    somlit0 = L(rng.uniform(2.0e4, 5.0e4, NL))
    if variant == "limits":
        delta = np.where(GAIN > 0, 3.0 * somlit0, -rng.uniform(5.0, 50.0, NL))
    else:
        delta = np.where(GAIN > 0, rng.uniform(40.0, 400.0, NL), -rng.uniform(5.0, 50.0, NL))
    somlit = L(somlit0 + delta)
    somlitc = np.concatenate([[rng.uniform(100.0, 400.0)], L(somlit * rng.uniform(0.4, 0.6, NL))])
    state = initial(params, a(somlit0), a(somlitc))
    state = state.replace(som_mass=SomMass(somlit=a(somlit)))
    return state, params, None


_COMMON: dict[str, Any] = dict(
    make=make, n_days=N_DAYS, own="soil_dyn", slot_contract=None, no_slot_contract=NO_SLOT_CONTRACT,
    exempt_checks={"units": _UNITS}, coefficient_sets=("coefficients",),
    no_balance=(
        "soil properties of the day from the organic matter: no stock of the slot is conserved (the "
        "organic matter is the organic matter module's)"
    ),
)  # fmt: skip
#: the INTEGR coefficients (constants of the reference arithmetic, kept out of the calibration vector,
#: differentiated here as leaves)
_INTEGR_COEFFICIENTS = tuple(
    f"coefficients.{n}" for n in ("kg2ppm_num", "particle_density", "oc_conv", "oc_percent", "clamp_margin")
)


def cases() -> list[ConformanceCase]:
    return [
        ConformanceCase(
            key="soil_dyn/som_rate@dssat-4.8.6.0:faithful",
            variants=("nominal", "clamp", "off"),
            ports={"som_mass": "iface.som_mass"},
            grad=GradSpec(edge_variants=("limits",)),
            **_COMMON,
        ),
        ConformanceCase(
            key="soil_dyn/integr@dssat-4.8.6.0:faithful",
            variants=("nominal", "clamp"),
            ports={"soil_prop": "iface.soil_prop", "som_flux": "iface.som_n_flux"},
            grad=GradSpec(wrt=_INTEGR_COEFFICIENTS),
            **_COMMON,
        ),
    ]
