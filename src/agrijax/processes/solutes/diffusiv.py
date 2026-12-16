"""``DayCent_diffusivity`` and the porosity it reads (DSSAT-CSM v4.8.6.0).

``SoilNi`` RATE calls ``DayCent_diffusivity`` every day (``S/Inorganic_N/SOILNI.for:451``) on the
start-of-day ``SW`` and ``SOILPROP``'s ``BD``, ``DUL``, ``POROS`` (``S/GHG/diffusiv.for:31-34``). The
relative gas diffusivity ``dD0`` of each layer (Millington and Shearer 1971, through Davidson and
Trumbore 1995, ``:119-154``) feeds the NO:N2O ratio of the nitrification (``SOILNI.for:695``):

* ``POROSer = POROS - DUL`` (the inter-aggregate pores); above ``DUL`` (``pfc >= 100``) ``THETA_V =
  DUL + min(VFRAC, 1) POROSer`` with ``VFRAC = (SW - DUL) / POROSer``, else ``THETA_V = SW``;
  ``THETA_P = max(0, THETA_V - DUL)``, ``THETA_A = min(DUL, THETA_V)``, ``S_WAT = min(1, SW / DUL)``,
  ``SW_P = min(1, THETA_P / POROSer)``;
* ``TP1 = (1 - S_WAT)^2``, ``TP2 = (DUL - THETA_A) / (1 - POROSer)``, ``TP3 = TP2^(0.5 TP2 + 1.16)``,
  ``TP4 = 1 - POROSer^(0.5 POROSer + 1.16)``, ``TP5 = POROSer - THETA_P``, ``TP6 = max(0,
  TP5^(0.5 TP5 + 1.16))``, ``TP7 = (1 - SW_P)^2``, ``TP8 = max(0, TP1 TP3 TP4 (TP5 - TP6) / (1e-6 + TP1
  TP3 TP4 + TP5 - TP6) 1e7)``; ``dD0 = max(0, TP8 / 1e7 + TP7 TP6)``.

The Shcherbak regression ``dD0_fc`` and its ratio (``:45-55``, ``:151``) are computed by the
reference and never used; they are not ported.

``POROS`` is formed as ``SOILDYN`` INTEGR forms it every day from the soil of the day
(``S/SoilUtilities/SOILDYN.for:1379-1380``): ``1 - BD / 2.65``, or ``SAT`` where that is below
``DUL``; here from the phase-``soil`` ``BD``, ``DUL``, ``SAT`` the ``SoilNi`` RATE call sees.

Source: DSSAT-CSM v4.8.6.0 Soil/GHG/diffusiv.for:14-157, Soil/SoilUtilities/SOILDYN.for:1379-1380
(BSD-3); Davidson and Trumbore (1995), Millington and Shearer (1971).
"""

from __future__ import annotations

import jax.numpy as jnp
from jax.typing import ArrayLike
from jaxtyping import Array

from agrijax.core.coefficients import numerical_guard
from agrijax.core.grad import _divide, safe_div

from .coefficients import SOILNI_COEFFICIENTS, SoilNiCoefficients

__all__ = ["daycent_diffusivity", "porosity"]

#: floor of the base of the real powers x ** (0.5 x + 1.16): the reference's bases are >= 0 and its
#: power is 0 at 0; the floor keeps the logarithm of the power's derivative finite
_POW_MIN = numerical_guard("solutes.pow_min", 1e-30, "floor of the base of the tortuosity powers")


def porosity(
    bd: ArrayLike, dul: ArrayLike, sat: ArrayLike, c: SoilNiCoefficients = SOILNI_COEFFICIENTS
) -> Array:
    """``POROS = 1 - BD / 2.65``, ``SAT`` where that is below ``DUL``.

    Source: DSSAT-CSM v4.8.6.0 Soil/SoilUtilities/SOILDYN.for:1379-1380 (BSD-3).
    """
    poros = 1.0 - _divide(jnp.asarray(bd), c.particle_density)  # a true division, as the reference
    return jnp.where(poros < jnp.asarray(dul), jnp.asarray(sat), poros)


def _tort(x: Array, c: SoilNiCoefficients) -> Array:
    """``x ** (0.5 x + 1.16)`` for ``x >= 0`` (0 at 0), finite with its derivative."""
    pos = x > 0.0
    xs = jnp.where(pos, x, _POW_MIN)
    return jnp.where(pos, xs ** (c.ms_half * xs + c.ms_base), 0.0)


def daycent_diffusivity(
    sw: ArrayLike,
    dul: ArrayLike,
    poros: ArrayLike,
    active: ArrayLike,
    c: SoilNiCoefficients = SOILNI_COEFFICIENTS,
) -> Array:
    """The relative diffusivity ``dD0`` of each layer ``1..NLAYR`` (0 on padded layers).

    Source: DSSAT-CSM v4.8.6.0 Soil/GHG/diffusiv.for:119-154 (BSD-3).
    """
    sw, dul, poros = jnp.asarray(sw), jnp.asarray(dul), jnp.asarray(poros)
    poroser = poros - dul
    pfc = safe_div(sw, dul) * c.pct
    vfrac = safe_div(sw - dul, poroser)
    wet = pfc >= c.pct
    theta_v = jnp.where(wet, dul + jnp.minimum(vfrac, 1.0) * (poros - dul), sw)
    theta_p = jnp.maximum(0.0, theta_v - dul)
    theta_a = jnp.minimum(dul, theta_v)
    s_wat = jnp.minimum(1.0, safe_div(sw, dul))
    sw_p = jnp.minimum(1.0, safe_div(theta_p, poroser))
    tp1 = (1.0 - s_wat) * (1.0 - s_wat)
    tp2 = safe_div(dul - theta_a, 1.0 - poroser)
    tp3 = _tort(tp2, c)
    tp4 = 1.0 - _tort(poroser, c)
    tp5 = poroser - theta_p
    tp6 = jnp.maximum(0.0, _tort(tp5, c))
    tp7 = (1.0 - sw_p) * (1.0 - sw_p)
    tp8 = jnp.maximum(
        0.0, (tp1 * tp3 * tp4 * (tp5 - tp6)) / (c.tp8_eps + (tp1 * tp3 * tp4) + tp5 - tp6) * c.tp8_scale
    )
    dd0 = jnp.maximum(0.0, (_divide(tp8, c.tp8_scale) + tp7 * tp6))
    return jnp.where(jnp.asarray(active), dd0, 0.0)
