"""``NFLUX``: urea and nitrate moving with the soil water (DSSAT-CSM v4.8.6.0).

``SoilNi`` RATE calls ``NFLUX`` for the urea while urea is present (``IUON``,
``S/Inorganic_N/SOILNI.for:856-862``) and for the nitrate every day (``:864-868``), with the
start-of-day ``SW``, today's ``DRN`` and ``UPFLOW`` (``S/Inorganic_N/NFLUX.for:56-172``):

* the fraction in solution ``FRAC_SOLN = 1`` for urea, ``1 / (1 + BD ADCOEF / DUL)`` for nitrate
  (``:67-71``);
* saturated downward flow: the pool plus what the saturated flow brought from the layer above
  (``NTEMP = NORIG + NDOWN_SAT(L-1)``, a temporary integration down the profile) leaves with the
  share ``DRN / (SW DLAYR + DRN)`` where ``SW DLAYR + DRN > 0.001`` (``:81-95``): a recurrence along
  depth, :func:`~agrijax.core.depth_scan.depth_scan`;
* unsaturated flow: downward ``|UPFLOW| / (SW DLAYR + |UPFLOW|)`` of the pool where ``UPFLOW < 0``,
  upward ``UPFLOW / (SW DLAYR + UPFLOW)`` below the top layer where ``UPFLOW > 0`` (``:104-112``);
* the outflow ``NDOWN + NUP`` is scaled to the pool left after the other processes ``NORIG +
  min(DLTN, 0)`` where it exceeds it and ``1e-6`` (``:122-128``);
* ``DLTN = DLTN - NDOWN - NUP + NDOWN(L-1) + NUP(L+1)``; ``NDOWN(NLAYR)`` leaves the profile
  (``:149-172``).

Tile drainage (``TDLNO``, ``:130-143``) is not ported (no tile drain on the acceptance set; the
caller refuses one).

Source: DSSAT-CSM v4.8.6.0 Soil/Inorganic_N/NFLUX.for:29-175 (BSD-3).
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from jax.typing import ArrayLike
from jaxtyping import Array

from agrijax.core.depth_scan import depth_scan
from agrijax.core.grad import safe_div

from .coefficients import SOILNI_COEFFICIENTS, SoilNiCoefficients

__all__ = ["NFlux", "nflux"]


class NFlux(NamedTuple):
    """``NFLUX``'s outputs."""

    dltn: Array  # kg ha-1 d-1, the updated rate of the pool
    leach: Array  # kg ha-1 d-1, NDOWN(NLAYR)
    ndown: Array  # kg ha-1 d-1
    nup: Array  # kg ha-1 d-1


def _sat_step(above: Array, x: tuple[Array, Array, Array, Array, Array]) -> tuple[Array, Array]:
    """``NDOWN_SAT`` of one layer from ``NTEMP = NORIG + NDOWN_SAT(L-1)`` (``NFLUX.for:81-95``)."""
    norig, frac, drn, denom, flows = x
    ntemp = norig + above
    down = jnp.where(flows, safe_div(jnp.maximum(ntemp * frac, 0.0) * drn, denom), 0.0)
    return down, down


def nflux(
    norig: ArrayLike,
    dltn: ArrayLike,
    *,
    urea: bool,
    adcoef: ArrayLike,
    bd: ArrayLike,
    dlayr: ArrayLike,
    drn: ArrayLike,
    dul: ArrayLike,
    upflow: ArrayLike,
    sw: ArrayLike,
    active: ArrayLike,
    c: SoilNiCoefficients = SOILNI_COEFFICIENTS,
) -> NFlux:
    """One ``NFLUX`` call on one profile (``urea`` static: ``NSOURCE = 1`` urea, else nitrate); the
    layers ``1..NLAYR`` are ``active``.

    Source: DSSAT-CSM v4.8.6.0 Soil/Inorganic_N/NFLUX.for:56-172 (BSD-3).
    """
    norig, dltn = jnp.asarray(norig), jnp.asarray(dltn)
    bd, dlayr, drn, dul = jnp.asarray(bd), jnp.asarray(dlayr), jnp.asarray(drn), jnp.asarray(dul)
    upflow, sw, active = jnp.asarray(upflow), jnp.asarray(sw), jnp.asarray(active)
    n = norig.shape[-1]
    zero = jnp.zeros_like(norig)
    if urea:
        frac = jnp.ones_like(norig)
    else:
        frac = 1.0 / (1.0 + safe_div(bd * jnp.asarray(adcoef), dul))
    water = sw * dlayr
    flows = (water + drn) > c.nflux_water_min
    xs = (norig, frac, drn, water + drn, flows)
    _, ndown_sat = depth_scan(_sat_step, jnp.zeros((), norig.dtype), xs, mask=active)
    moving = jnp.maximum(norig * frac, 0.0)
    down = upflow < 0.0
    aup = jnp.abs(upflow)
    ndown_unsat = jnp.where(down, safe_div(moving * aup, water + aup), 0.0)
    below_top = jnp.arange(n) > 0
    nup = jnp.where(~down & (upflow > 0.0) & below_top, safe_div(moving * upflow, water + upflow), 0.0)
    ndown = ndown_sat + ndown_unsat
    avail = norig + jnp.minimum(dltn, 0.0)
    out = ndown + nup
    limit = (out > avail) & (out > c.nflux_out_min)
    redfact = safe_div(avail, out)
    ndown = jnp.where(limit, ndown * redfact, ndown)
    nup = jnp.where(limit, nup * redfact, nup)
    ndown = jnp.where(active, ndown, zero)
    nup = jnp.where(active, nup, zero)
    from_above = jnp.concatenate([zero[:1], ndown[:-1]])
    from_below = jnp.concatenate([nup[1:], zero[:1]])
    new = dltn - ndown - nup + from_above + from_below
    last = active & ~jnp.concatenate([active[1:], jnp.zeros((1,), bool)])
    leach = jnp.sum(jnp.where(last, ndown, zero))
    return NFlux(dltn=jnp.where(active, new, dltn), leach=leach, ndown=ndown, nup=nup)
