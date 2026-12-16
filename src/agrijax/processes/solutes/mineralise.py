"""``SoilNi`` RATE: net mineralisation ``NNOM`` with its downward carry (DSSAT-CSM v4.8.6.0).

``SoilOrg``'s mineralisation ``MNR`` and immobilisation ``IMM`` of the surface layer 0 and the soil
layers (PN5) are applied layer by layer (``S/Inorganic_N/SOILNI.for:556-615``):

* ``NNOM = MNR(0) + MNR(1) - IMM(0) - IMM(1)`` in the top layer, ``NNOM = NNOM + MNR(L) - IMM(L)``
  below, so an unmet immobilisation demand is carried down;
* ``NNOM >= 0``: ``DLTSNH4 += NNOM``, ``NNOM = 0``;
* else, if ``|NNOM| > SNH4 + DLTSNH4 - XMIN``: all the ammonium goes
  (``DLTSNH4 = -(SNH4 - XMIN)``), the rest of the demand ``NNOM_b`` is taken from the nitrate
  ``SNO3_AVAIL = SNO3 + DLTSNO3``: if ``|NNOM| > SNO3_AVAIL + DLTSNO3 - XMIN`` (``DLTSNO3`` counted a
  second time, as written), ``DLTSNO3 += XMIN - SNO3_AVAIL`` and the unmet part ``NNOM + SNO3_AVAIL -
  XMIN`` is carried, else ``DLTSNO3 += NNOM``;
* else ``DLTSNH4 += NNOM``.

``XMIN`` is the ``SAVE``d local of ``SoilNi``: 0 (static storage, and ``:677`` writes 0.0 in every
layer). This is a true recurrence along depth, so it is a :func:`~agrijax.core.depth_scan.depth_scan`
(masked on the padded layers, where the carry passes unchanged); the demand left below the last
layer is returned (``NNOM`` after the loop).

Source: DSSAT-CSM v4.8.6.0 Soil/Inorganic_N/SOILNI.for:556-615 (BSD-3).
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from jax.typing import ArrayLike
from jaxtyping import Array

from agrijax.core.depth_scan import depth_scan

__all__ = ["Mineralisation", "net_mineralisation"]


class Mineralisation(NamedTuple):
    """The rates after the net mineralisation and the demand carried below the last layer."""

    dltsnh4: Array
    dltsno3: Array
    nnom: Array  # kg ha-1 d-1, unmet immobilisation (<= 0) or 0


def _step(nnom: Array, x: tuple[Array, ...]) -> tuple[Array, tuple[Array, Array]]:
    """One layer of ``SOILNI.for:556-615`` (``XMIN = 0``)."""
    first, top, mnr, imm, snh4, dltsnh4, sno3, dltsno3 = x
    nnom = jnp.where(first, top, (nnom + mnr) - imm)
    pos = nnom >= 0.0
    short = jnp.abs(nnom) > (snh4 + dltsnh4)
    # all ammonium taken, the rest from nitrate
    nnom_a = -(snh4 + dltsnh4)
    nnom_b = nnom - nnom_a
    sno3_avail = sno3 + dltsno3
    no3_short = jnp.abs(nnom_b) > (sno3_avail + dltsno3)
    dltsno3_short = jnp.where(no3_short, dltsno3 - sno3_avail, dltsno3 + nnom_b)
    nnom_short = jnp.where(no3_short, nnom_b + sno3_avail, 0.0)
    dltsnh4_new = jnp.where(pos, dltsnh4 + nnom, jnp.where(short, -snh4, dltsnh4 + nnom))
    dltsno3_new = jnp.where(pos | ~short, dltsno3, dltsno3_short)
    nnom_new = jnp.where(pos | ~short, 0.0, nnom_short)
    return nnom_new, (dltsnh4_new, dltsno3_new)


def net_mineralisation(
    mnr: ArrayLike,
    imm: ArrayLike,
    snh4: ArrayLike,
    dltsnh4: ArrayLike,
    sno3: ArrayLike,
    dltsno3: ArrayLike,
    active: ArrayLike,
) -> Mineralisation:
    """Apply today's ``MNR``/``IMM`` (layers ``0..NL``, PN5; ``[..., n_layer + 1]``) to the layer
    rates; ``snh4``/``sno3`` are the pools after yesterday's uptake, ``active`` the layers
    ``1..NLAYR``. One profile (no leading sample axis: the runtime maps over samples).

    Source: DSSAT-CSM v4.8.6.0 Soil/Inorganic_N/SOILNI.for:556-615 (BSD-3).
    """
    mnr, imm = jnp.asarray(mnr), jnp.asarray(imm)
    snh4, dltsnh4 = jnp.asarray(snh4), jnp.asarray(dltsnh4)
    sno3, dltsno3 = jnp.asarray(sno3), jnp.asarray(dltsno3)
    n = snh4.shape[-1]
    # top layer: MNR(0,N) + MNR(1,N) - IMM(0,N) - IMM(1,N), in the reference's order
    top = ((mnr[0] + mnr[1]) - imm[0]) - imm[1]
    first = jnp.arange(n) == 0
    xs = (first, jnp.broadcast_to(top, (n,)), mnr[1:], imm[1:], snh4, dltsnh4, sno3, dltsno3)
    nnom, (d_nh4, d_no3) = depth_scan(_step, jnp.zeros((), snh4.dtype), xs, mask=active)
    m = jnp.asarray(active)
    return Mineralisation(
        dltsnh4=jnp.where(m, d_nh4, dltsnh4),
        dltsno3=jnp.where(m, d_no3, dltsno3),
        nnom=nnom,
    )
