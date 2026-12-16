"""``SoilNi`` RATE: the soil water factor ``WFSOM`` and the urea hydrolysis (DSSAT-CSM v4.8.6.0).

Per layer (``S/Inorganic_N/SOILNI.for:479-551``), on the start-of-day ``SW`` and the phase-``soil``
``LL``, ``DUL``, ``SAT``:

* ``WFSOM = (SW - AD) / (DUL - AD)`` at or below ``DUL`` (``AD = LL SWEF`` in the top layer, else
  ``LL``), ``1 - 0.5 (SW - DUL) / (SAT - DUL)`` above it, limited to ``[0, 1]`` (``:479-511``);
* ``TFUREA = ST / 40 + 0.2`` in ``[0, 1]`` (``:514-515``);
* with urea present (``IUON``): ``AK = max(0.25, -1.12 + 1.31 OC + 0.203 PH - 0.155 OC PH)`` with
  ``OC = SSOMC 1e-4 KG2PPM`` (``:526-528``), ``WFUREA = WFSOM + 0.2`` in ``[0, 1]`` (``:541-542``),
  ``UHYDR = min(AK min(WFUREA, TFUREA) (UREA + DLTUREA), UREA + DLTUREA)`` moved from urea to
  ammonium (``:546-550``).

The flooded branches (``FLOOD > 0``: ``WFSOM = 0.75``, ``WFUREA = 1``) and the urease inhibitor
(``UIData``, ``:531-534``) are not ported.

Source: DSSAT-CSM v4.8.6.0 Soil/Inorganic_N/SOILNI.for:479-551 (BSD-3).
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from jax.typing import ArrayLike
from jaxtyping import Array

from agrijax.core.grad import _divide, safe_div

from .coefficients import SOILNI_COEFFICIENTS, SoilNiCoefficients

__all__ = ["Hydrolysis", "tfurea", "urea_hydrolysis", "wfsom"]


class Hydrolysis(NamedTuple):
    """The rates after the urea hydrolysis, and the amount hydrolysed."""

    dlturea: Array
    dltsnh4: Array
    uhydr: Array  # kg ha-1 d-1


def wfsom(
    sw: ArrayLike,
    ll: ArrayLike,
    dul: ArrayLike,
    sat: ArrayLike,
    swef: ArrayLike,
    c: SoilNiCoefficients = SOILNI_COEFFICIENTS,
) -> Array:
    """The soil water factor ``WFSOM`` of each layer (the top layer's air-dry limit ``LL SWEF``).

    Source: DSSAT-CSM v4.8.6.0 Soil/Inorganic_N/SOILNI.for:479-511 (BSD-3).
    """
    sw, ll, dul, sat = (jnp.asarray(x) for x in (sw, ll, dul, sat))
    top = jnp.arange(sw.shape[-1]) == 0
    ad = jnp.where(top, ll * jnp.asarray(swef)[..., None], ll)
    dry = safe_div(sw - ad, dul - ad)
    xl = safe_div(sw - dul, sat - dul)
    wet = 1.0 - c.wfsom_wet_slope * xl
    w = jnp.where(sw <= dul, dry, wet)
    return jnp.maximum(jnp.minimum(w, 1.0), 0.0)


def tfurea(st: ArrayLike, c: SoilNiCoefficients = SOILNI_COEFFICIENTS) -> Array:
    """The temperature factor of the urea hydrolysis ``TFUREA = ST / 40 + 0.2`` in ``[0, 1]``.

    Source: DSSAT-CSM v4.8.6.0 Soil/Inorganic_N/SOILNI.for:514-515 (BSD-3).
    """
    t = _divide(jnp.asarray(st), c.tfurea_st_scale) + c.tfurea_base  # a true division
    return jnp.maximum(jnp.minimum(t, 1.0), 0.0)


def urea_hydrolysis(
    urea: ArrayLike,
    dlturea: ArrayLike,
    dltsnh4: ArrayLike,
    *,
    iuon: ArrayLike,
    ssomc: ArrayLike,
    kg2ppm: ArrayLike,
    ph: ArrayLike,
    wf: ArrayLike,
    tf: ArrayLike,
    c: SoilNiCoefficients = SOILNI_COEFFICIENTS,
) -> Hydrolysis:
    """The urea hydrolysed today in each layer (only with ``iuon``), from the urea plus today's
    additions ``UREA + DLTUREA``; ``ssomc`` is the humus carbon of the layers (``SSOMC(1:NL)``),
    ``wf`` = ``WFSOM``, ``tf`` = ``TFUREA``.

    Source: DSSAT-CSM v4.8.6.0 Soil/Inorganic_N/SOILNI.for:523-551 (BSD-3).
    """
    urea, dlturea, dltsnh4 = jnp.asarray(urea), jnp.asarray(dlturea), jnp.asarray(dltsnh4)
    ssomc, kg2ppm, ph = jnp.asarray(ssomc), jnp.asarray(kg2ppm), jnp.asarray(ph)
    # the reference's order of evaluation (REAL*4): 1.31 * SSOMC * 1.E-4 * KG2PPM, left to right
    t_oc = c.ak_oc * ssomc * c.pct_oc_per_ppm_c * kg2ppm
    t_oc_ph = c.ak_oc_ph * ssomc * c.pct_oc_per_ppm_c * kg2ppm * ph
    ak = c.ak_base + t_oc + c.ak_ph * ph - t_oc_ph
    ak = jnp.maximum(ak, c.ak_min)
    wfurea = jnp.maximum(jnp.minimum(jnp.asarray(wf) + c.wfurea_offset, 1.0), 0.0)
    pool = urea + dlturea
    uhydr = ak * jnp.minimum(wfurea, jnp.asarray(tf)) * pool
    uhydr = jnp.minimum(uhydr, pool)
    uhydr = jnp.where(jnp.asarray(iuon)[..., None], uhydr, 0.0)
    return Hydrolysis(dlturea=dlturea - uhydr, dltsnh4=dltsnh4 + uhydr, uhydr=uhydr)
