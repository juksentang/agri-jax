"""``Denit_Ceres`` and the NO from denitrification of ``SoilNi`` RATE (DSSAT-CSM v4.8.6.0).

``Denit_Ceres`` (``S/GHG/Denit_Ceres.for:15``, RATE ``:75-265``, called with ``MEGHG = 0``,
``S/Inorganic_N/SOILNI.for:754``), per layer where ``NO3 > 0.01``, ``SW > DUL`` and ``ST >= 5``
(``:93-94``; ``NO3`` the concentration after yesterday's uptake, ``SOILNI.for:353``):

* ``CW = 24.5 + 0.0031 (SSOMC + 0.2 LITC) KG2PPM`` (``:127``), ``TFDENIT = 0.1 exp(0.046 ST)`` and
  ``WFDENIT = 1 - (SAT - SW) / (SAT - DUL)``, both in ``[0, 1]`` (``:158-163``);
* the lag ``DLAG`` counts the days with ``WFDENIT > 0`` (else 0); before the fifth ``WFDENIT = 0``
  (``:165-173``);
* ``DENITRIF = 6.0e-4 CW NO3 WFDENIT TFDENIT / KG2PPM``, at least 0 and at most the nitrate left
  ``SNO3 + min(DLTSNO3, 0)`` (``:179-219``);
* the N2O share ``N2ODenit = DENITRIF / (Rn2n2o + 1)`` with ``Rn2n2o = max(1 / (NO3 / (NO3 + 30)) -
  1, ratio2)``, ``ratio2 = max(0, -330 + 334 WFPS + 18.4 NDAYS_WET)`` once the layer has been wet
  (``WFPS >= 0.8``, ``NDAYS_WET`` at most 7) and the rest N2 (``:226-246``);

outside the conditions ``DLAG = 0`` and ``NDAYS_WET`` is kept (``:260-263``). Then ``SoilNi`` takes
the NO of the denitrification from the ammonium (``SOILNI.for:775-803``): ``dNOflux = min(SNH4 +
DLTSNH4, NO_N2O_ratio N2ODenit min(1, krainNO))`` (the conversion of N2O to NO beyond the ammonium,
``:790-801``, is commented out in the reference). ``WFPS = min(1, SW / POROS)`` (``SOILNI.for:518``).

Source: DSSAT-CSM v4.8.6.0 Soil/GHG/Denit_Ceres.for:75-265, Soil/Inorganic_N/SOILNI.for:518,
775-812 (BSD-3); Godwin and Jones (1991), Del Grosso et al. (2000).
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from jax.typing import ArrayLike
from jaxtyping import Array

from agrijax.core.grad import safe_div

from .coefficients import SOILNI_COEFFICIENTS, SoilNiCoefficients

__all__ = ["Denitrification", "denit_ceres", "no_from_denit", "wfps"]


class Denitrification(NamedTuple):
    """``Denit_Ceres``'s rates and its carried counters."""

    dltsno3: Array
    denitrif: Array  # kg ha-1 d-1, N2 + N2O
    n2o_denit: Array  # kg ha-1 d-1
    n2_flux: Array  # kg ha-1 d-1
    dlag: Array  # int
    ndays_wet: Array  # int


def wfps(sw: ArrayLike, poros: ArrayLike) -> Array:
    """Water-filled pore space ``min(1, SW / POROS)`` (0 on a padded layer).

    Source: DSSAT-CSM v4.8.6.0 Soil/Inorganic_N/SOILNI.for:518 (BSD-3).
    """
    return jnp.minimum(1.0, safe_div(sw, poros))


def denit_ceres(
    *,
    no3: ArrayLike,
    sw: ArrayLike,
    dul: ArrayLike,
    sat: ArrayLike,
    st: ArrayLike,
    ssomc: ArrayLike,
    litc: ArrayLike,
    kg2ppm: ArrayLike,
    sno3: ArrayLike,
    dltsno3: ArrayLike,
    wfps: ArrayLike,
    dlag: ArrayLike,
    ndays_wet: ArrayLike,
    active: ArrayLike,
    c: SoilNiCoefficients = SOILNI_COEFFICIENTS,
) -> Denitrification:
    """``Denit_Ceres`` RATE on the layers ``1..NLAYR`` (``active``); ``ssomc``, ``litc`` are the
    carbon of the layers ``1..NL`` (PN5 without the surface layer).

    Source: DSSAT-CSM v4.8.6.0 Soil/GHG/Denit_Ceres.for:89-265 (BSD-3).
    """
    no3, sw, dul, sat, st = (jnp.asarray(x) for x in (no3, sw, dul, sat, st))
    ssomc, litc, kg2ppm = jnp.asarray(ssomc), jnp.asarray(litc), jnp.asarray(kg2ppm)
    sno3, dltsno3, wf = jnp.asarray(sno3), jnp.asarray(dltsno3), jnp.asarray(wfps)
    dlag, ndays_wet, active = jnp.asarray(dlag), jnp.asarray(ndays_wet), jnp.asarray(active)
    on = active & (no3 > c.denit_no3_min) & (sw > dul) & (st >= c.denit_st_min)
    cw = c.cw_base + c.cw_slope * (ssomc + c.cw_litter * litc) * kg2ppm
    tfdenit = jnp.maximum(jnp.minimum(c.tfdenit_base * jnp.exp(c.tfdenit_rate * st), 1.0), 0.0)
    wfdenit = 1.0 - safe_div(sat - sw, sat - dul)
    wfdenit = jnp.maximum(jnp.minimum(wfdenit, 1.0), 0.0)
    dlag_on = jnp.where(wfdenit > 0.0, dlag + 1, 0)
    wfdenit = jnp.where(dlag_on < c.dlag_days, 0.0, wfdenit)
    rate = c.denit_rate * c.denit_rate_scale
    denitrif = safe_div(rate * cw * no3 * wfdenit * tfdenit, kg2ppm)
    denitrif = jnp.maximum(denitrif, 0.0)
    avail = sno3 + jnp.minimum(dltsno3, 0.0) - 0.0  # XMIN = 0 (:186)
    denitrif = jnp.where(denitrif > avail, avail, denitrif)
    denitrif = jnp.maximum(denitrif, 0.0)
    # N2:N2O ratio; NO3 > 0.01 inside the conditions, clamped outside so both branches stay finite
    no3_on = jnp.where(on, no3, 1.0)
    rn2odenit = no3_on / (no3_on + c.n2o_half_no3)
    ratio1 = 1.0 / rn2odenit - 1.0
    nd_on = jnp.where(wf >= c.wfps_wet, jnp.minimum(c.ndays_wet_max, ndays_wet + 1), 0)
    ratio2 = c.ratio2_base + c.ratio2_wfps * wf + c.ratio2_day * nd_on.astype(wf.dtype)
    ratio2 = jnp.where(nd_on > 0, jnp.maximum(ratio2, 0.0), 0.0)
    rn2n2o = jnp.maximum(ratio1, ratio2)
    n2o = denitrif / (rn2n2o + 1.0)
    n2 = denitrif - n2o
    zero = jnp.zeros_like(denitrif)
    denitrif = jnp.where(on, denitrif, zero)
    return Denitrification(
        dltsno3=dltsno3 - denitrif,
        denitrif=denitrif,
        n2o_denit=jnp.where(on, n2o, zero),
        n2_flux=jnp.where(on, n2, zero),
        dlag=jnp.where(on, dlag_on, jnp.where(active, 0, dlag)).astype(dlag.dtype),
        ndays_wet=jnp.where(on, nd_on, ndays_wet).astype(ndays_wet.dtype),
    )


def no_from_denit(
    *,
    no_n2o_ratio: ArrayLike,
    n2o_denit: ArrayLike,
    krain_no: ArrayLike,
    snh4: ArrayLike,
    dltsnh4: ArrayLike,
    active: ArrayLike,
) -> tuple[Array, Array]:
    """``(dltsnh4, dNOflux)``: the NO of the denitrification, taken from the ammonium present.

    Source: DSSAT-CSM v4.8.6.0 Soil/Inorganic_N/SOILNI.for:775-803 (BSD-3).
    """
    dltsnh4 = jnp.asarray(dltsnh4)
    potential = jnp.asarray(no_n2o_ratio) * jnp.asarray(n2o_denit) * jnp.minimum(1.0, jnp.asarray(krain_no))
    avail = jnp.maximum(0.0, jnp.asarray(snh4) + dltsnh4 - 0.0)  # XMIN = 0
    dno = jnp.where(potential <= avail, potential, avail)
    dno = jnp.where(jnp.asarray(active), dno, 0.0)
    return dltsnh4 - dno, dno
