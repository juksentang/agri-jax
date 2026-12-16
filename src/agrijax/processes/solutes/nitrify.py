"""``SoilNi`` RATE: Gilmour nitrification and its N2O and NO shares (DSSAT-CSM v4.8.6.0).

Per layer (``S/Inorganic_N/SOILNI.for:620-731``), from the ammonium concentration after
yesterday's uptake ``NH4`` (``:354``; today's additions are not in it):

* ``TFACTOR = exp(-6572 / (ST + 273) + 21.4)``; with ``WFPL = SW / SAT`` the water factor
  ``WF2 = 2.55 - 2.5 WFPL`` above ``DUL``, else 1 for ``WFPL > 0.4`` and ``3.15 WFPL - 0.1`` below,
  in ``[0, 1]``; ``PHFACT = min(1, 0.33 PH - 1.36)`` (``:621-637``);
* ``TLAG = 1`` without bunds (``NBUND <= 0``, ``:649-651``), so ``NFAC = min(1, max(0, TFACTOR WF2
  PHFACT))``, ``NITRIF = NFAC NH4 / KG2PPM`` limited to the ammonium present ``SNH4 + DLTSNH4``
  (``:652-680``);
* the lag counter ``TFNITY`` is reset where ``NH4 <= 0.01`` and counts the unsaturated days
  otherwise (``:669-675``; it only feeds ``TLAG``, which is 1 here);
* above ``1e-6`` kg ha-1 the nitrified N splits into ``N2O = 0.001 NITRIF``, NO up to
  ``NO_N2O_ratio krainNO N2O`` with ``NO_N2O_ratio = 0.5 (8 + 18 atan(0.75 pi (10 dD0 - 1.86)) /
  pi)`` (``dD0`` the relative diffusivity, ``krainNO`` the rain pulse) and the remainder to nitrate
  (``:688-729``); no ammonium is taken for NO (``NH4_to_NO = 0``, ``:710``).

Flooded fields (``PHFACT = 1``, ``WF2 = 0``, ``TFNITY = 0``), the nitrification inhibitor (``NIData``,
``:655-658``) and ``NSWITCH = 5`` are not ported.

Source: DSSAT-CSM v4.8.6.0 Soil/Inorganic_N/SOILNI.for:620-731 (BSD-3); Gilmour (1984).
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax.numpy as jnp
from jax.typing import ArrayLike
from jaxtyping import Array

from agrijax.core.grad import _divide, safe_div

from .coefficients import SOILNI_COEFFICIENTS, SoilNiCoefficients

__all__ = ["Nitrification", "NoxPulse", "nitrification", "nox_pulse"]


class Nitrification(NamedTuple):
    """The rates after the nitrification, its products and the updated lag counter."""

    dltsnh4: Array
    dltsno3: Array
    nitrif: Array  # kg ha-1 d-1
    to_no3: Array  # kg ha-1 d-1, the nitrified N that reaches the nitrate
    n2o_nitrif: Array  # kg ha-1 d-1
    no_nitrif: Array  # kg ha-1 d-1 (nNOflux)
    no_n2o_ratio: Array  # -, read again by the NO step of the denitrification
    tfnity: Array


def nitrification(
    *,
    st: ArrayLike,
    sw: ArrayLike,
    dul: ArrayLike,
    sat: ArrayLike,
    ph: ArrayLike,
    nh4: ArrayLike,
    kg2ppm: ArrayLike,
    tfnity: ArrayLike,
    snh4: ArrayLike,
    dltsnh4: ArrayLike,
    dltsno3: ArrayLike,
    dd0: ArrayLike,
    krain_no: ArrayLike,
    active: ArrayLike,
    c: SoilNiCoefficients = SOILNI_COEFFICIENTS,
) -> Nitrification:
    """Nitrification of each layer ``1..NLAYR`` (``active``; padded layers unchanged, zero output).

    Source: DSSAT-CSM v4.8.6.0 Soil/Inorganic_N/SOILNI.for:620-731 (BSD-3).
    """
    st, sw, dul, sat, ph = (jnp.asarray(x) for x in (st, sw, dul, sat, ph))
    nh4, kg2ppm, tfnity = jnp.asarray(nh4), jnp.asarray(kg2ppm), jnp.asarray(tfnity)
    snh4, dltsnh4, dltsno3 = jnp.asarray(snh4), jnp.asarray(dltsnh4), jnp.asarray(dltsno3)
    active = jnp.asarray(active)
    tkelvin = st + c.kelvin_offset
    tfactor = jnp.exp(-c.nit_activation / tkelvin + c.nit_log_rate)
    wfpl = safe_div(sw, sat)
    wf2_dry = jnp.where(wfpl > c.wf2_dry_break, 1.0, c.wf2_dry_slope * wfpl + c.wf2_dry_base)
    wf2 = jnp.where(sw > dul, -c.wf2_wet_slope * wfpl + c.wf2_wet_base, wf2_dry)
    wf2 = jnp.minimum(1.0, jnp.maximum(wf2, 0.0))
    phfact = jnp.minimum(1.0, c.phfact_slope * ph + c.phfact_base)
    nfac = jnp.maximum(0.0, jnp.minimum(1.0, tfactor * wf2 * phfact * 1.0))  # TLAG = 1 (NBUND <= 0)
    nitrif = safe_div(nfac * nh4, kg2ppm)
    tfnity_new = jnp.where(nh4 <= c.tfnity_nh4_min, 0.0, jnp.where(sw < sat, tfnity + 1.0, tfnity))
    avail = jnp.maximum(0.0, snh4 + dltsnh4)
    zero = jnp.zeros_like(nitrif)
    nitrif = jnp.where(active, jnp.minimum(nitrif, avail), zero)
    # N2O and NO from the nitrification; at or below 1e-6 kg ha-1 nothing reaches the nitrate
    keep = active & (nitrif > c.nitrif_min)
    n2o = c.pn2o_nitrif * nitrif
    remaining = nitrif - n2o
    arg = c.no_n2o_steep * c.pi * (c.no_n2o_dd0_scale * jnp.asarray(dd0) - c.no_n2o_centre)
    ratio = c.no_n2o_base + _divide(c.no_n2o_amp * jnp.arctan(arg), c.pi)  # a true division
    ratio = ratio * c.no_n2o_agri
    potential = ratio * jnp.asarray(krain_no) * n2o
    fits = potential <= remaining
    to_no = jnp.where(fits, potential, remaining)
    remaining = jnp.where(fits, remaining - to_no, 0.0)
    no_nitrif = jnp.maximum(to_no + 0.0, 0.0)  # NITRIF_to_NO + NH4_to_NO, NH4_to_NO = 0 (:710)
    return Nitrification(
        dltsnh4=dltsnh4 - nitrif,
        dltsno3=dltsno3 + jnp.where(keep, remaining, zero),
        nitrif=nitrif,
        to_no3=jnp.where(keep, remaining, zero),
        n2o_nitrif=jnp.where(keep, n2o, zero),
        no_nitrif=jnp.where(keep, no_nitrif, zero),
        no_n2o_ratio=jnp.where(keep, ratio, zero),
        tfnity=jnp.where(active, tfnity_new, tfnity),
    )


class NoxPulse(NamedTuple):
    """``nox_pulse``'s buffers after the day (current entry first) and the day's multiplier."""

    ppt: Array
    pulse_l: Array
    pulse_m: Array
    pulse_h: Array
    pflag: Array
    nox_puls: Array


def _decay(amp: float, rate: float, n: int, dtype: Any) -> Array:
    """``amp exp(-rate (ii + 1))`` for ``ii = 0..n-1``."""
    days = jnp.arange(1, n + 1, dtype=dtype)
    return amp * jnp.exp(-rate * days)


def nox_pulse(
    ppt: ArrayLike,
    pulse_l: ArrayLike,
    pulse_m: ArrayLike,
    pulse_h: ArrayLike,
    pflag: ArrayLike,
    *,
    rain: ArrayLike,
    snow: ArrayLike,
    c: SoilNiCoefficients = SOILNI_COEFFICIENTS,
) -> NoxPulse:
    """``nox_pulse`` RATE: the NO pulse multiplier of rain on a dry soil. The ring buffers of the
    reference are kept rotated (their pointers ``NPPT``, ``NPL``, ``NPM``, ``NPH``, ``MPTR`` all at
    entry 0): today's rain goes to entry 0, the sum of the other 14 is the rain of the previous days;
    rain above 0.1 after at most 1 mm in those days starts a low (rain below 0.5 mm), medium (up to
    1.5 mm) or high pulse; snow on the ground gives 0; after the day each buffer's current entry is
    reset to 1 (the rain record keeps it) and every buffer moves on by one.

    Source: DSSAT-CSM v4.8.6.0 Soil/GHG/nox_pulse.f90:107-170 (BSD-3); the DayCent NO pulse.
    """
    ppt = jnp.asarray(ppt)
    pl, pm, ph = jnp.asarray(pulse_l), jnp.asarray(pulse_m), jnp.asarray(pulse_h)
    pflag = jnp.asarray(pflag)
    rain, snow = jnp.asarray(rain, ppt.dtype), jnp.asarray(snow, ppt.dtype)
    ppt = ppt.at[0].set(rain)
    sumppt = jnp.sum(ppt[1:])
    snowing = snow > 0.0
    start = ~snowing & (sumppt <= c.pulse_dry_ppt) & (rain > c.pulse_rain_min)  # snow first (:118)
    low = rain < c.pulse_low_max
    mid = ~low & (rain <= c.pulse_mid_max)
    high = ~low & ~mid
    pl = jnp.where(start & low, _decay(c.pl_amp, c.pl_decay, c.pl_days, ppt.dtype), pl)
    pm = jnp.where(start & mid, _decay(c.pm_amp, c.pm_decay, c.pm_days, ppt.dtype), pm)
    ph = jnp.where(start & high, _decay(c.ph_amp, c.ph_decay, c.ph_days, ppt.dtype), ph)
    new_flag = jnp.where(low, c.pl_days, jnp.where(mid, c.pm_days, c.ph_days))
    peak = jnp.maximum(jnp.maximum(pl[0], pm[0]), ph[0])
    pulsing = ~snowing & ~start & (pflag > 0)
    mult = jnp.where(snowing, 0.0, jnp.where(start | pulsing, peak, 1.0))
    pflag = jnp.where(snowing, pflag, jnp.where(start, new_flag - 1, jnp.where(pulsing, pflag - 1, pflag)))
    one = jnp.ones((1,), ppt.dtype)
    return NoxPulse(
        ppt=jnp.concatenate([ppt[1:], ppt[:1]]),
        pulse_l=jnp.concatenate([pl[1:], one]),
        pulse_m=jnp.concatenate([pm[1:], one]),
        pulse_h=jnp.concatenate([ph[1:], one]),
        pflag=pflag.astype(jnp.int32),
        nox_puls=mult,
    )
