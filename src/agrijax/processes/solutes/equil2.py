"""``EQUIL2`` and ``AMTHERM`` of the oxidation layer (DSSAT-CSM v4.8.6.0), without flood water.

``OXLAYER`` calls ``EQUIL2`` (``S/Inorganic_N/EQUIL2.for:14``) three times every hour of its loop
(``S/Inorganic_N/OXLAYER.for:408-421``: urea, nitrate, ammonium, ``ISI`` = 1, 2, 3) with
``FLOOD = 0``, so only the non-flooded branches run. For one species with ``OXSPEC`` in the oxidised
layer of thickness ``OXLT`` and ``SSPEC`` in the whole top layer (both kg[N] ha-1):

* the oxidised layer is at least as concentrated as the rest of the layer (``:42-51``), and the rest
  of the layer is ``SSPEC - OXSPEC`` on ``DLAYR(1) - OXLT`` (``:119-146``);
* the solution concentrations: ``FIS`` of the amount in ``VOLOX = OXLT SW1 1e5`` and ``VOLSW`` litres
  (``:87-90, 135-141, 163-186``), the ammonium through the adsorption isotherm ``AMTHERM``
  (``:313-383``: ``ln[SOLN] = B ln[SOIL] - 1.83`` with ``B = 4.1 - min(4, 0.225 CEC^0.65)``,
  ``CEC = SOILPROP % CEC(1)``) with the buffer power ``BPS`` (``:148-157``);
* the diffusion between them over ``DELX = DLAYR1 / 2 - OXLT / 2`` with ``DE = AQDC 1e-5 sqrt(SW1)
  SW1 / BPS`` (``:226-244``) for ``1 / IHDAY`` of the day, limited to what the source holds
  (``:246-260``), and the two amounts updated (``:265-298``).

The total ``SSPEC`` is kept but for the floors at ``:267-269`` and ``:292-294``. ``IBP`` (the buffer
power cap of a flood event, ``:371-380``) is set to 1 once the soil's buffer power falls below
``BP1``; nothing reads it without flood water, it is carried in ``OXLAYR``.

``EQUIL2`` has a blanket ``SAVE`` (``:22``), but with ``FLOOD = 0`` every saved local is written
before it is read: ``BPS = 1`` (``:148``) and ``BPOXL`` by ``AMTHERM`` with ``KFLAG = 2`` on both of
its paths (``:350-351``, ``:365``), so a call carries nothing to the next.

Source: DSSAT-CSM v4.8.6.0 Soil/Inorganic_N/EQUIL2.for:14-383 (BSD-3).
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from jax.typing import ArrayLike
from jaxtyping import Array

from agrijax.core.coefficients import numerical_guard
from agrijax.core.grad import _divide, safe_div

from .coefficients import SOILNI_COEFFICIENTS, SoilNiCoefficients

__all__ = ["Amtherm", "Equil2", "amtherm", "equil2"]

#: species of the three calls (``ISI``, EQUIL2.for:54-85)
UREA, NITRATE, AMMONIUM = 1, 2, 3
#: ``KFLAG`` of AMTHERM: the soil (1) or the oxidised layer (2) (EQUIL2.for:152, 155)
SOIL, OXIDISED = 1, 2
#: largest exponent of the isotherm's solution ``exp(B ln C - 1.83)``: far above any soil
#: concentration (C = 1e8 mol 1e-6 cm-3 at B = 4.1), it keeps the exponential finite in float32
_LN_SOLN_MAX = numerical_guard(
    "solutes.amtherm.ln_soln_max", 80.0, "cap of ln SOLN of AMTHERM (exp stays finite in float32)"
)
#: least CEC under the power SURCEC**0.65 (SOILDYN's default CEC is 15.5): a finite derivative at 0
_CEC_MIN = numerical_guard("solutes.amtherm.cec_min", 1e-6, "floor of SURCEC under its 0.65 power")


class Amtherm(NamedTuple):
    """``AMTHERM``'s outputs: the solution concentration ``SOILC`` (mg l-1), the buffer power
    ``BPOX`` with ``bpox_set`` (``KFLAG = 1`` with no adsorbed ammonium leaves it), ``IBP`` and the
    argument ``SPPM`` as the call leaves it."""

    soilc: Array
    bpox: Array
    bpox_set: Array
    ibp: Array
    sppm: Array


def amtherm(
    sppm: ArrayLike,
    pbd: ArrayLike,
    surcec: ArrayLike,
    kflag: int,
    sminc: ArrayLike,
    ibp: ArrayLike,
    c: SoilNiCoefficients = SOILNI_COEFFICIENTS,
) -> Amtherm:
    """The ammonium adsorption isotherm ``AMTHERM`` (``KFLAG`` 1: the soil, 2: the oxidised layer).

    Source: DSSAT-CSM v4.8.6.0 Soil/Inorganic_N/EQUIL2.for:313-383 (BSD-3).
    """
    sppm = jnp.asarray(sppm)
    surcec = jnp.asarray(surcec, sppm.dtype)
    effc = jnp.minimum(c.am_effc_max, c.am_effc_a * jnp.maximum(surcec, _CEC_MIN) ** c.am_effc_b)
    b = jnp.maximum(c.am_b0 - effc, c.am_b_min)
    bp1 = c.am_bp1_max * (1.0 - jnp.exp(-c.am_bp1_rate * surcec))
    conc = _divide(sppm - sminc, c.am_n_molar) * pbd
    low = (conc > c.am_c_low) & (conc < c.am_c_tiny)
    conc = jnp.where(low, 0.0, conc)
    sppm = jnp.where(low, jnp.asarray(sminc, sppm.dtype), sppm)
    conc = jnp.where((conc < c.am_c_small) & (conc > c.am_c_tiny), 0.0, conc)
    none = jnp.abs(conc) < c.am_c_tiny
    # ln of a positive concentration (a negative one below -0.1 has no isotherm: NaN in the reference)
    pos = conc > 0.0
    alnsol = jnp.minimum(b * jnp.log(jnp.where(pos, conc, 1.0)) - c.am_ln_a, _LN_SOLN_MAX)
    soln_nz = jnp.exp(alnsol)
    soilc = jnp.where(none, 0.0, jnp.minimum(soln_nz * c.am_soilc_molar, sppm - sminc))
    bp = jnp.where(none, bp1 + 1.0, jnp.maximum(conc / soln_nz, 1.0))
    ibp = jnp.asarray(ibp)
    if kflag == SOIL:
        # :371-380: IBP set once the buffer power falls below BP1 (the capped BP is not returned)
        ibp = jnp.where(bp < bp1, jnp.ones_like(ibp), ibp)
    bpox_set = jnp.logical_not(none) if kflag == SOIL else jnp.ones_like(none)
    return Amtherm(soilc=soilc, bpox=bp, bpox_set=bpox_set, ibp=ibp, sppm=sppm)


class Equil2(NamedTuple):
    """``EQUIL2``'s outputs without flood water: the amounts in the oxidised layer and in the whole
    top layer (kg[N] ha-1), ``IBP``, and the saved locals the call writes."""

    oxspec: Array
    sspec: Array
    ibp: Array
    locals: dict[str, Array]


def equil2(
    *,
    bd1: ArrayLike,
    surcec: ArrayLike,
    dlayr1: ArrayLike,
    ihday: ArrayLike,
    isi: int,
    oxlt: ArrayLike,
    oxmin3: ArrayLike,
    oxmin4: ArrayLike,
    sw1: ArrayLike,
    ibp: ArrayLike,
    oxspec: ArrayLike,
    sspec: ArrayLike,
    c: SoilNiCoefficients = SOILNI_COEFFICIENTS,
) -> Equil2:
    """``EQUIL2`` with ``FLOOD = 0`` for the species ``isi`` (1 urea, 2 nitrate, 3 ammonium; static).

    Source: DSSAT-CSM v4.8.6.0 Soil/Inorganic_N/EQUIL2.for:36-298 (BSD-3).
    """
    oxspec = jnp.asarray(oxspec)
    dt = oxspec.dtype
    a = lambda x: jnp.asarray(x, dt)  # noqa: E731
    bd1, surcec, dlayr_1, oxlt, sw1, sspec = a(bd1), a(surcec), a(dlayr1), a(oxlt), a(sw1), a(sspec)
    zero = jnp.zeros_like(oxspec)
    # :36-51 the conversion factors; the oxidised layer at least as concentrated as the soil
    fac1 = safe_div(1.0, bd1 * c.eq_conv * dlayr_1)
    oxfac = safe_div(1.0, bd1 * oxlt * c.eq_ox_conv)
    oxc = oxspec * oxfac
    sppm = sspec * fac1
    dlayr1_ = dlayr_1 - oxlt
    fac1 = safe_div(1.0, bd1 * c.eq_conv * dlayr1_)
    richer = sppm > oxc
    oxc = jnp.where(richer, sppm, oxc)
    oxspec = jnp.where(richer, safe_div(oxc, oxfac), oxspec)
    part = safe_div(dlayr1_, dlayr_1)
    # :54-85 the species
    smin = zero
    if isi == UREA:
        oxmin, xamt, fis, aqdc = zero, zero, c.eq_fis_urea, c.eq_aqdc_urea
    elif isi == NITRATE:
        oxmin, xamt, fis, aqdc = a(oxmin3), a(oxmin3), c.eq_fis_no3, c.eq_aqdc_no3
    else:
        oxmin, xamt, fis, aqdc = a(oxmin4), a(oxmin4), c.eq_fis_nh4, c.eq_aqdc_nh4
    # :87-90 litres of water on a hectare
    volsw = dlayr1_ * sw1 * c.eq_litre
    volox = oxlt * sw1 * c.eq_litre
    # :119-146 the oxidised layer and the rest of the layer
    oxspec = jnp.where(oxspec < c.eq_ox_tiny, 0.0, oxspec)
    short = (sspec - oxspec) < smin
    oxspec, sspec = (
        jnp.where(short, jnp.maximum(sspec - smin, oxmin), oxspec),
        jnp.where(short, smin, sspec - oxspec),
    )
    oxc = oxspec * oxfac
    sppm = sspec * fac1
    oxspp = (oxspec - oxmin) * fis
    oxsc = jnp.where(volox > 0.0, safe_div(oxspp, volox) * c.eq_mg_per_kg, 0.0)
    oxspp = jnp.where(oxspec < c.eq_ox_small, 0.0, oxspp)
    # :148-158 the ammonium isotherm of the soil and of the oxidised layer
    bps = jnp.ones_like(oxspec)
    soilc = zero
    loc: dict[str, Array] = {}
    if isi == AMMONIUM:
        oxminc = zero
        soil = amtherm(sppm, bd1, surcec, SOIL, oxminc, ibp, c)
        soilc, ibp, sppm = soil.soilc, soil.ibp, soil.sppm
        bps = jnp.where(soil.bpox_set, soil.bpox, bps)
        ox = amtherm(oxc, bd1, surcec, OXIDISED, oxminc, ibp, c)
        oxsc, bpoxl, oxc = ox.soilc, ox.bpox, ox.sppm
        bps = jnp.minimum(bpoxl, bps)
        loc.update(OXMINC=oxminc, BPOXL=bpoxl)
    # :163-186 the solution amounts and concentrations
    sspp = (sspec - smin) * fis
    sspp = jnp.where(sspp < c.eq_sspp_small, 0.0, sspp)
    if isi == AMMONIUM:
        oxspp = oxsc * volox * c.eq_kg_per_mg
        sspp = soilc * volsw * c.eq_kg_per_mg
        sspp = jnp.where(sspp < c.eq_sspp_small, 0.0, sspp)
    else:
        soilc = jnp.where(volsw > 0.0, safe_div(sspp, volsw) * c.eq_mg_per_kg, 0.0)
    soilc = jnp.maximum(soilc, 0.0)
    oxspp = jnp.where(oxspp < c.eq_sspp_small, 0.0, oxspp)
    # :226-244 the diffusion of the hour
    delx = dlayr1_ * c.eq_half - oxlt * c.eq_half
    delc = soilc - oxsc
    root = jnp.sqrt(jnp.where(sw1 > 0.0, sw1, 1.0))
    de = jnp.where(sw1 > 0.0, aqdc * c.eq_diff_unit * root * sw1 / bps, 0.0)
    flows = (jnp.abs(delc) > c.eq_diff_tiny) & (jnp.abs(de) > c.eq_diff_tiny)
    flux = safe_div(safe_div(delc, delx) * de * c.eq_diff_conv * c.eq_hours_per_day, jnp.asarray(ihday, dt))
    diffn = jnp.where(flows, flux, 0.0)
    # :246-260 limited to what the source holds
    into_soil = diffn < c.eq_dir_tiny
    diffn = jnp.where(
        into_soil,
        jnp.where((diffn + oxspec - oxmin) < c.eq_ox_left, oxmin - oxspec, diffn),
        jnp.where(diffn > sspec - smin, sspec - smin, diffn),
    )
    # :265-298 the amounts
    sspec = sspec - diffn
    sspec = jnp.where((smin - sspec) > c.eq_min_tiny, smin, sspec)
    oxspec = oxspec + diffn
    oxspec = jnp.where((oxmin - oxspec) > c.eq_min_tiny, oxmin, oxspec)
    oxc = oxspec * oxfac
    sspec = sspec + oxspec
    sppm = sspec * fac1
    loc.update(
        DLAYR1=dlayr1_, FAC1=fac1, OXFAC=oxfac, OXC=oxc, SPPM=sppm, PART=part, SMIN=smin, OXMIN=oxmin,
        XAMT=xamt, SAMT=zero, FIS=a(fis), AQDC=a(aqdc), VOLSW=volsw, VOLOX=volox, OXSPP=oxspp, OXSC=oxsc,
        BPS=bps, SSPP=sspp, SOILC=soilc, DELX=delx, DELC=delc, DE=de, DIFFN=diffn,
    )  # fmt: skip
    if isi != AMMONIUM:
        loc["BP"] = jnp.ones_like(oxspec)
    return Equil2(oxspec=oxspec, sspec=sspec, ibp=jnp.asarray(ibp), locals=loc)
