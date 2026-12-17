"""The kernels of DSSAT-CSM v4.8.6.0 ``SOILDYN`` without tillage: the organic matter content of a
layer, the bulk density of the mixture rule, the first-call values of RATE, the organic-matter block
of RATE and the update of the soil properties at INTEGR.

Every kernel works on the layers of the last axis (any leading batch axes) and is a pure function
of its arguments; padded layers (``active`` False, after the ``NLAYR`` real ones) give 0 with finite
gradients. The three divisions by ``BD DLAYR`` of the routine (``SOM_PCT`` :1031, :1105, :1133;
``OC`` :1202; ``KG2PPM`` :1368) go through one guarded denominator, :func:`per_layer_mass`, which is
0 where ``BD DLAYR`` is 0. A division by a coefficient is a true division (:func:`_divide`), as the
reference's ``/ 0.224`` and ``/ 2.65``, not a multiplication by a rounded reciprocal; with the
inputs in float32 and the operations run one by one (or compiled without fused multiply-add) each
statement rounds as the reference's ``REAL*4`` arithmetic does, left to right.

Source: DSSAT-CSM v4.8.6.0 Soil/SoilUtilities/SOILDYN.for (BSD-3, Copyright 1998-2026 DSSAT
Foundation, University of Florida, International Fertilizer Development Center).
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax.numpy as jnp
from jax.typing import ArrayLike
from jaxtyping import Array

from agrijax.core.depth_scan import depth_scan
from agrijax.core.grad import _divide, real4_store, safe_div

from .coefficients import SOILDYN_COEFFICIENTS, SoilDynCoefficients

__all__ = [
    "FirstCall",
    "SoilUpdate",
    "SomPending",
    "bd_mixture",
    "first_call",
    "kg2ppm_of",
    "layer_depths",
    "organic_carbon",
    "per_layer_mass",
    "porosity",
    "soil_update",
    "som_block",
    "som_percent",
]


class FirstCall(NamedTuple):
    """The values the first RATE call of the season saves (``SOILDYN.for:1026-1049``)."""

    som_pct_init: Array  # SOM_PCT_init [%]
    bd_calc_init: Array  # BD_calc_init [g cm-3]


class SomPending(NamedTuple):
    """The pending soil properties of the organic-matter block (``*_SOM``, :1073-1157) and two
    diagnostics of the day (not state): the layers in the ``dSOM >= 0.01`` branch and those whose
    bulk density a limit of :1119-1121 holds."""

    bd_som: Array
    dlayr_som: Array
    dul_som: Array
    ll_som: Array
    changed: Array  # bool: dSOM >= 0.01 on a real layer
    limited: Array  # bool: changed and BD_SOM held at one of the four limits


class SoilUpdate(NamedTuple):
    """The soil properties after ``SOILDYN`` INTEGR without tillage (:1200-1409)."""

    dlayr: Array
    ds: Array
    ll: Array
    dul: Array
    sat: Array
    bd: Array
    kg2ppm: Array
    oc: Array
    poros: Array


def _active(dlayr_init: ArrayLike) -> Array:
    return jnp.asarray(dlayr_init) > 0.0


def per_layer_mass(amount: ArrayLike, bd: ArrayLike, dlayr: ArrayLike) -> Array:
    """``amount / (BD DLAYR)``: an amount per hectare over the soil mass of the layer, the one
    guarded denominator of ``SOILDYN`` (0 where ``BD DLAYR = 0``, a padded layer; finite gradients
    on both sides).

    Source: DSSAT-CSM v4.8.6.0 Soil/SoilUtilities/SOILDYN.for:1031, 1105, 1133, 1202, 1368 (BSD-3).
    """
    return safe_div(amount, jnp.asarray(bd) * jnp.asarray(dlayr))


def kg2ppm_of(bd: ArrayLike, dlayr: ArrayLike, c: SoilDynCoefficients = SOILDYN_COEFFICIENTS) -> Array:
    """``KG2PPM = 10 / (BD DLAYR)``, 0 where ``BD DLAYR = 0`` (a padded layer).

    Source: DSSAT-CSM v4.8.6.0 Soil/SoilUtilities/SOILDYN.for:997, 1368 (BSD-3).
    """
    return per_layer_mass(c.kg2ppm_num, bd, dlayr)


def porosity(
    bd: ArrayLike,
    dul: ArrayLike,
    sat: ArrayLike,
    active: ArrayLike,
    c: SoilDynCoefficients = SOILDYN_COEFFICIENTS,
) -> Array:
    """``POROS = 1 - BD / 2.65``, ``SAT`` where that is below ``DUL``; 0 on padded layers
    (``active`` False).

    Source: DSSAT-CSM v4.8.6.0 Soil/SoilUtilities/SOILDYN.for:998-999, 1379-1380 (BSD-3).
    """
    poros = 1.0 - _divide(jnp.asarray(bd), c.particle_density)  # a true division, as the reference
    poros = jnp.where(poros < jnp.asarray(dul), jnp.asarray(sat), poros)
    return jnp.where(jnp.asarray(active), poros, 0.0)


def som_percent(
    somlit: ArrayLike, bd: ArrayLike, dlayr: ArrayLike, c: SoilDynCoefficients = SOILDYN_COEFFICIENTS
) -> Array:
    """``SOM_PCT = SomLit 1e-5 / (BD DLAYR) 100`` [%], the organic matter content of the layer from
    its mass ``SomLit`` [kg[OM] ha-1]; 0 on a padded layer.

    Source: DSSAT-CSM v4.8.6.0 Soil/SoilUtilities/SOILDYN.for:1031, 1105, 1133 (BSD-3).
    """
    return per_layer_mass(jnp.asarray(somlit) * c.som_conv, bd, dlayr) * c.som_percent


def bd_mixture(som_pct: ArrayLike, c: SoilDynCoefficients = SOILDYN_COEFFICIENTS) -> Array:
    """``BD_calc = 100 / (SOM_PCT / 0.224 + (100 - SOM_PCT) / 2.65)`` [g cm-3], the bulk density of a
    mixture of organic matter and mineral soil (``METHOD = 2``, :153). The denominator is positive
    for ``SOM_PCT >= 0``.

    Source: DSSAT-CSM v4.8.6.0 Soil/SoilUtilities/SOILDYN.for:1040, 1110-1111 (BSD-3).
    """
    s = jnp.asarray(som_pct)
    return c.mix_total / (_divide(s, c.om_density) + _divide(c.mix_total - s, c.mineral_density))


def first_call(
    somlit: ArrayLike,
    bd: ArrayLike,
    dlayr: ArrayLike,
    active: ArrayLike,
    c: SoilDynCoefficients = SOILDYN_COEFFICIENTS,
) -> FirstCall:
    """``SOM_PCT_init`` and ``BD_calc_init`` of the season's first RATE call from ``SomLit`` and the
    record's ``BD``, ``DLAYR`` at that call (the baseline); 0 on padded layers.

    Source: DSSAT-CSM v4.8.6.0 Soil/SoilUtilities/SOILDYN.for:1026-1049 (BSD-3).
    """
    act = jnp.asarray(active)
    pct = som_percent(somlit, bd, dlayr, c)
    bdc = bd_mixture(pct, c)
    return FirstCall(som_pct_init=jnp.where(act, pct, 0.0), bd_calc_init=jnp.where(act, bdc, 0.0))


def som_block(
    *,
    somlit: ArrayLike,
    somlit_init: ArrayLike,
    bd_som: ArrayLike,
    som_pct_init: ArrayLike,
    bd_calc_init: ArrayLike,
    bd_init: ArrayLike,
    dlayr_init: ArrayLike,
    dul_init: ArrayLike,
    ll_init: ArrayLike,
    coarse: ArrayLike,
    c: SoilDynCoefficients = SOILDYN_COEFFICIENTS,
) -> SomPending:
    """The organic-matter block of ``SOILDYN`` RATE, per layer (statements 1-9; ``bd_som`` is the
    carried ``BD_SOM``, the bulk density of the day before):

    1. ``dSOM = SomLit - SomLit_init``;
    2. ``dSOM < 0.01``: the pending values are the baseline ``*_INIT``; otherwise
    3. ``DLAYR_SOM = DLAYR_INIT + dSOM 4.46E-5``;
    4. ``SOM_PCT`` on yesterday's ``BD_SOM`` and the new ``DLAYR_SOM``;
    5. ``BD_SOM = BD_calc / BD_calc_init BD_INIT`` limited to
       ``[max(0.8 BD_INIT, 0.95), min(1.2 BD_INIT, 1.80)]``;
    7. ``SOM_PCT`` again on the new ``BD_SOM``, ``dOC = SOM_PCT - SOM_PCT_init``;
    8. ``DUL_SOM = DUL_INIT + 0.004966 dOC - 0.2423 dBD`` (coarse) or ``+ 0.002208 dOC - 0.1434 dBD``;
    9. ``LL_SOM = LL_INIT + 0.002228 dOC + 0.02671 dBD``,

    with ``dBD = BD_SOM - BD_INIT``. ``DS_SOM`` (statement 6) is read only by the tillage branch and
    is not formed. Padded layers (``DLAYR_INIT = 0``) give 0. Both sides of every select are finite:
    ``BD_calc_init = 0`` (a padded layer) gives a quotient of 0, and a reset layer is computed on its
    baseline thickness.

    Source: DSSAT-CSM v4.8.6.0 Soil/SoilUtilities/SOILDYN.for:1073-1157 (BSD-3).
    """
    somlit = jnp.asarray(somlit)
    bd_init = jnp.asarray(bd_init)
    dlayr_init = jnp.asarray(dlayr_init)
    dul_init = jnp.asarray(dul_init)
    ll_init = jnp.asarray(ll_init)
    act = _active(dlayr_init)
    dsom = somlit - jnp.asarray(somlit_init)  # statement 1
    changed = act & ~(dsom < c.dsom_min)  # statement 2, NaN-free inputs: dSOM >= 0.01
    # statement 3; the gain of a reset layer is not used, and 0 there keeps SOM_PCT >= 0 and the
    # denominator of BD_calc positive on that side of the select whatever the loss
    dlayr = dlayr_init + jnp.where(changed, dsom, 0.0) * c.dlayr_per_som
    pct = som_percent(somlit, bd_som, dlayr, c)  # statement 4, yesterday's BD_SOM
    bd_calc = bd_mixture(pct, c)  # statement 5
    raw = safe_div(bd_calc, bd_calc_init) * bd_init
    upper = jnp.minimum(jnp.minimum(raw, bd_init * c.bd_max_rel), c.bd_max)
    bd = jnp.maximum(jnp.maximum(upper, bd_init * c.bd_min_rel), c.bd_min)
    dbd = bd - bd_init
    doc = som_percent(somlit, bd, dlayr, c) - jnp.asarray(som_pct_init)  # statement 7
    ddul = jnp.where(  # statement 8
        jnp.asarray(coarse),
        c.dul_doc_coarse * doc - c.dul_dbd_coarse * dbd,
        c.dul_doc_fine * doc - c.dul_dbd_fine * dbd,
    )
    dll = c.ll_doc * doc + c.ll_dbd * dbd  # statement 9
    zero = jnp.zeros_like(bd_init)
    keep = lambda new, base: jnp.where(changed, new, jnp.where(act, base, zero))  # noqa: E731
    return SomPending(
        bd_som=keep(bd, bd_init),
        dlayr_som=keep(dlayr, dlayr_init),
        dul_som=keep(dul_init + ddul, dul_init),
        ll_som=keep(ll_init + dll, ll_init),
        changed=changed,
        limited=changed & (bd != raw),
    )


def som_rate_pending(on: bool, current: SomPending, **block: Any) -> SomPending:
    """The pending values after RATE: :func:`som_block` (keywords ``block``) when the block runs
    (``on``, a static switch: ``MEINF`` in ``R``, ``S``, ``M``), else ``current`` unchanged (the block is
    skipped, the ``*_SOM`` keep their values; ``changed`` and ``limited`` False).

    Source: DSSAT-CSM v4.8.6.0 Soil/SoilUtilities/SOILDYN.for:1056, 1160 (BSD-3).
    """
    if on:
        return som_block(**block)
    no = jnp.zeros(jnp.shape(current.bd_som), bool)
    return current._replace(changed=no, limited=no)


def organic_carbon(
    somlitc: ArrayLike, bd: ArrayLike, dlayr: ArrayLike, c: SoilDynCoefficients = SOILDYN_COEFFICIENTS
) -> Array:
    """``OC = SomLitC 1e-5 / (BD DLAYR) 100`` [%] of the layers, from the carbon ``SomLitC``
    [kg[C] ha-1] of the layers (the surface entry 0 of the reference's ``SomLitC(0:NL)`` left out)
    on the bulk density and thickness of before the day's update; 0 on a padded layer.

    Source: DSSAT-CSM v4.8.6.0 Soil/SoilUtilities/SOILDYN.for:1200-1203 (BSD-3).
    """
    return per_layer_mass(jnp.asarray(somlitc) * c.oc_conv, bd, dlayr) * c.oc_percent


def layer_depths(dlayr: ArrayLike, active: ArrayLike) -> Array:
    """``DS(1) = DLAYR(1)``, ``DS(L) = DS(L-1) + DLAYR(L)``: the depth of each layer bottom, a
    running sum added layer by layer in the reference's order (a parallel prefix sum rounds
    differently in float32); 0 on padded layers.

    Source: DSSAT-CSM v4.8.6.0 Soil/SoilUtilities/SOILDYN.for:1370-1375 (BSD-3).
    """
    d = jnp.moveaxis(jnp.asarray(dlayr), -1, 0)
    c0 = jnp.zeros(d.shape[1:], d.dtype)
    _, ds = depth_scan(lambda acc, x: (acc + x, acc + x), c0, d)
    return jnp.where(jnp.asarray(active), jnp.moveaxis(ds, 0, -1), 0.0)


def soil_update(
    *,
    pending: SomPending | tuple[ArrayLike, ArrayLike, ArrayLike, ArrayLike],
    bd: ArrayLike,
    dlayr: ArrayLike,
    sat: ArrayLike,
    somlitc: ArrayLike,
    active: ArrayLike,
    c: SoilDynCoefficients = SOILDYN_COEFFICIENTS,
    real4: bool = False,
) -> SoilUpdate:
    """``SOILDYN`` INTEGR without tillage: ``OC`` on the record's ``BD``, ``DLAYR`` of before the
    update (``bd``, ``dlayr``, :1202), then ``BD = BD_SOM``, ``DLAYR = DLAYR_SOM`` (:1356-1357),
    ``DUL = DUL_SOM``, ``LL = LL_SOM`` (:1360-1361), ``KG2PPM`` (:1368), ``DS`` (:1371-1375),
    ``POROS`` on the record's ``SAT`` (:1379-1380), then the protections ``SAT = DUL + 0.01`` where
    ``DUL > SAT`` (:1383-1389) and ``LL = DUL - 0.01`` where ``LL > DUL`` (:1390-1396). ``sat`` is
    the record's ``SAT`` (not reset without tillage, so a protected value stays); ``somlitc`` the
    carbon of the layers (``[n_layer]``). Padded layers give 0. With ``real4`` (a static switch) every
    field is stored as a ``REAL*4`` value (:func:`~agrijax.core.grad.real4_store`: ``SOILPROP`` and
    the routine's arrays are ``REAL``); only the record is rounded, the carried locals (``BD_SOM``,
    ``DLAYR_SOM``, ``DUL_SOM``, ``LL_SOM``, ``SOM_PCT_init``, ``BD_calc_init``, ``SomLit_init``) stay
    unrounded in a float64 run. In float32 it is the identity. ``KG2PPM`` is computed in float64 from the
    unrounded ``BD`` and ``DLAYR`` and rounded once, where the REAL*4 engine evaluates
    ``10/(BD*DLAYR)`` on its REAL*4 ``BD`` and ``DLAYR``: the stored value can differ by one ``REAL*4``
    unit (1 ulp, measured on 33 of the 43 nitrogen-on maize treatments, relative at most 7.4e-7); left
    as it is.

    Source: DSSAT-CSM v4.8.6.0 Soil/SoilUtilities/SOILDYN.for:1193-1409 without the tillage branch
    :1215-1353 (BSD-3).
    """
    bd_som, dlayr_som, dul_som, ll_som = (jnp.asarray(x) for x in tuple(pending)[:4])
    act = jnp.asarray(active)
    zero = jnp.zeros_like(bd_som)
    keep = lambda x: jnp.where(act, x, zero)  # noqa: E731
    oc = organic_carbon(somlitc, bd, dlayr, c)
    bd_new, dlayr_new, dul, ll = keep(bd_som), keep(dlayr_som), keep(dul_som), keep(ll_som)
    sat_old = keep(jnp.asarray(sat))
    poros = porosity(bd_new, dul, sat_old, act, c)
    sat_new = jnp.where((dul - sat_old) > 0.0, dul + c.clamp_margin, sat_old)
    ll_new = jnp.where((ll - dul) > 0.0, dul - c.clamp_margin, ll)
    out = SoilUpdate(
        dlayr=dlayr_new,
        ds=layer_depths(dlayr_new, act),
        ll=keep(ll_new),
        dul=dul,
        sat=keep(sat_new),
        bd=bd_new,
        kg2ppm=kg2ppm_of(bd_new, dlayr_new, c),
        oc=keep(oc),
        poros=poros,
    )
    if real4:  # static switch: the REAL*4 store of SOILPROP (ModuleDefs.for, REAL soil arrays)
        out = SoilUpdate(*(real4_store(x) for x in out))
    return out
