"""``SoilOrg`` RATE: the day's additions to the litter and the decomposition of the litter and the humus
(DSSAT-CSM v4.8.6.0 CERES-Godwin).

Per layer (``S/CERES_OrganicMatter/SoilOrg.for:336-736``), on the start-of-day ``SW``, yesterday's
``ST``, yesterday's mineral nitrogen and the phase-``soil`` ``LL``, ``DUL``, ``SAT``:

* the senesced matter of yesterday's crop (``SENESCE``, ``:336-371``): the surface part to the surface
  litter (``DLTSRF``), the root part to the litter pools with the crop's fractions ``SEN_PRCHO``,
  ``SEN_PRCEL``, ``SEN_PRLIG`` and its nitrogen to ``FON``; the applied organic matter of the day
  (``OMAData`` on ``YRDOY == ResDAT``, ``:374-404``) likewise with the residue type's fractions;
* the soil water factor ``WFSOM`` (``:491-513``, ``AD = LL SWEF`` in the top layer), the pH factor
  ``PHMIN = PH / 3 - 1.1`` (``:520``), both in ``[0, 1]``, and the temperature factor
  ``TFSOM = (ST - 5) / 30`` in ``[0, 1]``, 0 below 5 degC (``:529-531``);
* with litter (``FOM >= 1e-3``, ``:548``): ``CMF = WFSOM + 0.25`` in ``[0, 1]``, the C:N ratio
  ``CNR = 0.4 FOM / (FON + SNO3 + SNH4)`` and its factor ``CNRF = min(EXP(-0.693 (CNR - 25) / 25), 1)``
  (``:550-564``), ``DECFACT = TFSOM WFSOM CNRF`` (0 below 5 kg ha-1 of litter, ``:571-575``), the
  decomposed fraction ``FOMFRAC`` (``:578-580``) and the immobilisation ``IMMOBN = FOMFRAC FOM (0.02 -
  FON / FOM)`` limited to the mineral nitrogen of the layer (``:596-616``); each pool loses ``FPOOL
  DECFACT RD`` and ``FON`` changes by ``DLTNI1 = IMMOBN - FOMFRAC FON`` (``:623-645``);
* the humus loses ``HUMFRAC = DMINR TFSOM CMF DMOD PHMIN`` of its carbon and nitrogen and gains 20 % of
  the decomposed litter carbon and nitrogen (``:673-696``); the net release ``NNOM = -DLTNI1 - DLTNI2``
  is the day's mineralisation ``MNR`` (positive) or immobilisation ``IMM`` (``:711-719``).

The flooded branches (``FLOOD > 0``: ``WFSOM = 0.75``, ``PHMIN = 1``, ``REQN = 0.01``), the algae
nitrogen of a flood (``:407``), the phosphorus (``N_ELEMS > 1``), tillage (``:412-473``) and the CO2 of
the decomposition (``newCO2``, read only by ``MethaneDynamics`` and the carbon balance) are not ported.

Source: DSSAT-CSM v4.8.6.0 Soil/CERES_OrganicMatter/SoilOrg.for:336-736 (BSD-3).
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax.numpy as jnp
from jax.typing import ArrayLike
from jaxtyping import Array

from agrijax.core.grad import _divide, safe_div

from .coefficients import SOILORG_COEFFICIENTS, SoilOrgCoefficients

__all__ = [
    "Additions",
    "Decomposition",
    "litter_additions",
    "ph_factor",
    "som_decomposition",
    "temp_factor",
    "water_factor",
]


class Additions(NamedTuple):
    """The day's additions to the litter before the decomposition (``:336-404``)."""

    dltfpool: Array  # kg ha-1 d-1, [n_layer, 3]
    dltfon: Array  # kg ha-1 d-1, [n_layer]
    dltsrf: Array  # kg ha-1 d-1, surface
    dltsrfn: Array  # kg ha-1 d-1, surface
    cumsenwt: Array  # kg ha-1
    cumsenn: Array  # kg ha-1


class Decomposition(NamedTuple):
    """The day's rates after the decomposition of the litter and the humus (``:487-736``)."""

    dltfpool: Array  # kg ha-1 d-1, [n_layer, 3]
    dltfon: Array  # kg ha-1 d-1
    dlthumc: Array  # kg ha-1 d-1
    dlthume: Array  # kg ha-1 d-1
    mnr: Array  # kg ha-1 d-1
    imm: Array  # kg ha-1 d-1
    tominfom: Array  # kg ha-1 d-1
    tominsom: Array  # kg ha-1 d-1
    tnimbsom: Array  # kg ha-1 d-1
    wfsom: Array  # -
    tfsom: Array  # -
    cnrf: Array  # -
    decfact: Array  # -
    fomfrac: Array  # -
    immobn: Array  # kg ha-1 d-1
    cmf: Array  # -


def _as(x: Any, like: Array) -> Array:
    return jnp.asarray(x, like.dtype)


def litter_additions(
    *,
    sen_wt: ArrayLike,
    sen_n: ArrayLike,
    sen_frac: ArrayLike,
    res_day: ArrayLike,
    res_wt: ArrayLike,
    res_n: ArrayLike,
    res_frac: ArrayLike,
    cumsenwt: ArrayLike,
    cumsenn: ArrayLike,
    active: ArrayLike,
) -> Additions:
    """The senesced matter ``sen_wt``, ``sen_n`` (``SENESCE % ResWt``, ``ResE(:, N)`` on the surface
    layer 0 and the layers, ``[n_layer + 1]``) and the day's application ``res_wt``, ``res_n`` (``OMAData``,
    added on ``res_day``) as the starting rates of the litter (``DLTFPOOL``, ``DLTFON``, ``DLTSRF``,
    ``DLTSRFN``) and the season's senesced totals.

    Source: DSSAT-CSM v4.8.6.0 Soil/CERES_OrganicMatter/SoilOrg.for:336-404 (BSD-3).
    """
    sen_wt, sen_n, res_wt, res_n = (jnp.asarray(x) for x in (sen_wt, sen_n, res_wt, res_n))
    active = jnp.asarray(active)
    zl = jnp.zeros((*sen_wt.shape[:-1], sen_wt.shape[-1] - 1), sen_wt.dtype)
    lw = jnp.where(active, sen_wt[..., 1:], zl)
    ln = jnp.where(active, sen_n[..., 1:], zl)
    any_sen = jnp.sum(sen_wt, axis=-1) > 0.0
    frac = _as(sen_frac, sen_wt)
    dltfpool = jnp.where(any_sen[..., None, None], lw[..., None] * frac[..., None, :], 0.0)
    dltfon = jnp.where(any_sen[..., None], ln, 0.0)
    dltsrf = jnp.where(any_sen, sen_wt[..., 0], 0.0)
    dltsrfn = jnp.where(any_sen, sen_n[..., 0], 0.0)
    cumsenwt = jnp.where(any_sen, (jnp.asarray(cumsenwt) + sen_wt[..., 0]) + jnp.sum(lw, axis=-1), cumsenwt)
    cumsenn = jnp.where(any_sen, (jnp.asarray(cumsenn) + sen_n[..., 0]) + jnp.sum(ln, axis=-1), cumsenn)
    day = jnp.asarray(res_day, bool)
    rw = jnp.where(active, res_wt[..., 1:], zl)
    rn = jnp.where(active, res_n[..., 1:], zl)
    rfrac = _as(res_frac, sen_wt)
    dltfpool = jnp.where(day[..., None, None], dltfpool + rw[..., None] * rfrac[..., None, :], dltfpool)
    dltfon = jnp.where(day[..., None], dltfon + rn, dltfon)
    dltsrf = jnp.where(day, dltsrf + res_wt[..., 0], dltsrf)
    dltsrfn = jnp.where(day, dltsrfn + res_n[..., 0], dltsrfn)
    return Additions(dltfpool, dltfon, dltsrf, dltsrfn, jnp.asarray(cumsenwt), jnp.asarray(cumsenn))


def water_factor(
    sw: ArrayLike,
    ll: ArrayLike,
    dul: ArrayLike,
    sat: ArrayLike,
    swef: ArrayLike,
    c: SoilOrgCoefficients = SOILORG_COEFFICIENTS,
) -> Array:
    """The soil water factor ``WFSOM`` of each layer (the top layer's air-dry limit ``LL SWEF``), in
    ``[0, 1]``.

    Source: DSSAT-CSM v4.8.6.0 Soil/CERES_OrganicMatter/SoilOrg.for:491-513, 524 (BSD-3).
    """
    sw, ll, dul, sat = (jnp.asarray(x) for x in (sw, ll, dul, sat))
    top = jnp.arange(sw.shape[-1]) == 0
    ad = jnp.where(top, ll * jnp.asarray(swef)[..., None], ll)
    dry = safe_div(sw - ad, dul - ad)
    xl = safe_div(sw - dul, sat - dul)
    wet = 1.0 - c.wfsom_wet_slope * xl
    w = jnp.where(sw <= dul, dry, wet)
    return jnp.maximum(jnp.minimum(w, 1.0), 0.0)


def ph_factor(ph: ArrayLike, c: SoilOrgCoefficients = SOILORG_COEFFICIENTS) -> Array:
    """The pH factor of the humus decomposition ``PHMIN = PH / 3 - 1.1`` in ``[0, 1]``.

    Source: DSSAT-CSM v4.8.6.0 Soil/CERES_OrganicMatter/SoilOrg.for:520, 525 (BSD-3).
    """
    p = _divide(jnp.asarray(ph), c.phmin_scale) - c.phmin_offset  # a true division
    return jnp.maximum(jnp.minimum(p, 1.0), 0.0)


def temp_factor(st: ArrayLike, c: SoilOrgCoefficients = SOILORG_COEFFICIENTS) -> Array:
    """The temperature factor ``TFSOM = (ST - 5) / 30`` in ``[0, 1]``, 0 below 5 degC.

    Source: DSSAT-CSM v4.8.6.0 Soil/CERES_OrganicMatter/SoilOrg.for:529-531 (BSD-3).
    """
    st = jnp.asarray(st)
    t = _divide(st - c.tfsom_st_min, c.tfsom_st_range)  # a true division
    t = jnp.maximum(jnp.minimum(t, 1.0), 0.0)
    return jnp.where(st < c.tfsom_cold, 0.0, t)


def som_decomposition(
    *,
    fpool: ArrayLike,
    fon: ArrayLike,
    ssomc: ArrayLike,
    ssome: ArrayLike,
    add: Additions,
    snh4no3: ArrayLike,
    wfsom: ArrayLike,
    tfsom: ArrayLike,
    phmin: ArrayLike,
    dmod: ArrayLike,
    active: ArrayLike,
    c: SoilOrgCoefficients = SOILORG_COEFFICIENTS,
) -> Decomposition:
    """The day's decomposition of the litter and the humus of each layer on the rates ``add`` of the
    additions, with ``snh4no3`` the mineral nitrogen of the layer (``SNO3 + SNH4`` from yesterday's
    concentrations, not below 0).

    Source: DSSAT-CSM v4.8.6.0 Soil/CERES_OrganicMatter/SoilOrg.for:546-736 (BSD-3).
    """
    fpool, fon = jnp.asarray(fpool), jnp.asarray(fon)
    ssomc, ssome = jnp.asarray(ssomc), jnp.asarray(ssome)
    snh4no3, wfsom, tfsom, phmin = (jnp.asarray(x) for x in (snh4no3, wfsom, tfsom, phmin))
    active = jnp.asarray(active)
    a = lambda x: _as(x, fon)  # noqa: E731  (the reference's REAL*4 constants)
    zero = jnp.zeros_like(fon)
    f1, f2, f3 = fpool[..., 0], fpool[..., 1], fpool[..., 2]
    fom = (f1 + f2) + f3
    has = active & (fom >= c.fom_min)
    fom_s = jnp.where(has, fom, 1.0)
    cmf = jnp.where(has, jnp.maximum(jnp.minimum(wfsom + c.cmf_offset, 1.0), 0.0), 1.0)
    # C:N ratio of the litter with the mineral nitrogen, and its factor (:556-564)
    nsum = fon + snh4no3
    cn_ok = nsum > c.cnr_n_min
    cnr = jnp.where(cn_ok, (a(c.fom_c_frac) * fom) / jnp.where(cn_ok, nsum, 1.0), a(c.cnr_default))
    # EXP on a clamped argument: CNRF is 1 for an argument above 0 (C:N below the critical ratio), so
    # the clamp changes no value and keeps EXP and its tangent finite for any input
    arg = -_divide(a(c.cnrf_slope) * (cnr - a(c.cnr_crit)), c.cnr_crit)
    cnrf = jnp.minimum(jnp.exp(jnp.minimum(arg, 0.0)), 1.0)
    decfact = jnp.where(fom < c.fom_decomp_min, 0.0, tfsom * wfsom * cnrf)
    decfact = jnp.where(has, decfact, 0.0)
    rate = (f1 * a(c.rdcho) + f2 * a(c.rdcel)) + f3 * a(c.rdlig)
    fomfrac = jnp.where(has, (decfact * rate) / fom_s, 0.0)
    # immobilisation, limited to the mineral nitrogen (:596-616)
    immobn = jnp.maximum((fomfrac * fom) * (a(c.reqn) - fon / fom_s), 0.0)
    ni_avail = jnp.maximum(0.0, snh4no3)
    short = has & (immobn > ni_avail)
    redfact = safe_div(ni_avail, immobn)
    immobn = jnp.where(short, ni_avail, immobn)
    fomfrac = jnp.where(short, fomfrac * redfact, fomfrac)
    decfact = jnp.where(short, decfact * redfact, decfact)
    immobn = jnp.where(has, immobn, 0.0)
    d1 = (f1 * decfact) * a(c.rdcho)
    d2 = (f2 * decfact) * a(c.rdcel)
    d3 = (f3 * decfact) * a(c.rdlig)
    decomp = jnp.stack([d1, d2, d3], axis=-1)
    dltfpool = jnp.where(has[..., None], add.dltfpool - decomp, add.dltfpool)
    dltfom = jnp.where(has, (d1 + d2) + d3, 0.0)
    dltni1 = jnp.where(has, immobn - fomfrac * fon, 0.0)
    dltfon = jnp.where(has, add.dltfon + dltni1, add.dltfon)
    # humus (:673-696)
    humfrac = (((a(c.dminr) * tfsom) * cmf) * jnp.asarray(dmod, fon.dtype)) * phmin
    dlthumc = (zero - humfrac * ssomc) + (a(c.hum_c_share) * a(c.fom_c_frac)) * dltfom
    dltni2 = -(humfrac * ssome) + (a(c.hum_n_share) * fomfrac) * fon
    dlthumc = jnp.where(active, dlthumc, zero)
    dltni2 = jnp.where(active, dltni2, zero)
    nnom = -dltni1 - dltni2
    mnr = jnp.where(nnom >= 0.0, nnom, zero)
    imm = jnp.where(nnom >= 0.0, zero, -nnom)
    tominfom = jnp.sum(jnp.where(dltni1 < 0.0, -dltni1, zero), axis=-1)
    tominsom = jnp.sum(jnp.where(dltni2 < 0.0, -dltni2, zero), axis=-1)
    tnimbsom = jnp.sum(jnp.where(dltni1 < 0.0, zero, dltni1) + jnp.where(dltni2 < 0.0, zero, dltni2), axis=-1)
    return Decomposition(
        dltfpool=dltfpool, dltfon=dltfon, dlthumc=dlthumc, dlthume=dltni2, mnr=mnr, imm=imm,
        tominfom=tominfom, tominsom=tominsom, tnimbsom=tnimbsom, wfsom=wfsom, tfsom=tfsom, cnrf=cnrf,
        decfact=decfact, fomfrac=fomfrac, immobn=immobn, cmf=cmf,
    )  # fmt: skip
