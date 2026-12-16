"""Season initialisation of the DSSAT-CSM v4.8.6.0 CERES soil organic matter: ``SoilOrg`` SEASINIT.

``SoilOrg`` SEASINIT (``S/CERES_OrganicMatter/SoilOrg.for:237-309``) takes the senesced-matter
chemistry of the crop from ``IPSOIL`` (``:244-254``; :class:`~agrijax.iface.nitrogen.SoilOmInitial`
``sen_frac``), forms ``SWEF`` from the SEASINIT top layer (``:261``), calls ``SoilOrg_init``
(``S/CERES_OrganicMatter/SoilOrg_init.for:40``, called ``:263``), zeroes the rates and the
senescence totals, then runs its integration block once (``:757-865``, ``SEASINIT .OR. INTEGR``) and
the season start of the organic nitrogen balance (``SoilNoPoBal`` SEASINIT,
``S/SoilUtilities/SoilNoPoBal.for:111-180``, from the OUTPUT block ``SoilOrg.for:883-899``). ``SoilOrg_init``
(non-sequenced runs, ``SoilOrg_init.for:113-402``, 448-454):

* the initial surface residue ``ICRES`` (above 1e-3 kg ha-1) is split into the incorporated share
  ``RESSOL = ICRES ICRIP / 100`` and the surface share ``RESSRF = ICRES - RESSOL`` (the mulch), each with
  ``ICREN`` % nitrogen (``:160-243``); ``RESSOL`` (above 0.001) is spread evenly over the incorporation
  depth ``max(ICRID, DS(1))`` (``:257-282``);
* the root and nodule residue ``ICRT + ICNOD`` (above 1e-4) is spread over the profile by
  ``WRN = EXP(-3 z / DEPMAX) BD DLAYR`` at the layer midpoints, with ``ICRT RCN / 100`` and ``0.30 /
  6.25 ICNOD`` nitrogen (``:288-324``);
* the humus carbon ``SSOMC = OC 1000 BD DLAYR`` and nitrogen ``SSOME = TotOrgN`` (the soil's organic
  nitrogen, ``SOILDYN``: ``(TOTN 1e4 - NO3 - NH4) / KG2PPM`` with ``NO3``, ``NH4`` at least 0.01,
  ``S/SoilUtilities/SOILDYN.for:740-755``) with a C:N ratio of at least 10, else ``SSOMC / 10``; at
  least 0.01 (``:329-369``);
* the litter pools ``FPOOL = FOM (PRCHO, PRCEL, PRLIG)`` with the previous crop's fractions
  (``:448-452``).

Source: DSSAT-CSM v4.8.6.0 Soil/CERES_OrganicMatter/SoilOrg.for, SoilOrg_init.for;
Soil/SoilUtilities/SOILDYN.for, SoilNoPoBal.for (BSD-3).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, NamedTuple

import equinox as eqx
import jax.numpy as jnp
from jax.typing import ArrayLike
from jaxtyping import Array

from agrijax.core.grad import _divide, safe_div
from agrijax.core.process import process
from agrijax.iface.nitrogen import SomNFlux

from .coefficients import SOILORG_COEFFICIENTS, SoilOrgCoefficients
from .integrate import _integr_new, _replaced, som_integration
from .state import SoilOmParams, SoilOmState

__all__ = [
    "INIT_WRITES",
    "SoilOrgInit",
    "soil_om_initial",
    "soilorg_init",
    "soilorg_init_layers",
    "swef_initial",
    "totorgn",
]


class SoilOrgInit(NamedTuple):
    """The outputs of ``SoilOrg_init`` on the layers (``SoilOrg_init.for:113-454``)."""

    fom: Array  # kg ha-1, litter dry matter
    fon: Array  # kg ha-1
    fpool: Array  # kg ha-1, [n_layer, 3]
    ssomc: Array  # kg ha-1
    ssome: Array  # kg ha-1
    cnrat: Array  # -
    mulchmass: Array  # kg ha-1
    mulchn: Array  # kg ha-1


def swef_initial(dlayr1: ArrayLike, c: SoilOrgCoefficients = SOILORG_COEFFICIENTS) -> Array:
    """``SWEF = 0.9 - 0.00038 (DLAYR(1) - 30)^2`` from the SEASINIT top layer.

    Source: DSSAT-CSM v4.8.6.0 Soil/CERES_OrganicMatter/SoilOrg.for:261 (BSD-3).
    """
    d = jnp.asarray(dlayr1) - c.swef_dlayr_ref
    return c.swef_max - c.swef_curv * (d * d)


def totorgn(
    totn: ArrayLike,
    no3: ArrayLike,
    nh4: ArrayLike,
    bd: ArrayLike,
    dlayr: ArrayLike,
    active: ArrayLike,
    c: SoilOrgCoefficients = SOILORG_COEFFICIENTS,
) -> Array:
    """The soil's organic nitrogen ``TotOrgN`` [kg ha-1] of ``SOILDYN`` SEASINIT from the total nitrogen
    ``TOTN`` [%] and the initial ``NO3``, ``NH4`` [mg kg-1] as ``SOILDYN`` reads them; ``-99`` where
    ``TOTN`` is not above 1e-5 (and on padded layers).

    Source: DSSAT-CSM v4.8.6.0 Soil/SoilUtilities/SOILDYN.for:740-755 (BSD-3).
    """
    totn, bd, dlayr = jnp.asarray(totn), jnp.asarray(bd), jnp.asarray(dlayr)
    a = lambda x: jnp.asarray(x, totn.dtype)  # noqa: E731
    kg2ppm = safe_div(a(c.ppm_per_kg), bd * dlayr)
    no3 = jnp.maximum(jnp.asarray(no3), a(c.totorgn_ppm_floor))
    nh4 = jnp.maximum(jnp.asarray(nh4), a(c.totorgn_ppm_floor))
    org = safe_div(((totn * a(c.ppm_per_pct)) - no3) - nh4, kg2ppm)
    org = jnp.maximum(0.0, org)
    known = jnp.asarray(active) & (totn > c.totn_min)
    return jnp.where(known, org, a(c.totorgn_missing))


def soilorg_init_layers(
    params: SoilOmParams,
    dlayr: ArrayLike,
    ds: ArrayLike,
    c: SoilOrgCoefficients = SOILORG_COEFFICIENTS,
) -> SoilOrgInit:
    """``SoilOrg_init`` on the layers with ``dlayr > 0`` (the SEASINIT ``DLAYR``, ``DS``); padded layers
    hold nothing.

    Source: DSSAT-CSM v4.8.6.0 Soil/CERES_OrganicMatter/SoilOrg_init.for:113-454 (BSD-3).
    """
    p = params.initial
    dlayr = jnp.asarray(dlayr)
    dt = dlayr.dtype
    a = lambda x: jnp.asarray(x, dt)  # noqa: E731
    ds = jnp.asarray(ds, dt)
    bd = jnp.asarray(p.bd, dt)
    active = dlayr > 0.0
    zero = jnp.zeros_like(dlayr)
    nlayr = jnp.sum(active.astype(jnp.int32))
    # surface residue: incorporated and surface shares (:160-243)
    icres, icrip, icren = a(p.icres), a(p.icrip), a(p.icren)
    some = icres > c.icres_min
    ressol = jnp.where(some, _divide(icres * icrip, c.pct), 0.0)
    nfrac = _divide(icren, c.pct)
    ressoln = jnp.where(some, nfrac * ressol, 0.0)
    ressrf = jnp.where(some, icres - ressol, 0.0)
    ressrfn = jnp.where(some, nfrac * ressrf, 0.0)
    # the incorporated share spread evenly over the incorporation depth (:257-282)
    resdepth = jnp.maximum(a(p.icrid), ds[..., 0])
    depth = jnp.cumsum(jnp.where(active, dlayr, zero), axis=-1)
    hold = jnp.concatenate([jnp.zeros_like(depth[..., :1]), depth[..., :-1]], axis=-1)
    reached = active & (hold < resdepth[..., None])
    rd = resdepth[..., None]
    factor = jnp.where(rd <= depth, safe_div(rd - hold, rd), safe_div(dlayr, rd))
    factor = jnp.where(reached & (ressol > c.ressol_min)[..., None], factor, zero)
    fom = zero + ressol[..., None] * factor
    fon = zero + ressoln[..., None] * factor
    # root and nodule residue spread over the profile (:288-324)
    icrt, icnod = a(p.icrt), a(p.icnod)
    roots = (icrt + icnod) > c.root_res_min
    icrtn = _divide(icrt * a(p.init_rcn), c.pct)
    ds_above = jnp.concatenate([jnp.zeros_like(ds[..., :1]), ds[..., :-1]], axis=-1)
    mid = ds_above + _divide(dlayr, c.layer_mid)
    idx = jnp.arange(dlayr.shape[-1])
    depmax = jnp.sum(jnp.where(idx == nlayr - 1, ds, zero), axis=-1)
    expo = -(a(c.root_res_decay) * mid) / jnp.where(depmax > 0.0, depmax, 1.0)[..., None]
    wrn = jnp.where(active, (jnp.exp(jnp.minimum(expo, 0.0)) * bd) * dlayr, zero)
    wsum = jnp.sum(wrn, axis=-1)
    rfac = safe_div(wrn, wsum[..., None])
    nod_n = _divide(a(c.nodule_n_protein), c.protein_per_n) * icnod
    fom = jnp.where(roots[..., None], fom + (icrt + icnod)[..., None] * rfac, fom)
    fon = jnp.where(roots[..., None], fon + (icrtn + nod_n)[..., None] * rfac, fon)
    # humus carbon and nitrogen (:329-369)
    ssomc = jnp.where(active, ((jnp.asarray(p.oc, dt) * a(c.ssomc_per_oc)) * bd) * dlayr, zero)
    org = totorgn(p.totn, params.n_initial.no3_init, params.n_initial.nh4_init, bd, dlayr, active, c)
    known = org > c.totorgn_min
    cn_min = a(c.humus_cn_min)
    cnrat_k = safe_div(ssomc, jnp.where(known, org, 1.0))
    low = cnrat_k < cn_min
    ssome = jnp.where(known & ~low, org, _divide(ssomc, c.humus_cn_min))
    cnrat = jnp.where(known & ~low, cnrat_k, cn_min)
    ssome = jnp.where(active, jnp.maximum(ssome, a(c.ssome_min)), zero)
    cnrat = jnp.where(active, cnrat, zero)
    # litter pools (:448-452)
    frac = jnp.asarray(p.init_frac, dt)
    fpool = fom[..., None] * frac[..., None, :]
    return SoilOrgInit(
        fom=fom, fon=fon, fpool=fpool, ssomc=ssomc, ssome=ssome, cnrat=cnrat, mulchmass=ressrf, mulchn=ressrfn
    )


#: the state paths ``soilorg_init`` writes: every own field and the PN5 record
INIT_WRITES: tuple[str, ...] = (
    "fpool", "fon", "ssomc", "ssome", "somlit", "dltfpool", "dltfon", "dlthumc", "dlthume", "dltsrf",
    "dltsrfn", "mulchmass", "mulchn", "swef", "tominfom", "tominsom", "tnimbsom", "tlitc", "tlite", "tsomc",
    "tsome", "ncheck_gain", "cumsenwt", "cumsenn", "cumminer", "cumimmob", "cumncheck", "tsomei", "tlitei",
    "resleftei", "som_flux",
)  # fmt: skip


@process(
    reads=(),
    writes=INIT_WRITES,
    source=(
        "DSSAT-CSM v4.8.6.0 Soil/CERES_OrganicMatter/SoilOrg.for SEASINIT, SoilOrg_init.for, "
        "NCHECK_organic.for; Soil/SoilUtilities/SOILDYN.for, SoilNoPoBal.for (BSD-3)"
    ),
    fortran_name="SoilOrg_init",
    key="soil_om/soilorg_init@dssat-4.8.6.0:faithful",
    provenance="translated_bsd3",
    grid="dssat_layers",
    ref_build=(
        "dscsm048 v4.8.6.0 (gfortran, instrumented build that dumps the SoilOrg and SoilOrg_init entry and "
        "exit values; its printed outputs equal those of the plain build)"
    ),
    sources=(
        ("SWEF from the SEASINIT DLAYR(1)", "Soil/CERES_OrganicMatter/SoilOrg.for:261"),
        ("initial residue: soil and surface shares", "Soil/CERES_OrganicMatter/SoilOrg_init.for:160-254"),
        ("incorporated residue over its depth", "Soil/CERES_OrganicMatter/SoilOrg_init.for:257-282"),
        ("root and nodule residue over the profile", "Soil/CERES_OrganicMatter/SoilOrg_init.for:288-324"),
        ("humus carbon and nitrogen", "Soil/CERES_OrganicMatter/SoilOrg_init.for:329-369"),
        ("organic nitrogen of the soil", "Soil/SoilUtilities/SOILDYN.for:740-755"),
        ("litter pools", "Soil/CERES_OrganicMatter/SoilOrg_init.for:448-452"),
        ("rates and senescence totals to 0", "Soil/CERES_OrganicMatter/SoilOrg.for:268-287"),
        ("integration block of SEASINIT", "Soil/CERES_OrganicMatter/SoilOrg.for:757-865"),
        ("season start of the organic N balance", "Soil/SoilUtilities/SoilNoPoBal.for:111-180"),
    ),
    deviates=(
        (
            "sequential and forecast runs (RNMODE Q or F, RUN > 1: the previous harvest residue, "
            "SoilOrg_init.for:406-443) and the phosphorus pools (N_ELEMS > 1) are not supported",
            "the init always initialises a single season with nitrogen only",
            "soilorg_init",
        ),
        (
            "the initial residue is read from SoilOmParams (SoilOmInitial), not from the FileX *INITIAL "
            "CONDITIONS section of DSSAT48.INP (SoilOrg_init.for:124-148); the residue chemistry from "
            "SoilOmInitial, not from RESCH048.SDA (IPSOIL)",
            "file reading is host-side (io/dssat, sites/soil_om_inputs), the kernel takes the values",
            "SoilOmParams",
        ),
        (
            "the profile sums (WSUM of the root distribution, the totals) are reduced by XLA, not left to "
            "right",
            "the kernel runs in the precision of its inputs",
            "tests/integration/test_soil_om_dssat.py tolerances",
        ),
    ),
)
def soilorg_init(state: SoilOmState, params: SoilOmParams, forcing_t: Any) -> SoilOmState:
    """``SoilOrg`` SEASINIT on the SEASINIT soil (forcing fields read: dlayr, ds; a padded layer has
    ``dlayr = 0``): every own field and the PN5 record of the first day.

    Source: DSSAT-CSM v4.8.6.0 Soil/CERES_OrganicMatter/SoilOrg.for:237-309, 757-899 (BSD-3).
    """
    c = params.coef()
    dt = state.fon.dtype
    dlayr = jnp.asarray(forcing_t.dlayr, dt)
    ds = jnp.asarray(forcing_t.ds, dt)
    ini = soilorg_init_layers(params, dlayr, ds, c)
    z = jnp.zeros_like(state.fon)
    zp = jnp.zeros_like(state.fpool)
    s = jnp.zeros((), dt)
    it = som_integration(
        fpool=ini.fpool, fon=ini.fon, ssomc=ini.ssomc, ssome=ini.ssome, dltfpool=zp, dltfon=z, dlthumc=z,
        dlthume=z, dltsrf=s, dltsrfn=s, mulchmass=ini.mulchmass, mulchn=ini.mulchn, c=c,
    )  # fmt: skip
    z0 = jnp.zeros(state.som_flux.mnr.shape, dt)
    flux = SomNFlux(
        mnr=z0, imm=z0, ssomc=it.ssomc0.astype(dt), litc=it.litc.astype(dt), somlitc=it.somlitc.astype(dt)
    )
    new = _integr_new(state, it)
    new.update(
        dltfpool=zp, dltfon=z, dlthumc=z, dlthume=z, dltsrf=s, dltsrfn=s,
        swef=swef_initial(dlayr[..., 0], c), tominfom=s, tominsom=s, tnimbsom=s, cumsenwt=s, cumsenn=s,
        cumminer=s, cumimmob=s, cumncheck=s, tsomei=it.tsome, tlitei=jnp.maximum(0.0, it.tlite),
        resleftei=it.mulchn, som_flux=flux,
    )  # fmt: skip
    names, vals = _replaced(state, new)
    return eqx.tree_at(lambda s: tuple(getattr(s, k) for k in names), state, vals)


def soil_om_initial(
    params: SoilOmParams,
    dlayr: ArrayLike,
    ds: ArrayLike,
    *,
    n_crop: int = 1,
    dtype: Any = None,
) -> SoilOmState:
    """The initialised state on the SEASINIT soil (``dlayr``, ``ds`` [n_layer]), with the input ports
    empty (:func:`soilorg_init` on :meth:`SoilOmState.zeros`).

    Source: DSSAT-CSM v4.8.6.0 Soil/CERES_OrganicMatter/SoilOrg.for:237-309 (BSD-3).
    """
    dlayr = jnp.asarray(dlayr, dtype)
    zeros = SoilOmState.zeros(dlayr.shape[-1], n_crop, dlayr.dtype)
    day = SimpleNamespace(dlayr=dlayr, ds=jnp.asarray(ds, dlayr.dtype))
    return soilorg_init(zeros, params, day)
