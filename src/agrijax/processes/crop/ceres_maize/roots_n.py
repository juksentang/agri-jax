"""CERES-Maize root growth with the root nitrogen factor ``RNFAC`` (``MZ_ROOTGR`` with ``ISWNIT = Y``).

:func:`ceres_roots_soil_n` (key ``crop/ceres_maize.roots@dssat-4.8.6.0:port_soil_n``) is the
faithful root growth of :func:`~.roots.ceres_roots` with one input read from the ports: the day's
soil mineral nitrogen concentrations, formed by :func:`~.n_uptake.soil_n_ppm` from the amounts of
P20 (:class:`~agrijax.iface.crop.CropSoilNIn`) and ``KG2PPM`` of PN7 as the soil INTEGR forms them
(``NO3 = SNO3 KG2PPM``, SOILNI.for:926-927; after today's soil INTEGR, ``MZ_ROOTGR`` runs after
``MZ_GROSUB``, MZ_CERES.for:740). In every rooted layer
``RNFAC = max(1 - 1.17 exp(-0.15 (NO3 + NH4)), 0.01)`` (MZ_ROOTS.for:152-155) and the new root
length is distributed with ``RLDF = min(SWDF, RNFAC) SHF DLAYR`` (:157) instead of ``SWDF SHF DLAYR``.

``roots.py`` has no helper for the body of :func:`~.roots.ceres_roots` (the layer weights are
formed inline), so the body is copied here with that one line changed, and the copy is pinned to the
faithful process by ``tests/unit/test_roots_n_identity.py``: at ``RNFAC = 1`` every leaf is the
faithful one bit for bit. ``min(SWDF, RNFAC)`` is a select (``RNFAC`` where it is smaller), so at
the tie ``RNFAC = 1 = SWDF`` the value and the derivative are the faithful ones.

DSSAT-CSM is distributed under the BSD 3-clause licence (Copyright 1998-2026 DSSAT Foundation,
University of Florida, International Fertilizer Development Center); this code is translated from
its source code (notice retained in ``THIRD_PARTY_NOTICES.md``).
"""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
from jax.typing import ArrayLike
from jaxtyping import Array

from agrijax.core.process import STE_CONVENTION, GradientConvention, process

from ._util import safe_div
from .coefficients import RootgrCoefficients
from .constants import DEN_MIN, ISTAGE_EMERGENCE, ISTAGE_GERMINATION, ISTAGE_SOWING
from .n_coefficients import CeresNRootCoefficients
from .n_state import CeresMaizeNParams, CeresMaizeNState
from .n_uptake import soil_n_ppm
from .roots import (
    _at,
    _last_true,
    emergence_rlv,
    root_front_advance,
    root_length_growth,
    root_water_deficit,
    waterlogging_survival,
)
from .state import CeresForcing, CeresSoil

__all__ = ["ceres_roots_soil_n", "root_n_factor", "roots_soil_n_kernel"]


def root_n_factor(no3: ArrayLike, nh4: ArrayLike, c: CeresNRootCoefficients) -> Array:
    """``RNFAC = max(1 - 1.17 exp(-0.15 (NO3 + NH4)), 0.01)`` of each layer (concentrations in ppm).

    Source: DSSAT-CSM v4.8.6.0 MZ_ROOTS.for:153-154.
    """
    rnfac = 1.0 - (c.rnfac_scale * jnp.exp(-c.rnfac_rate * (jnp.asarray(no3) + jnp.asarray(nh4))))
    return jnp.maximum(rnfac, c.rnfac_min)


def _seasonal_water_deficit(sw: Array, ll: Array, esw: Array, c: RootgrCoefficients) -> Array:
    """``SWDF`` of :func:`root_water_deficit` against the seasonal ``ESW``: 1, or ``4 (SW - LL) / ESW``
    (at least 0) when less than a quarter of ``ESW`` is left, with the same coefficients.

    Source: DSSAT-CSM v4.8.6.0 MZ_ROOTS.for (MZ_ROOTGR), INTEGR, SWDF in the layer loop; ESW at
    SEASINIT, MZ_ROOTS.for:85.
    """
    avail = sw - ll
    return jnp.where(
        avail < c.swdf_esw_frac * esw, jnp.maximum(c.swdf_slope * safe_div(avail, esw), 0.0), 1.0
    )


def roots_soil_n_kernel(
    rlv: Array,
    rtdep: Array,
    istage: Array,
    at_emergence: Array,
    dtt: Array,
    cumdtt: Array,
    grort: Array,
    pltpop: Array,
    sw: Array,
    swfac: Array,
    no3: Array,
    nh4: Array,
    soil: CeresSoil,
    sdepth: ArrayLike,
    rlwr: ArrayLike,
    pormin: ArrayLike,
    c: RootgrCoefficients,
    cn: CeresNRootCoefficients,
    esw: Array | None = None,
) -> tuple[Array, Array]:
    """One ``MZ_ROOTGR`` INTEGR call with ``ISWNIT = Y``: ``(RTDEP, RLV)`` from yesterday's ``rlv``,
    ``rtdep``, the stage ``istage``, ``at_emergence`` (``YRDOY = STGDOY(9)``), today's ``GRORT`` and
    the layer concentrations ``no3``, ``nh4`` [ppm] (the routine's arguments); ``esw`` the extractable
    water of the seasonal initialisation (``ESW = DUL - LL``, MZ_ROOTS.for:85; None: ``soil.dul -
    soil.ll``), which ``SWDF`` divides by while ``SW - LL`` takes the day's ``soil.ll``.

    Source: DSSAT-CSM v4.8.6.0 MZ_ROOTS.for (MZ_ROOTGR), DYNAMIC = INTEGR.
    """
    s = istage
    dlayr = soil.dlayr
    bottom = jnp.cumsum(dlayr)
    top = bottom - dlayr

    rtdep = jnp.where((s == ISTAGE_SOWING) | (s == ISTAGE_GERMINATION), sdepth, rtdep)
    rtdep = jnp.where(s == ISTAGE_EMERGENCE, rtdep + c.rtdep_emerg * dtt, rtdep)
    rlv = jnp.where(at_emergence[..., None], emergence_rlv(rtdep, pltpop, dlayr, c), rlv)

    rlnew = grort * rlwr * pltpop
    rooted = top < rtdep[..., None]
    at_l1 = jnp.arange(dlayr.shape[-1]) == _last_true(rooted)[..., None]
    swdf = (
        root_water_deficit(sw, soil.ll, soil.dul, c)
        if esw is None
        else _seasonal_water_deficit(sw, soil.ll, esw, c)
    )
    rnfac = root_n_factor(no3, nh4, cn)
    # the one changed line: min(SWDF, RNFAC) * SHF * DLAYR, as a select (exact at the RNFAC = 1 tie)
    rldf = jnp.where(rooted, jnp.where(rnfac < swdf, rnfac, swdf) * soil.shf * dlayr, 0.0)
    ones = jnp.ones_like(rldf)

    rtsurv = waterlogging_survival(_at(at_l1, soil.sat * ones), _at(at_l1, sw * ones), pormin, c)
    rtdep_g = root_front_advance(
        rtdep,
        dtt,
        cumdtt,
        _at(at_l1, soil.shf * ones),
        swfac,
        _at(at_l1, swdf * ones),
        bottom[..., -1],
        c,
    )
    frac_l1 = 1.0 - (_at(at_l1, bottom * ones) - rtdep_g) / jnp.maximum(_at(at_l1, dlayr * ones), DEN_MIN)
    rldf = jnp.where(at_l1, rldf * frac_l1[..., None], rldf)
    rlv_g, spread = root_length_growth(rlv, rldf, rlnew, dlayr, rtsurv, c)
    grows = grort > c.grort_min
    rlv = jnp.where(((grows & spread)[..., None] & rooted), rlv_g, rlv)
    rtdep = jnp.where(grows, rtdep_g, rtdep)
    return rtdep, rlv


@process(
    reads=(
        "phen.istage",
        "phen.dtt",
        "phen.cumdtt",
        "phen.stgdoy",
        "growth.grort",
        "growth.pltpop",
        "stress.swfac",
        "roots",
        "season",
        "sowing",
        "water_in.sw",
        "soil_n_in",
        "soil_n_conc_in.kg2ppm",
    ),
    writes=("roots",),
    source="DSSAT-CSM v4.8.6.0 Plant/CERES-Maize/MZ_ROOTS.for (BSD-3), ISWNIT = Y",
    fortran_name="MZ_ROOTGR",
    key="crop/ceres_maize.roots@dssat-4.8.6.0:port_soil_n",
    provenance="translated_bsd3",
    grid="dssat_layers",
    ref_build="dscsm048 v4.8.6.0 (build486)",
    sources=(
        ("everything of the faithful root growth", "MZ_ROOTS.for (MZ_ROOTGR) INTEGR, as ceres_roots"),
        ("RNFAC = AMAX1(1 - 1.17 EXP(-0.15 (NO3 + NH4)), 0.01)", "MZ_ROOTS.for:152-155"),
        ("RLDF(L) = AMIN1(SWDF, RNFAC) SHF(L) DLAYR(L)", "MZ_ROOTS.for:157"),
        ("NO3 = SNO3 KG2PPM, NH4 = SNH4 KG2PPM from P20 and PN7's KG2PPM", "SOILNI.for:926-927"),
        ("ESW(L) = DUL(L) - LL(L) at SEASINIT, held by the caller", "MZ_ROOTS.for:85"),
    ),
    deviates=(
        (
            "the soil NO3 / NH4 concentrations are formed from the ports iface.crop_soil_n (P20) and "
            "iface.soil_n_conc.kg2ppm (PN7) of the day",
            "the faithful computation with one input read from a port (variant port_soil_n)",
            "tests/unit/test_roots_n_identity.py; tests/integration/test_ceres_maize_n_dssat.py (RNFAC)",
        ),
        (
            "SWDF takes LL and ESW = DUL - LL of the static soil of the params; DSSAT takes the day's "
            "LL (SOILPROP, which SOILDYN changes with the soil organic matter) and the ESW of the "
            "seasonal initialisation",
            "the crop's soil is static, as for the faithful root growth; on a static soil both are DSSAT's",
            "tests/integration/test_ceres_maize_n_dssat.py (RLV from the day's LL and the seasonal ESW)",
        ),
        (
            "DSSAT single precision (REAL*4) is not reproduced",
            "the kernels run in float64 (float32 with AGRI_JAX_X64=0)",
            "tests/integration/test_ceres_dssat.py tolerances",
        ),
    ),
    gradient_conventions=(
        GradientConvention(
            "agrijax.processes.crop.ceres_maize.roots.root_length_growth",
            "trunc_st",
            "RLV = REAL(INT(RLV*1000))/1000 (MZ_ROOTS.for, MZ_ROOTGR INTEGR); " + STE_CONVENTION,
            "the convention of the faithful root growth, whose helper this variant calls",
            "tests/unit/test_roots_n_identity.py",
        ),
    ),
)
def ceres_roots_soil_n(
    state: CeresMaizeNState, params: CeresMaizeNParams, forcing_t: CeresForcing
) -> CeresMaizeNState:
    """One day of ``MZ_ROOTGR`` with nitrogen on: :func:`~.roots.ceres_roots` with
    ``RLDF = min(SWDF, RNFAC) SHF DLAYR`` and ``RNFAC`` from ``soil_n_in`` and
    ``soil_n_conc_in.kg2ppm`` (:func:`~.n_uptake.soil_n_ppm`).
    Forcing read: ``yrdoy``.

    Source: DSSAT-CSM v4.8.6.0 Plant/CERES-Maize/MZ_ROOTS.for, DYNAMIC = INTEGR (BSD-3).
    """
    params = params.in_season(state.season)
    ph = state.phen
    r = state.roots
    soil = params.soil
    c = params.coef().roots
    yrdoy = jnp.asarray(forcing_t.yrdoy)
    s = ph.istage
    if state.sowing is None:  # static: the DSSAT input convention, from YRPLT on
        started = yrdoy >= params.yrplt
    else:  # event-driven: from the sow flag's day on (phenology left stage 7 that day)
        started = jnp.asarray(state.sowing) | (s != ISTAGE_SOWING)
    on = started & params.iswwat
    conc = soil_n_ppm(state.soil_n_in, state.soil_n_conc_in.kg2ppm)
    rtdep, rlv = roots_soil_n_kernel(
        r.rlv,
        r.rtdep,
        s,
        yrdoy == ph.stgdoy[..., 8],
        ph.dtt,
        ph.cumdtt,
        state.growth.grort,
        state.growth.pltpop,
        jnp.asarray(state.water_in.sw),
        state.stress.swfac,
        conc.no3_ppm,
        conc.nh4_ppm,
        soil,
        params.sdepth,
        params.species.rlwr,
        params.species.pormin,
        c,
        params.n_coef().roots,
    )
    rtdep = jnp.where(on, rtdep, r.rtdep)
    rlv = jnp.where(on[..., None], rlv, r.rlv)
    new = eqx.tree_at(lambda x_: (x_.rtdep, x_.rlv), r, (rtdep, rlv))
    return eqx.tree_at(lambda x_: x_.roots, state, new)
