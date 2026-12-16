"""CERES-Maize tissue nitrogen in ``MZ_GROSUB``: three entries around the growth of the nitrogen day.

* :func:`ceres_n_conc` (key ``crop/ceres_maize.n_conc``), after phenology and before growth: the
  stage-4 reset ``VANC = TANC``, ``VMNC = TMNC`` (MZ_GROSUB.for:924-927), the emergence nitrogen
  (:991-996), the critical and minimum tops concentrations ``TCNP``, ``TMNC`` (:1029-1034, from
  today's ``XSTAGE``; ``TMNC`` frozen from ``XSTAGE = 4`` on) and ``RMNC = 0.75 RCNP`` (:1538); it
  publishes the tissue-nitrogen record PN4 (:class:`~agrijax.iface.nitrogen.CropTissueN`) with the
  **pre-growth** ``STOVWT``, ``RTWT`` that the nitrogen blocks read, and keeps the potential
  assimilation ``PCARB`` (:1124-1129) and yesterday's ``PTF`` (:1803-1807) for the uptake. The
  emergence values come from the same pure helper the growth entry calls
  (:func:`~.grosub_stages.emergence_init`), so they are the growth's bit for bit.
* :func:`ceres_n_tissue` (``crop/ceres_maize.n_tissue``, part A), after growth: the grain nitrogen
  block of stage 5 (:1527-1583: ``GNP``, ``NSINK``, ``NSDR`` and the transfer from stover and roots,
  :1554-1578), reading ``XNF``/``TNLAB``/``RNLAB`` from PN6 and ``NPOOL`` from P10 (computed by
  ``n_supply`` from PN4, never here), the pre-growth ``STOVWT``/``RTWT`` and ``RMNC`` from PN4, and
  today's ``GROGRN`` from the growth state; then the pest-damage nitrogen terms (:1712-1741), which
  are a no-op without pest damage. The maize port has no pest damage, so with nitrogen on a run
  with pest damage is refused: :meth:`~.n_state.CeresMaizeNState.initial` raises for
  ``pest_damage=True``. Setting it from the inputs (DSSAT applies damage with ``ISWDIS = Y`` and pest
  observations in the treatment's T file, Plant/Generic-Pest/PEST.for:174-178) belongs to the site
  input path of the nitrogen day, which is not part of this module.
* :func:`ceres_n_floor` (``crop/ceres_maize.n_floor``, part B), after the uptake: ``STOVN =
  max(0, STOVN)`` (:1792). ``STOVWT`` (:1802) is ``LFWT + STMWT`` of the growth state, which
  ``n_conc`` reads the next morning.

Each entry acts on the days ``MZ_GROSUB`` gets as far as its block, from PN4 ``grosub_stage`` (the
``ISTAGE`` of the day's call beyond the maturity-day return, set before growth): the growth may end
the crop (cold or drought, stage 6) later on the same day, after the nitrogen blocks have run.

:func:`n_readouts` gives the output quantities ``WTNUP`` (a running sum carried by the state,
formed by ``n_uptake``), ``WTNCAN``, ``WTNSD``, ``WTNLF``, ``WTNST``, ``WTNVEG``, ``PCNL``, ``PCNGRN``,
``PCNVEG``, ``PCNST``, ``PCNRT``, ``GNUP``, ``XGNP`` (:1897-1951, 2021-2029).

DSSAT-CSM is distributed under the BSD 3-clause licence (Copyright 1998-2026 DSSAT Foundation,
University of Florida, International Fertilizer Development Center); this code is translated from
its source code (notice retained in ``THIRD_PARTY_NOTICES.md``).
"""

from __future__ import annotations

from typing import NamedTuple

import equinox as eqx
import jax.numpy as jnp
from jax.typing import ArrayLike
from jaxtyping import Array

from agrijax.core.grad import coef_div, safe_div, tabex
from agrijax.core.process import process
from agrijax.core.units import KG_HA_PER_G_M2, M_PER_CM
from agrijax.iface.nitrogen import CropNFactor, CropTissueN

from .constants import ISTAGE_EFG, PAIR_MEAN_WEIGHT
from .grosub_stages import _pow, emergence_init
from .n_coefficients import DSSAT_N_COEFFICIENTS, CeresNCoefficients, CeresNGrosubCoefficients
from .n_state import CeresMaizeNParams, CeresMaizeNState, CeresNState
from .state import CeresForcing, CeresGrowthState, CeresSpecies
from .stress import WATER_STRESS_COEFFICIENTS

__all__ = [
    "GrainN",
    "MorningN",
    "ceres_n_conc",
    "ceres_n_floor",
    "ceres_n_tissue",
    "grain_n_active",
    "grain_n_kernel",
    "grosub_stage",
    "n_conc_kernel",
    "n_readouts",
    "potential_assimilation",
    "readout_values",
    "state_update_day",
    "stovn_floor",
    "tops_fraction",
    "tops_fraction_of",
]


def _need_n(state: CeresMaizeNState) -> CeresNState:
    if state.n is None:
        raise ValueError("the plant nitrogen entries need CeresMaizeNState.initial(..., nitrogen=True)")
    return state.n


def grosub_stage(istage: Array, mdate: Array, yrdoy: Array) -> Array:
    """The ``ISTAGE`` of today's ``MZ_GROSUB`` INTEGR pass when it gets beyond the maturity-day return,
    else 0: ``MZ_CERES`` calls ``MZ_GROSUB`` in stages 1-6 (MZ_CERES.for:661) and ``MZ_GROSUB``
    returns at once when ``MDATE = YRDOY`` (MZ_GROSUB.for:1014-1016).

    Source: DSSAT-CSM v4.8.6.0 MZ_CERES.for:661, MZ_GROSUB.for:1014-1016.
    """
    called = (istage >= 1) & (istage <= WATER_STRESS_COEFFICIENTS.grosub_last_stage)
    return jnp.where(called & (mdate != yrdoy), istage, 0).astype(jnp.int32)


def potential_assimilation(
    srad: ArrayLike,
    co2: ArrayLike,
    lai: Array,
    pltpop: Array,
    rowspc: ArrayLike,
    rue: ArrayLike,
    spe: CeresSpecies,
    params: CeresMaizeNParams,
) -> Array:
    """``PCARB = IPAR RUE PCO2`` [g plant-1 d-1], the potential assimilation the uptake demand reads:
    the first lines of :func:`~.grosub_stages.assimilation` (same coefficients, same operations; a
    unit test pins ``max(PCARB min(PRFT, SWFAC) SLPF, 0)`` to that function bit for bit).

    Source: DSSAT-CSM v4.8.6.0 MZ_GROSUB.for:1118-1129.
    """
    c = params.coef().grosub
    par = jnp.asarray(srad) * spe.parsr
    lifac = c.lifac_max - c.lifac_slope * _pow((rowspc * M_PER_CM) ** 2 * pltpop, c.lifac_exp)
    pco2 = tabex(spe.co2y, spe.co2x, co2)
    ipar = jnp.where(pltpop > 0.0, safe_div(par, pltpop) * (1.0 - jnp.exp(-lifac * lai)), 0.0)
    return ipar * rue * pco2


def tops_fraction(g: CeresGrowthState) -> Array:
    """``PTF`` of the growth state ``g`` (:func:`tops_fraction_of` of its leaf, stem, ear and root
    weights).

    Source: DSSAT-CSM v4.8.6.0 MZ_GROSUB.for:1803-1807.
    """
    return tops_fraction_of(g.leaf.mass[..., 0], g.stmwt, g.earwt, g.rtwt)


def tops_fraction_of(lfwt: Array, stmwt: Array, earwt: Array, rtwt: Array) -> Array:
    """``PTF = (LFWT + STMWT + EARWT) / (RTWT + LFWT + STMWT + EARWT)``, 0 without plant weight
    (weights in g plant-1).

    Source: DSSAT-CSM v4.8.6.0 MZ_GROSUB.for:1803-1807.
    """
    tot = rtwt + lfwt + stmwt + earwt
    return jnp.where(tot > 0.0, safe_div(lfwt + stmwt + earwt, tot), 0.0)


class MorningN(NamedTuple):
    """The tissue nitrogen of :func:`n_conc_kernel` (per crop; ``rmnc`` the root minimum)."""

    stovn: Array
    rootn: Array
    grainn: Array
    tanc: Array
    ranc: Array
    vanc: Array
    vmnc: Array
    tcnp: Array
    tmnc: Array
    rmnc: Array


def n_conc_kernel(
    n: CeresNState,
    *,
    at_efg: Array,
    at_em: Array,
    runs: Array,
    xstage: Array,
    stovwt: Array,
    rtwt: Array,
    cn: CeresNCoefficients,
) -> MorningN:
    """The nitrogen of the morning ``MZ_GROSUB`` pass, from yesterday's tissue nitrogen ``n``: on
    ``STGDOY(4)`` (``at_efg``) ``VANC = TANC``, ``VMNC = TMNC``; on emergence (``at_em``) ``GRAINN = 0``,
    ``TANC = TANCE``, ``RANC = RANCE``, ``ROOTN = RANC RTWT``, ``STOVN = STOVWT TANC`` from the emergence
    weights ``stovwt``, ``rtwt``; on the days the pass goes beyond the maturity-day return (``runs``)
    ``TCNP`` and, while ``XSTAGE < 4``, ``TMNC`` from today's ``xstage``; ``RMNC = 0.75 RCNP``.

    Source: DSSAT-CSM v4.8.6.0 MZ_GROSUB.for:924-927, 991-996, 1029-1034, 1538.
    """
    sp, gc = cn.species, cn.grosub
    vanc = jnp.where(at_efg, n.tanc, n.vanc)
    vmnc = jnp.where(at_efg, n.tmnc, n.vmnc)
    tance = jnp.asarray(sp.tance, n.tanc.dtype)
    rance = jnp.asarray(sp.rance, n.ranc.dtype)
    grainn = jnp.where(at_em, 0.0, n.grainn)
    tanc = jnp.where(at_em, tance, n.tanc)
    ranc = jnp.where(at_em, rance, n.ranc)
    rootn = jnp.where(at_em, ranc * rtwt, n.rootn)
    stovn = jnp.where(at_em, stovwt * tanc, n.stovn)
    x = xstage
    tcnp = jnp.where(runs, coef_div(jnp.exp(sp.ctcnp1 - sp.ctcnp2 * x), gc.tcnp_percent), n.tcnp)
    tmnc = jnp.where(
        runs & (x < gc.tmnc_xstage), coef_div(gc.tmnc_base - gc.tmnc_slope * x, gc.tmnc_percent), n.tmnc
    )
    rmnc = gc.rmnc_frac * sp.rcnp * jnp.ones_like(tanc)
    return MorningN(stovn, rootn, grainn, tanc, ranc, vanc, vmnc, tcnp, tmnc, rmnc)


@process(
    reads=(
        "phen.istage",
        "phen.mdate",
        "phen.stgdoy",
        "phen.xstage",
        "growth",
        "season",
        "n",
    ),
    writes=("n", "tissue_n_out"),
    source=(
        "DSSAT-CSM v4.8.6.0 Plant/CERES-Maize/MZ_GROSUB.for:924-927, 978-996, 1029-1034, 1124-1129, "
        "1538 (BSD-3)"
    ),
    fortran_name="MZ_GROSUB",
    key="crop/ceres_maize.n_conc@dssat-4.8.6.0:faithful",
    provenance="translated_bsd3",
    grid="point",
    ref_build="dscsm048 v4.8.6.0 (build486)",
    sources=(
        ("VANC = TANC, VMNC = TMNC on STGDOY(4)", "MZ_GROSUB.for:924-927"),
        ("emergence nitrogen GRAINN, TANC, RANC, ROOTN, STOVN", "MZ_GROSUB.for:978-996"),
        ("TCNP = EXP(CTCNP1 - CTCNP2 XSTAGE)/100, TMNC while XSTAGE < 4", "MZ_GROSUB.for:1029-1034"),
        ("RMNC = 0.75 RCNP", "MZ_GROSUB.for:1538"),
        ("PCARB (for the uptake demand), PTF of the last growing day", "MZ_GROSUB.for:1124-1129, 1803-1807"),
    ),
    deviates=(
        (
            "RMNC is published every day; DSSAT sets it only when the grain nitrogen sink is not 0",
            "a constant of the species file; every reader applies that gate",
            "tests/unit/test_ceres_maize_n_tissue.py",
        ),
        (
            "DSSAT single precision (REAL*4) is not reproduced",
            "the kernels run in float64 (float32 with AGRI_JAX_X64=0)",
            "tests/integration/test_ceres_maize_n_dssat.py tolerances",
        ),
    ),
)
def ceres_n_conc(
    state: CeresMaizeNState, params: CeresMaizeNParams, forcing_t: CeresForcing
) -> CeresMaizeNState:
    """The morning's tissue nitrogen (before growth): stage-4 reset, emergence nitrogen, ``TCNP``,
    ``TMNC``, ``RMNC``; writes the crop's ``n`` and publishes PN4 (``tissue_n_out``). Forcing read:
    ``yrdoy``, ``srad``, ``co2``.

    Source: DSSAT-CSM v4.8.6.0 Plant/CERES-Maize/MZ_GROSUB.for, DYNAMIC = INTEGR (BSD-3).
    """
    p = params.in_season(state.season)
    cn: CeresNCoefficients = p.n_coef()
    n = _need_n(state)
    ph, g = state.phen, state.growth
    yrdoy = jnp.asarray(forcing_t.yrdoy)
    s = ph.istage
    called = (s >= 1) & (s <= WATER_STRESS_COEFFICIENTS.grosub_last_stage)
    gstage = grosub_stage(s, ph.mdate, yrdoy)
    runs = gstage > 0

    # stage-date block (before the maturity-day return): STGDOY(4) starts effective grain filling
    at_efg = called & (yrdoy == ph.stgdoy[..., 3])
    # emergence (STGDOY(9)): the growth entry's own helper, then the nitrogen of :991-996
    at_em = called & (yrdoy == ph.stgdoy[..., 8])
    em = emergence_init(at_em, g.pltpop, g, p.species, p.coef().grosub)
    stovwt = em.lfwt + em.stmwt
    rtwt = em.rtwt
    x = ph.xstage
    m = n_conc_kernel(n, at_efg=at_efg, at_em=at_em, runs=runs, xstage=x, stovwt=stovwt, rtwt=rtwt, cn=cn)
    stovn, rootn, grainn, tanc, ranc = m.stovn, m.rootn, m.grainn, m.tanc, m.ranc
    vanc, vmnc, tcnp, tmnc, rmnc = m.vanc, m.vmnc, m.tcnp, m.tmnc, m.rmnc

    pcarb = potential_assimilation(
        forcing_t.srad, forcing_t.co2, em.lai, g.pltpop, p.rowspc, p.cultivar.rue, p.species, p
    )
    new_n = CeresNState(
        stovn=stovn,
        rootn=rootn,
        grainn=grainn,
        tanc=tanc,
        ranc=ranc,
        vanc=vanc,
        vmnc=vmnc,
        tcnp=tcnp,
        tmnc=tmnc,
        pcarb=jnp.where(runs, pcarb, n.pcarb),
        ptf=tops_fraction(g),
        wtnup=n.wtnup,
    )
    pn4 = CropTissueN(
        tanc=tanc,
        tcnp=tcnp,
        tmnc=tmnc,
        rmnc=rmnc,
        stovwt=stovwt,
        rtwt=rtwt,
        stovn=stovn,
        rootn=rootn,
        ranc=ranc,
        vmnc=vmnc,
        xstage=x,
        grosub_stage=gstage,
    )
    return eqx.tree_at(lambda z: (z.n, z.tissue_n_out), state, (new_n, pn4), is_leaf=lambda v: v is None)


def grain_n_active(t: CropTissueN, pltpop: Array, params: CeresMaizeNParams) -> Array:
    """The days the grain nitrogen block runs: ``MZ_GROSUB`` in stage 5 beyond its maturity-day
    return and with ``PLTPOP > 0.01`` (MZ_GROSUB.for:1432-1434).

    Source: DSSAT-CSM v4.8.6.0 MZ_GROSUB.for:1432-1434, 1527.
    """
    return (t.grosub_stage == ISTAGE_EFG) & (pltpop > params.coef().grosub.pltpop_min5)


class GrainN(NamedTuple):
    """The results of :func:`grain_n_kernel`: the tissue nitrogen and the day's grain sink ``NSINK``
    (after the ``NSDR`` limit) [g N plant-1 d-1]."""

    n: CeresNState
    nsink: Array


def grain_n_kernel(
    n: CeresNState,
    t: CropTissueN,
    f: CropNFactor,
    npool: Array,
    grogrn: Array,
    turfac: Array,
    tempm: Array,
    active: Array,
    gc: CeresNGrosubCoefficients,
) -> GrainN:
    """The grain nitrogen block of stage 5 on the days ``active``: ``GNP``, ``NSINK = GROGRN GNP``
    and, when ``NSINK`` is not 0, the ``RANC``/``VANC`` floors, the ``NSDR`` limit by ``NPOOL`` (P10)
    and the transfer from the stover (up to ``TNLAB`` of PN6) and the roots; ``GRAINN += NSINK``.
    ``n`` is the tissue nitrogen after :func:`n_conc_kernel`, ``t`` the day's PN4 (pre-growth
    ``STOVWT``/``RTWT``, ``RMNC``, ``VMNC``), ``f`` the day's PN6, ``tempm`` the mean air temperature.

    Source: DSSAT-CSM v4.8.6.0 MZ_GROSUB.for:1527-1583.
    """
    sfac = gc.gn_sfac_base - gc.gn_sfac_slope * turfac
    tfac = gc.gn_tfac_base + gc.gn_tfac_slope * tempm
    gnp = (gc.gnp_base + gc.gnp_slope * f.nfac) * jnp.maximum(sfac, tfac)
    nsink = grogrn * gnp
    gate = active & (nsink != 0.0)

    ranc = jnp.where(n.ranc < t.rmnc, t.rmnc, n.ranc)
    vanc = safe_div(n.stovn, t.stovwt)
    vanc = jnp.where(vanc < t.vmnc, t.vmnc, vanc)
    nsdr = safe_div(npool, nsink)
    nsink_t = jnp.where(nsdr < 1.0, nsink * nsdr, nsink)
    over = nsink_t > f.tnlab
    stovn_o = n.stovn - f.tnlab
    rootn_o = n.rootn - (nsink_t - f.tnlab)
    stovn_u = n.stovn - nsink_t
    stovn = jnp.where(over, stovn_o, stovn_u)
    rootn = jnp.where(over, rootn_o, n.rootn)
    ranc = jnp.where(over, safe_div(rootn_o, t.rtwt), ranc)
    vanc = jnp.where(over, vanc, safe_div(stovn_u, t.stovwt))

    nsink_out = jnp.where(gate, nsink_t, nsink)
    new = n.replace(
        stovn=jnp.where(gate, stovn, n.stovn),
        rootn=jnp.where(gate, rootn, n.rootn),
        ranc=jnp.where(gate, ranc, n.ranc),
        vanc=jnp.where(gate, vanc, n.vanc),
        grainn=n.grainn + jnp.where(gate, nsink_t, 0.0),
    )
    return GrainN(new, nsink_out)


@process(
    reads=(
        "n",
        "tissue_n_out",
        "nfac_in",
        "n_in",
        "growth.grogrn",
        "growth.pltpop",
        "stress.turfac",
        "season",
    ),
    writes=("n",),
    source="DSSAT-CSM v4.8.6.0 Plant/CERES-Maize/MZ_GROSUB.for:1527-1583, 1712-1741 (BSD-3)",
    fortran_name="MZ_GROSUB",
    key="crop/ceres_maize.n_tissue@dssat-4.8.6.0:faithful",
    provenance="translated_bsd3",
    grid="point",
    ref_build="dscsm048 v4.8.6.0 (build486)",
    sources=(
        ("grain nitrogen concentration GNP, sink NSINK", "MZ_GROSUB.for:1532-1535"),
        ("RANC, VANC floors, NSDR, transfer from stover and roots, GRAINN", "MZ_GROSUB.for:1537-1582"),
        (
            "pest damage of the stover, root and grain nitrogen (no-op without a pest file)",
            "MZ_GROSUB.for:1712-1741",
        ),
    ),
    deviates=(
        (
            "the pest-damage terms are the no-op of a run without a pest file",
            "the maize port has no pest damage; with nitrogen on a run with pest damage is refused "
            "(CeresMaizeNState.initial(..., nitrogen=True, pest_damage=True) raises)",
            "tests/unit/test_ceres_maize_n_state.py::test_nitrogen_on_refuses_pest_damage",
        ),
        (
            "DSSAT single precision (REAL*4) is not reproduced",
            "the kernels run in float64 (float32 with AGRI_JAX_X64=0)",
            "tests/integration/test_ceres_maize_n_dssat.py tolerances",
        ),
    ),
)
def ceres_n_tissue(
    state: CeresMaizeNState, params: CeresMaizeNParams, forcing_t: CeresForcing
) -> CeresMaizeNState:
    """The grain nitrogen block of stage 5, after the day's grain growth (part A). Reads ``XNF``,
    ``TNLAB``, ``RNLAB`` from PN6 and ``NPOOL`` from P10, never recomputing them. Forcing read:
    ``tmax``, ``tmin``.

    Source: DSSAT-CSM v4.8.6.0 Plant/CERES-Maize/MZ_GROSUB.for:1527-1583, 1712-1741 (BSD-3).
    """
    p = params.in_season(state.season)
    gc = p.n_coef().grosub
    n = _need_n(state)
    t, f, ni = state.tissue_n_out, state.nfac_in, state.n_in
    g = state.growth
    active = grain_n_active(t, g.pltpop, p)

    tempm = (jnp.asarray(forcing_t.tmax) + jnp.asarray(forcing_t.tmin)) * PAIR_MEAN_WEIGHT
    new = grain_n_kernel(n, t, f, ni.npool, g.grogrn, state.stress.turfac, tempm, active, gc).n
    # pest damage (MZ_GROSUB.for:1712-1741): WLIDOT = WSIDOT = WRIDOT = SWIDOT = 0 without a pest file
    return eqx.tree_at(lambda z: z.n, state, new)


@process(
    reads=("n", "tissue_n_out", "growth.pltpop", "season"),
    writes=("n",),
    source="DSSAT-CSM v4.8.6.0 Plant/CERES-Maize/MZ_GROSUB.for:1792 (BSD-3)",
    fortran_name="MZ_GROSUB",
    key="crop/ceres_maize.n_floor@dssat-4.8.6.0:faithful",
    provenance="translated_bsd3",
    grid="point",
    ref_build="dscsm048 v4.8.6.0 (build486)",
    sources=(("STOVN = MAX(0.0, STOVN) after the uptake", "MZ_GROSUB.for:1792"),),
    deviates=(),
)
def ceres_n_floor(
    state: CeresMaizeNState, params: CeresMaizeNParams, forcing_t: CeresForcing
) -> CeresMaizeNState:
    """``STOVN = max(0, STOVN)`` on the days ``MZ_GROSUB`` reaches its state update (stages 1-5 beyond
    the maturity-day return, stage 5 only with ``PLTPOP > 0.01``; part B). Forcing read: none.

    Source: DSSAT-CSM v4.8.6.0 Plant/CERES-Maize/MZ_GROSUB.for:1787-1802 (BSD-3).
    """
    p = params.in_season(state.season)
    n = _need_n(state)
    reach = state_update_day(state.tissue_n_out, state.growth.pltpop, p)
    return eqx.tree_at(lambda z: z.n.stovn, state, stovn_floor(n.stovn, reach))


def stovn_floor(stovn: Array, reach: Array) -> Array:
    """``STOVN = max(0, STOVN)`` on the days ``reach`` (:func:`state_update_day`).

    Source: DSSAT-CSM v4.8.6.0 MZ_GROSUB.for:1792.
    """
    return jnp.where(reach, jnp.maximum(0.0, stovn), stovn)


def state_update_day(t: CropTissueN, pltpop: Array, params: CeresMaizeNParams) -> Array:
    """The days ``MZ_GROSUB`` reaches ``MZ_NUPTAK`` (:1771) and the state update (:1787-1802): stages
    1-5 beyond the maturity-day return; stage 6 returns at :1595 and stage 5 with ``PLTPOP <= 0.01``
    at :1434.

    Source: DSSAT-CSM v4.8.6.0 MZ_GROSUB.for:1432-1434, 1593-1595, 1771-1802.
    """
    gs = t.grosub_stage
    low = (gs == ISTAGE_EFG) & (pltpop <= params.coef().grosub.pltpop_min5)
    return (gs >= 1) & (gs <= ISTAGE_EFG) & ~low


def n_readouts(state: CeresMaizeNState, coef: CeresNCoefficients | None = None) -> dict[str, Array]:
    """The plant nitrogen output quantities of ``MZ_GROSUB`` from the end-of-day state, per area
    [g N m-2] unless stated: ``wtnup`` (the running sum of the state, :1897), ``wtncan = (STOVN +
    GRAINN) PLTPOP``, ``wtnsd = GRAINN PLTPOP``, ``wtnlf = STOVN (LFWT / STOVWT) PLTPOP`` and ``wtnst =
    STOVN (STMWT / (LFWT + STMWT)) PLTPOP`` (0 without leaf and stem weight; ``STOVWT = LFWT + STMWT``,
    :1802), ``wtnveg = WTNLF + WTNST``; the concentrations [%] ``pcnl = WTNLF / (LFWT PLTPOP)``,
    ``pcngrn = WTNSD / (GRNWT PLTPOP)``, ``pcnveg = (WTNLF + WTNST) / ((LFWT + STMWT) PLTPOP)`` (gated on
    ``WTLF + STMWT``, ``WTLF = LFWT PLTPOP``, :1817), ``pcnst = WTNST / (STMWT PLTPOP)``, each 0 without
    the weight or the plants, ``pcnrt = ROOTN / RTWT`` (0 without roots); ``gnup = GRAINN EARS 10``
    [kg ha-1] and ``xgnp = 100 GRAINN / GRNWT`` [%] (0 without grain). ``coef`` the nitrogen
    coefficients (``None``: the DSSAT values). DSSAT forms them on the days the pass reaches the
    state update and keeps them otherwise; on the other days the state they are formed from is
    unchanged. Every division is guarded (``safe_div``), both branches finite.

    Source: DSSAT-CSM v4.8.6.0 MZ_GROSUB.for:1817, 1897-1951, 2025-2028.
    """
    n = _need_n(state)
    gc = (DSSAT_N_COEFFICIENTS if coef is None else coef).grosub
    g = state.growth
    return readout_values(n, g.leaf.mass[..., 0], g.stmwt, g.grnwt, g.rtwt, g.pltpop, state.phen.ears, gc)


def readout_values(
    n: CeresNState,
    lfwt: Array,
    stmwt: Array,
    grnwt: Array,
    rtwt: Array,
    pltpop: Array,
    ears: Array,
    gc: CeresNGrosubCoefficients,
) -> dict[str, Array]:
    """The output quantities of :func:`n_readouts` from the tissue nitrogen ``n`` and the end-of-day
    weights [g plant-1], plant population [plants m-2] and ears [ears m-2], in DSSAT's operation
    order.

    Source: DSSAT-CSM v4.8.6.0 MZ_GROSUB.for:1817, 1897-1951, 2025-2028.
    """
    pct = gc.xgnp_percent
    has_grain = grnwt > 0.0
    plants = pltpop > 0.0
    stovwt = lfwt + stmwt
    veg = stovwt > 0.0
    wtnsd = n.grainn * pltpop
    wtnlf = jnp.where(veg, n.stovn * safe_div(lfwt, stovwt) * pltpop, 0.0)
    wtnst = jnp.where(veg, n.stovn * safe_div(stmwt, stovwt) * pltpop, 0.0)
    wtnveg = wtnlf + wtnst
    wtlf = lfwt * pltpop
    return {
        "wtnup": n.wtnup,
        "wtncan": (n.stovn + n.grainn) * pltpop,
        "wtnsd": wtnsd,
        "wtnlf": wtnlf,
        "wtnst": wtnst,
        "wtnveg": wtnveg,
        "pcnl": jnp.where((lfwt > 0.0) & plants, safe_div(wtnlf, lfwt * pltpop) * pct, 0.0),
        "pcngrn": jnp.where(has_grain & plants, safe_div(wtnsd, grnwt * pltpop) * pct, 0.0),
        "pcnveg": jnp.where(
            (wtlf + stmwt > 0.0) & plants, safe_div(wtnlf + wtnst, stovwt * pltpop) * pct, 0.0
        ),
        "pcnst": jnp.where((stmwt > 0.0) & plants, safe_div(wtnst, stmwt * pltpop) * pct, 0.0),
        "pcnrt": jnp.where(rtwt > 0.0, safe_div(n.rootn, rtwt) * pct, 0.0),
        "gnup": jnp.where(has_grain, n.grainn * ears * KG_HA_PER_G_M2, 0.0),
        "xgnp": jnp.where(has_grain, safe_div(n.grainn, grnwt) * pct, 0.0),
    }
