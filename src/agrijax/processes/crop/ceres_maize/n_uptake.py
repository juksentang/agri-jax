"""CERES-Maize nitrogen uptake and root senescence (``MZ_NUPTAK``, called at MZ_GROSUB.for:1771).

:func:`ceres_n_uptake` (key ``crop/ceres_maize.n_uptake``) runs after the growth and the grain
nitrogen block of the nitrogen day and before the day's root growth, as in DSSAT, so it reads:

* the soil mineral nitrogen of **today's** soil INTEGR: the amounts of P20
  (:class:`~agrijax.iface.crop.CropSoilNIn`: ``SNO3``, ``SNH4`` [kg ha-1]) and ``KG2PPM`` of PN7
  (:class:`~agrijax.iface.nitrogen.SoilNConc`), from which :func:`soil_n_ppm` forms the
  concentrations as the soil INTEGR does (``NO3 = SNO3 KG2PPM``, ``NH4 = SNH4 KG2PPM``,
  SOILNI.for:926-927; ``MZ_NUPTAK`` turns them back into amounts, ``SNO3 = NO3 / KG2PPM``,
  MZ_NUPTAK.for:130-131);
* **yesterday's** root length density (the crop's ``roots.rlv``: ``MZ_ROOTGR`` runs after
  ``MZ_GROSUB``, MZ_CERES.for:740) and today's soil water (``water_in.sw``);
* the **pre-growth** ``RTWT``, ``STOVWT`` and today's ``TCNP`` from PN4 (``RTWT`` changes only at
  MZ_GROSUB.for:1787, ``STOVWT`` at :1802), the potential assimilation ``PCARB`` and yesterday's
  ``PTF`` from the crop's nitrogen leaf, and today's ``GRORT`` and ``CARBO`` (after the 0.001 floor
  of :1761-1763) from the growth state (``PDWI``, ``PGRORT``, :1766-1769).

It writes the crop's tissue nitrogen (``STOVN``, ``ROOTN``, ``TANC``, ``RANC``), the season's uptake
``WTNUP = WTNUP + TRNU PLTPOP`` [g m-2] (MZ_GROSUB.for:1897, on the same days as the call), the uptake P21
(``UNO3``, ``UNH4`` [kg ha-1 d-1]) and the root senescence P18 (``SENESCE%ResE(L,1)`` as
``root_n``, ``SENESCE%ResWt(L)`` as ``root_dm``; ``ResLig`` has no field, the CERES ``SoilOrg``
does not read it). ``SENESCE`` is reset to 0 every day from the sowing date on by the generic plant
routine's RATE call (Plant/plant.for:352-357), so P18 is 0 wherever ``MZ_NUPTAK`` does not set it
(the layers below the deepest rooted one, the days without a root nitrogen loss, the surface).
P21 is kept on the stage-5 days that return at MZ_GROSUB.for:1434 (``UNO3``/``UNH4`` keep their
values), and is zero in stage 6 (:1594) and on the days ``MZ_GROSUB`` is not called
(MZ_CERES.for:728).

Fortran's early ``RETURN`` when the demand is positive and the potential supply ``TRNU`` is 0
(MZ_NUPTAK.for:199) is a select; every division is guarded (``safe_div``) with both branches finite,
so the derivative is finite at zero supply.

DSSAT-CSM is distributed under the BSD 3-clause licence (Copyright 1998-2026 DSSAT Foundation,
University of Florida, International Fertilizer Development Center); this code is translated from
its source code (notice retained in ``THIRD_PARTY_NOTICES.md``).
"""

from __future__ import annotations

from typing import NamedTuple

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array

from agrijax.core.grad import coef_div, safe_div
from agrijax.core.process import process
from agrijax.core.units import KG_HA_PER_G_M2
from agrijax.iface.crop import CropNUptake, CropResidueOut, CropSoilNIn
from agrijax.iface.nitrogen import CropTissueN, SoilNConc

from .constants import ISTAGE_EFG
from .n_coefficients import CeresNCoefficients
from .n_state import CeresMaizeNParams, CeresMaizeNState, CeresNState
from .n_tissue import state_update_day
from .state import CeresForcing, CeresSoil

__all__ = ["NUptake", "ceres_n_uptake", "growth_demand", "n_uptake_kernel", "season_uptake", "soil_n_ppm"]


class NUptake(NamedTuple):
    """The results of one ``MZ_NUPTAK`` call (per crop; layers last)."""

    stovn: Array
    rootn: Array
    tanc: Array
    ranc: Array
    uno3: Array  # [n_crop, n_layer] kg ha-1 d-1
    unh4: Array
    res_n: Array  # SENESCE%ResE(L,1) [kg ha-1 d-1], 0 where ``senesce`` is False
    res_dm: Array  # SENESCE%ResWt(L) [kg ha-1 d-1], 0 where ``senesce`` is False
    senesce: Array  # [n_crop, n_layer] bool: the layers whose SENESCE MZ_NUPTAK sets today
    trnu: Array  # actual uptake [g plant-1 d-1]
    trnlos: Array  # root nitrogen senesced [g m-2 d-1]


def soil_n_ppm(soil_n: CropSoilNIn, kg2ppm: Array) -> SoilNConc:
    """The concentrations the soil INTEGR forms from the amounts: ``NO3 = SNO3 KG2PPM``,
    ``NH4 = SNH4 KG2PPM`` [ppm] by layer (one product each, so in float32 the REAL*4 values), with
    ``kg2ppm`` carried.

    Source: DSSAT-CSM v4.8.6.0 Soil/Inorganic_N/SOILNI.for:926-927.
    """
    return SoilNConc(no3_ppm=soil_n.no3 * kg2ppm, nh4_ppm=soil_n.nh4 * kg2ppm, kg2ppm=kg2ppm)


def season_uptake(wtnup: Array, trnu: Array, pltpop: Array, calls: Array) -> Array:
    """``WTNUP = WTNUP + TRNU PLTPOP`` [g N m-2] on the days ``calls`` (the pass reaches the state
    update), else kept.

    Source: DSSAT-CSM v4.8.6.0 MZ_GROSUB.for:1897.
    """
    return jnp.where(calls, wtnup + trnu * pltpop, wtnup)


def growth_demand(pcarb: Array, grort: Array, carbo: Array) -> tuple[Array, Array]:
    """``(PDWI, PGRORT) = (PCARB (1 - GRORT / CARBO), PCARB GRORT / CARBO)`` [g plant-1 d-1]: the new
    growth's potential dry matter and its root part (``CARBO > 0`` after the floor of :1761-1763).

    Source: DSSAT-CSM v4.8.6.0 MZ_GROSUB.for:1766-1769.
    """
    return pcarb * (1.0 - safe_div(grort, carbo)), pcarb * safe_div(grort, carbo)


def n_uptake_kernel(
    n: CeresNState,
    t: CropTissueN,
    conc: SoilNConc,
    rlv: Array,
    sw: Array,
    soil: CeresSoil,
    xstage: Array,
    pltpop: Array,
    pdwi: Array,
    pgrort: Array,
    ptf: Array,
    c: CeresNCoefficients,
) -> NUptake:
    """One call of ``MZ_NUPTAK``: ``n`` is the tissue nitrogen after the grain nitrogen block (its
    ``stovn``, ``rootn``, ``tanc``, ``ranc``), ``t`` the day's PN4 (pre-growth ``rtwt``, ``stovwt``,
    today's ``tcnp``), ``rlv`` yesterday's root length density [n_crop, n_layer], ``pdwi`` and
    ``pgrort`` the new growth's dry matter and root part [g plant-1] (:func:`growth_demand`), ``ptf``
    the tops fraction of the last growing day; the arguments of the Fortran routine.

    Source: DSSAT-CSM v4.8.6.0 MZ_NUPTAK.for:100-289.
    """
    u = c.uptake
    rcnp = c.species.rcnp
    rtwt, stovwt, tcnp = t.rtwt, t.stovwt, t.tcnp
    dlayr = soil.dlayr

    # :100-132 initial concentrations from the pre-growth weights; layer amounts from the ppm
    ranc0 = jnp.where(rtwt > 0.0, safe_div(n.rootn, rtwt), n.ranc)
    tanc0 = jnp.where(stovwt > 0.0, safe_div(n.stovn, stovwt), n.tanc)
    trlv = jnp.sum(rlv * dlayr, axis=-1)
    sno3 = safe_div(conc.no3_ppm, conc.kg2ppm)
    snh4 = safe_div(conc.nh4_ppm, conc.kg2ppm)

    # :138-153 demand of new growth, tops and roots [g N plant-1]
    pdwi = jnp.where(pdwi == 0.0, u.pdwi_default, pdwi)
    dng = jnp.where(xstage <= u.dng_xstage, 0.0, pdwi * tcnp)
    tndem = stovwt * (tcnp - tanc0) + dng
    rndem = rtwt * (rcnp - ranc0) + pgrort * rcnp
    ndem = tndem + rndem
    andem = ndem * pltpop * KG_HA_PER_G_M2

    # :165-188 potential supply of the rooted layers [kg N ha-1]
    rooted = rlv != 0.0
    idx = jnp.arange(rlv.shape[-1])
    l1 = jnp.max(jnp.where(rooted, idx, -1), axis=-1)  # 0-based last rooted layer, -1 without roots
    upto = idx <= l1[..., None]
    rel = safe_div(sw - soil.ll, soil.sat - soil.ll)
    smdfr = u.smdfr_max - u.smdfr_curv * (rel - u.smdfr_opt) ** 2
    smdfr = jnp.minimum(jnp.maximum(smdfr, 0.0), 1.0)
    rfac = 1.0 - jnp.exp(-u.rfac_rlv * rlv)
    fnh4 = soil.shf * u.fnh4_shf
    fno3 = soil.shf * u.fno3_shf
    rnh4u = jnp.where(
        rooted, jnp.maximum(rfac * smdfr * fnh4 * (conc.nh4_ppm - u.nh4_unavail) * dlayr, 0.0), 0.0
    )
    rno3u = jnp.where(rooted, jnp.maximum(rfac * smdfr * fno3 * conc.no3_ppm * dlayr, 0.0), 0.0)
    trnu_pot = jnp.sum(rno3u + rnh4u, axis=-1)

    # :194-202 factor of the uptake to the demand; early RETURN when demand > 0 and no supply
    no_demand = andem <= 0.0
    andem_c = jnp.minimum(andem, trnu_pot)
    early = ~no_demand & (trnu_pot == 0.0)
    nuf = jnp.where(no_demand, 0.0, safe_div(andem_c, trnu_pot))

    # :208-224 uptake of the rooted layers, floors of 0.25 / 0.5 ppm left in the soil
    xmin3 = safe_div(u.no3_floor, conc.kg2ppm)
    xmin4 = safe_div(u.nh4_floor, conc.kg2ppm)
    uno3 = jnp.maximum(jnp.minimum(rno3u * nuf[..., None], sno3 - xmin3), 0.0)
    unh4 = jnp.maximum(jnp.minimum(rnh4u * nuf[..., None], snh4 - xmin4), 0.0)
    uno3 = jnp.where(upto & ~early[..., None], uno3, 0.0)
    unh4 = jnp.where(upto & ~early[..., None], unh4, 0.0)
    trnu_kg = jnp.sum(uno3 + unh4, axis=-1)
    trnu = jnp.where(pltpop > 0.0, safe_div(trnu_kg, pltpop * KG_HA_PER_G_M2), 0.0)

    # :229-235 demand limited to the uptake
    cap = ndem > trnu
    factor = safe_div(trnu, ndem)
    ndem_c = jnp.where(cap, trnu, ndem)
    tndem_c = jnp.where(cap, tndem * factor, tndem)
    rndem_c = jnp.where(cap, rndem * factor, rndem)

    # :237-283 root senescence and the partition of the uptake (net of the senesced root N)
    grows = (ndem_c > 0.0) & (trnu > 0.0) & ~early
    rnloss = safe_div(
        ranc0[..., None] * rtwt[..., None] * u.root_n_loss * pltpop[..., None] * rlv * dlayr,
        trlv[..., None],
    )
    rnloss = jnp.where(upto, rnloss, 0.0)
    res_n = rnloss * KG_HA_PER_G_M2
    res_dm = jnp.where(
        ranc0[..., None] > 0.0,
        safe_div(res_n, ranc0[..., None]),
        coef_div(res_n * u.residue_cn, u.residue_c_frac),
    )
    trnlos = jnp.sum(rnloss, axis=-1)
    split = grows & (ndem_c > 0.0) & (pltpop > 0.0)
    dstovn = jnp.where(split, safe_div(tndem_c, ndem_c) * trnu - ptf * safe_div(trnlos, pltpop), 0.0)
    drootn = jnp.where(split, safe_div(rndem_c, ndem_c) * trnu - (1.0 - ptf) * safe_div(trnlos, pltpop), 0.0)

    # :285-289 tissue nitrogen and concentrations at the end of the call
    stovn = n.stovn + jnp.where(early, 0.0, dstovn)
    rootn = n.rootn + jnp.where(early, 0.0, drootn)
    tanc = jnp.where(stovwt > 0.0, safe_div(stovn, stovwt), tanc0)
    ranc_end = safe_div(rootn, rtwt - u.ranc_rtwt_loss * rtwt)
    ranc = jnp.where((rtwt > u.ranc_rtwt_gate * rtwt) & (rtwt > 0.0) & ~early, ranc_end, ranc0)
    senesce = grows[..., None] & upto
    return NUptake(
        stovn=stovn,
        rootn=rootn,
        tanc=jnp.where(early, tanc0, tanc),
        ranc=ranc,
        uno3=uno3,
        unh4=unh4,
        res_n=jnp.where(senesce, res_n, 0.0),
        res_dm=jnp.where(senesce, res_dm, 0.0),
        senesce=senesce,
        trnu=jnp.where(early, 0.0, trnu),
        trnlos=jnp.where(grows, trnlos, 0.0),
    )


@process(
    reads=(
        "n",
        "tissue_n_out",
        "soil_n_in",
        "soil_n_conc_in.kg2ppm",
        "roots.rlv",
        "water_in.sw",
        "phen.xstage",
        "growth.pltpop",
        "growth.grort",
        "growth.carbo",
        "n_uptake_out",
        "residue_out",
        "season",
    ),
    writes=("n", "n_uptake_out", "residue_out"),
    source="DSSAT-CSM v4.8.6.0 Plant/CERES-Maize/MZ_NUPTAK.for (BSD-3), called at MZ_GROSUB.for:1771",
    fortran_name="MZ_NUPTAK",
    key="crop/ceres_maize.n_uptake@dssat-4.8.6.0:faithful",
    provenance="translated_bsd3",
    grid="dssat_layers",
    ref_build="dscsm048 v4.8.6.0 (build486)",
    sources=(
        (
            "nitrogen demand of new growth, tops and roots",
            "MZ_NUPTAK.for:138-159; PDWI, PGRORT MZ_GROSUB.for:1766-1769",
        ),
        ("potential supply of the rooted layers (water, root and SHF factors)", "MZ_NUPTAK.for:165-188"),
        ("uptake factor NUF, floors of 0.25 / 0.5 ppm", "MZ_NUPTAK.for:194-224"),
        ("root senescence RNLOSS -> SENESCE%ResE / ResWt", "MZ_NUPTAK.for:237-272"),
        ("stover and root nitrogen, TANC, RANC", "MZ_NUPTAK.for:274-289"),
        ("season's uptake WTNUP = WTNUP + TRNU PLTPOP", "MZ_GROSUB.for:802 (SEASINIT), 1897"),
        ("NO3 = SNO3 KG2PPM, NH4 = SNH4 KG2PPM from P20 and PN7's KG2PPM", "SOILNI.for:926-927"),
        ("UNO3 = UNH4 = 0 in stage 6 and outside stages 1-6", "MZ_GROSUB.for:1594; MZ_CERES.for:728"),
        ("SENESCE reset to 0 every day from the sowing date on", "Plant/plant.for:352-357 (RATE)"),
    ),
    deviates=(
        (
            "the layer sums run as array reductions, not in Fortran's layer order",
            "no loops over layers in a process; the sums differ only in rounding",
            "tests/integration/test_ceres_maize_n_dssat.py tolerances",
        ),
        (
            "DSSAT single precision (REAL*4) is not reproduced",
            "the kernels run in float64 (float32 with AGRI_JAX_X64=0)",
            "tests/integration/test_ceres_maize_n_dssat.py tolerances",
        ),
    ),
)
def ceres_n_uptake(
    state: CeresMaizeNState, params: CeresMaizeNParams, forcing_t: CeresForcing
) -> CeresMaizeNState:
    """``MZ_NUPTAK`` on the days ``MZ_GROSUB`` reaches it; P21 zero in stage 6 and outside the calls,
    kept on the stage-5 days that return early; P18 zero where ``MZ_NUPTAK`` does not set it.
    Forcing read: none.

    Source: DSSAT-CSM v4.8.6.0 Plant/CERES-Maize/MZ_NUPTAK.for (BSD-3).
    """
    p = params.in_season(state.season)
    c = p.n_coef()
    n = state.n
    if n is None:
        raise ValueError("the plant nitrogen entries need CeresMaizeNState.initial(..., nitrogen=True)")
    t = state.tissue_n_out
    g = state.growth
    pdwi, pgrort = growth_demand(n.pcarb, g.grort, g.carbo)
    k = n_uptake_kernel(
        n,
        t,
        soil_n_ppm(state.soil_n_in, state.soil_n_conc_in.kg2ppm),
        state.roots.rlv,
        jnp.asarray(state.water_in.sw),
        p.soil,
        state.phen.xstage,
        g.pltpop,
        pdwi,
        pgrort,
        n.ptf,
        c,
    )
    calls = state_update_day(t, g.pltpop, p)
    gs = t.grosub_stage
    keep_up = (gs == ISTAGE_EFG) & ~calls  # the stage-5 return at MZ_GROSUB.for:1434
    old_up = state.n_uptake_out
    zero = jnp.zeros_like(old_up.no3)
    cl = calls[..., None]
    up = CropNUptake(
        no3=jnp.where(cl, k.uno3, jnp.where(keep_up[..., None], old_up.no3, zero)),
        nh4=jnp.where(cl, k.unh4, jnp.where(keep_up[..., None], old_up.nh4, zero)),
    )
    # stage 6 (MZ_GROSUB.for:1594) and the days without a call (MZ_CERES.for:728) give zero
    # SENESCE is reset every day from the sowing date on (Plant/plant.for:352-357, RATE) and set by
    # MZ_NUPTAK in the rooted layers on the days it splits the uptake; the surface terms stay 0
    res = state.residue_out
    sen = cl & k.senesce
    new_res = CropResidueOut(
        surface_dm=jnp.zeros_like(res.surface_dm),
        surface_n=jnp.zeros_like(res.surface_n),
        root_dm=jnp.where(sen, k.res_dm, 0.0),
        root_n=jnp.where(sen, k.res_n, 0.0),
        kind=res.kind,
    )
    new_n = n.replace(
        stovn=jnp.where(calls, k.stovn, n.stovn),
        rootn=jnp.where(calls, k.rootn, n.rootn),
        tanc=jnp.where(calls, k.tanc, n.tanc),
        ranc=jnp.where(calls, k.ranc, n.ranc),
        wtnup=season_uptake(n.wtnup, k.trnu, g.pltpop, calls),
    )
    return eqx.tree_at(lambda z: (z.n, z.n_uptake_out, z.residue_out), state, (new_n, up, new_res))
