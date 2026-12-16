"""``SoilNi`` RATE of DSSAT-CSM v4.8.6.0 on the DSSAT layers: the entry ``solutes.rate``.

The day's rates of the inorganic soil nitrogen (``S/Inorganic_N/SOILNI.for:340-877``), in the
reference's order:

1. yesterday's plant uptake (P22, lag 1) leaves the pools, ``NO3 = SNO3 KG2PPM``, ``NH4 = SNH4
   KG2PPM`` and the uptake is accumulated (``:349-358``);
2. today's fertiliser additions (``SoilNAdditions``, ``:361-375``);
3. the oxidation layer's RATE call (``:420-427``; :mod:`.oxlayer`): from the season's first surface
   application (``UNINCO``) on, the hourly urea hydrolysis, ammonia volatilisation and
   nitrification of the oxidised surface layer replace the top layer's rates so far; then the
   carried ``OC(1)`` the next call reads, from yesterday's ``SomLitC`` (``SOILDYN.for:1202``);
4. on the day ``DOY = IUOF`` the remaining urea becomes ammonium (``:432-443``);
5. the NO pulse of rain (``nox_pulse``, ``:447-448``) and the relative diffusivity
   (``DayCent_diffusivity``, ``:451``) on the porosity of the day;
6. per layer the soil water factor, the urea hydrolysis, the net mineralisation (its downward
   carry a :func:`~agrijax.core.depth_scan.depth_scan`) and the nitrification with its N2O and NO
   (``:475-733``);
7. ``Denit_Ceres`` and the NO of the denitrification (``:742-812``);
8. ``NFLUX`` for the urea (while urea is present) and the nitrate (``:856-868``);
9. the concentrations after the rates (``NO3_plant``, ``NH4_plant``, ``:873-876``).

The day's rates are kept in the state (``dltsno3``, ``dltsnh4``, ``dlturea``) for
``solutes.integr`` (:mod:`.integrate`). ``N2Oemit`` (the N2O emission record) is not ported.

The day's soil and canopy are read from their ports: the start-of-day ``SW`` (P7), ``ST`` of
yesterday's ``STEMP`` (PC3: ``SOIL`` RATE runs before ``SPAM`` RATE, ``CSM_Main/LAND.for:311, 325``), the
canopy's ``XHLAI`` of yesterday (P6 ``lai``, lag 1, one crop) and today's ``MSALB`` (PD2, written in
``SOILDYN`` RATE before ``SoilNi`` RATE) for the oxidation layer (``OXLAYER.for:91, 185``); ``KG2PPM``
of the phase ``soil`` is ``solutes``' own carried state (yesterday's ``SOILDYN`` INTEGR value, stored
by ``solutes.integr``; on the first day the SEASINIT one of ``solutes.init``).

Source: DSSAT-CSM v4.8.6.0 Soil/Inorganic_N/SOILNI.for:340-877 and the routines it calls (BSD-3).
"""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax.numpy as jnp

from agrijax.core.grad import _divide, safe_div
from agrijax.core.process import GradientConvention, process

from .denit import denit_ceres, no_from_denit, wfps
from .diffusiv import daycent_diffusivity, porosity
from .hydrolysis import tfurea, urea_hydrolysis, wfsom
from .mineralise import net_mineralisation
from .nflux import nflux
from .nitrify import nitrification, nox_pulse
from .oxlayer import OxCarry, oxlayer_rate
from .state import SolutesParams, SolutesState

__all__ = ["RATE_FORCING", "RATE_READS", "RATE_WRITES", "soilni_rate"]

#: the forcing fields ``solutes.rate`` reads (each at its phase, :class:`.state.SolutesForcing`)
RATE_FORCING: tuple[str, ...] = (
    "drn", "upflow", "rain", "snow", "bd", "dlayr", "ll", "dul", "sat", "additions.fert_day",
    "additions.add_no3", "additions.add_nh4", "additions.add_urea", "additions.iuon", "additions.urea_flush",
    "additions.uninco", "additions.add_oxu", "additions.add_oxh4", "additions.add_oxn3", "additions.fertype",
    "additions.lfd10", "yrdoy", "es", "srad", "tmax", "tmin",
)  # fmt: skip
#: the state paths ``solutes.rate`` reads: its own fields (``kg2ppm`` carried) and the ports P7
#: (``sw``), PC3 (``soil_temp.st``), P6 (``canopy.lai``, lag 1), PD2 (``albedo.msalb``), PN5
#: (``som_flux``) and P22 (``uptake``, lag 1)
RATE_READS: tuple[str, ...] = (
    "sno3", "snh4", "urea", "tfnity", "dlag", "ndays_wet", "swef", "ppt", "pulse_l", "pulse_m",
    "pulse_h", "pflag", "wtnup", "cumsumfert", "cnox", "cn2odenit", "cn2", "cleach",
    "som_flux.mnr", "som_flux.imm", "som_flux.ssomc", "som_flux.litc", "som_flux.somlitc",
    "uptake.no3", "uptake.nh4", *OxCarry._fields, "oc1", "kg2ppm", "sw", "soil_temp.st", "canopy.lai",
    "albedo.msalb",
)  # fmt: skip
#: the state paths ``solutes.rate`` writes
RATE_WRITES: tuple[str, ...] = (
    "sno3", "snh4", "dltsno3", "dltsnh4", "dlturea", "tfnity", "dlag", "ndays_wet", "ppt", "pulse_l",
    "pulse_m", "pulse_h", "pflag", "nitrif", "n2o_nitrif", "noflux", "denitrif", "n2o_denit", "n2_flux",
    "tnitrify", "tnofluxd", "tleachd", "nnom_residual", "no3_plant", "nh4_plant", "wtnup",
    "cumsumfert", "cnox", "cn2odenit", "cn2", "cleach", "dltoxu", "dltoxh4", "dltoxn3", "ibp", "daily_calc",
    "algact", "oxni", "oxph", "totaml", "amloss", "ox_gain", "oc1",
)  # fmt: skip


@process(
    reads=RATE_READS,
    writes=RATE_WRITES,
    source="DSSAT-CSM v4.8.6.0 Soil/Inorganic_N/SOILNI.for RATE (BSD-3)",
    fortran_name="SoilNi",
    key="solutes/soilni_rate@dssat-4.8.6.0:faithful",
    provenance="translated_bsd3",
    grid="dssat_layers",
    ref_build=(
        "dscsm048 v4.8.6.0 (gfortran, instrumented build that dumps the SoilNi, Denit_Ceres, NFLUX, "
        "DayCent_diffusivity and nox_pulse entry and exit values; its printed outputs equal those of "
        "the plain build)"
    ),
    sources=(
        ("KG2PPM of yesterday's SOILDYN INTEGR", "Soil/SoilUtilities/SOILDYN.for:997, 1368"),
        ("ST of yesterday's STEMP: SOIL RATE before SPAM RATE", "CSM_Main/LAND.for:311, 325"),
        ("yesterday's uptake, concentrations, WTNUP", "Soil/Inorganic_N/SOILNI.for:349-358"),
        ("fertiliser additions", "Soil/Inorganic_N/SOILNI.for:361-375"),
        ("DailyCalc cleared on a fertiliser day", "Soil/Inorganic_N/SOILNI.for:389"),
        ("oxidation layer RATE", "Soil/Inorganic_N/SOILNI.for:420-427; OXLAYER.for:148-431"),
        ("exchange with the oxidised layer", "Soil/Inorganic_N/EQUIL2.for:36-383"),
        ("OC(1) of the next RATE call", "Soil/SoilUtilities/SOILDYN.for:1202"),
        ("urea flush on DOY = IUOF", "Soil/Inorganic_N/SOILNI.for:432-443"),
        ("NO pulse", "Soil/GHG/nox_pulse.f90:107-170"),
        ("relative diffusivity", "Soil/GHG/diffusiv.for:119-154"),
        ("porosity of the day", "Soil/SoilUtilities/SOILDYN.for:1379-1380"),
        ("soil water factor, urea hydrolysis", "Soil/Inorganic_N/SOILNI.for:479-551"),
        ("net mineralisation with downward carry", "Soil/Inorganic_N/SOILNI.for:556-615"),
        ("Gilmour nitrification, N2O and NO", "Soil/Inorganic_N/SOILNI.for:620-731"),
        ("denitrification", "Soil/GHG/Denit_Ceres.for:89-265"),
        ("NO of the denitrification", "Soil/Inorganic_N/SOILNI.for:775-812"),
        ("urea and nitrate flow", "Soil/Inorganic_N/NFLUX.for:56-172; SOILNI.for:853-868"),
        ("pseudo-integration", "Soil/Inorganic_N/SOILNI.for:873-876"),
    ),
    deviates=(
        (
            "DSSAT single precision (REAL*4) is not reproduced bit for bit: profile sums (WTNUP, SUMFERT, "
            "the rain of nox_pulse) are reduced by XLA, not left to right",
            "the kernel runs in the precision of its inputs",
            "tests/integration/test_solutes_rate_dssat.py tolerances",
        ),
        (
            "flood (NBUND > 0, FLOOD > 0), tillage, tile drains, slow-release fertiliser, the "
            "nitrification and urease inhibitors, MEGHG 1/2 and NSWITCH 5/6 are not ported",
            "none occurs on the acceptance set; the caller refuses them",
            "solutes/state.py module docstring",
        ),
        (
            "the oxidation layer's run switch NSWITCH = 8 (no ammonia loss, OXLAYER.for:352-354) is not "
            "ported",
            "NSWITCH is 1 on the acceptance set; soil_n_inputs refuses 5-8",
            "solutes/oxlayer.py module docstring",
        ),
    ),
    gradient_conventions=(
        GradientConvention(
            "agrijax.processes.solutes.oxlayer.oxlayer_rate",
            "event_ste",
            "the oxidation layer's hourly mode IF (ALGACT .GE. 0.2 .OR. YRDOY .LT. LFD10) "
            "(OXLAYER.for:220-232) as the indicator of ALGACT - 0.2 on the day's step of ALGACT; ste: the "
            "ramp's derivative over the crossing day, exact: 0",
            "the mode changes the trip count of the hour loop (1 or 12 hours), a jump of the day's "
            "volatilisation and nitrification at ALGACT = 0.2 that jnp.where would cut from the derivative",
            "tests/unit/test_solutes_oxlayer.py::test_finite_gradients_across_the_switch",
        ),
        GradientConvention(
            "agrijax.processes.solutes.oxlayer.oxlayer_rate",
            "select_ste",
            "IHDAY = 1 or 12 of the mode (OXLAYER.for:224-232), the divisor of EQUIL2's hourly diffusion; "
            "ste: the blend's derivative on the hourly indicator, exact: jnp.where's",
            "with the masked hours it carries the jump of the mode switch",
            "tests/unit/test_solutes_oxlayer.py::test_finite_gradients_across_the_switch",
        ),
        GradientConvention(
            "agrijax.processes.solutes.oxlayer._hour_loop.hour.step",
            "select_ste",
            "the masked hour I of DO I = IST, IHR (OXLAYER.for:240-422), run where IST <= I <= IHR; ste: the "
            "blend's derivative on the hourly indicator, exact: jnp.where's",
            "the hours 1-5 and 7-12 run in the hourly mode only: the blend carries the jump of the mode "
            "switch",
            "tests/unit/test_solutes_oxlayer.py::test_finite_gradients_across_the_switch",
        ),
    ),
)
def soilni_rate(state: SolutesState, params: SolutesParams, forcing_t: Any) -> SolutesState:
    """``SoilNi`` RATE (forcing fields read: :data:`RATE_FORCING`; state and ports: :data:`RATE_READS`).
    One crop: the oxidation layer reads the canopy's ``XHLAI`` (a model of several crops is refused).

    Source: DSSAT-CSM v4.8.6.0 Soil/Inorganic_N/SOILNI.for:340-877 (BSD-3).
    """
    if state.canopy.lai.shape[-1] != 1:
        n = state.canopy.lai.shape[-1]
        raise ValueError(f"soilni_rate: the oxidation layer reads one canopy's XHLAI, got {n} crops")
    c = params.coef()
    dt = state.sno3.dtype
    a = lambda x: jnp.asarray(x, dt)  # noqa: E731
    # the day's soil: the ports P7, PC3, the carried KG2PPM, the phase-soil properties
    sw, st, kg2ppm = a(state.sw), a(state.soil_temp.st), a(state.kg2ppm)
    dul, sat, ll = a(forcing_t.dul), a(forcing_t.sat), a(forcing_t.ll)
    bd, dlayr = a(forcing_t.bd), a(forcing_t.dlayr)
    active = dlayr > 0.0
    zero = jnp.zeros_like(state.sno3)
    # 1. yesterday's uptake (P22 of every crop slot)
    uno3 = jnp.where(active, jnp.sum(a(state.uptake.no3), axis=0), zero)
    unh4 = jnp.where(active, jnp.sum(a(state.uptake.nh4), axis=0), zero)
    sno3 = state.sno3 - uno3
    snh4 = state.snh4 - unh4
    no3 = sno3 * kg2ppm
    nh4 = snh4 * kg2ppm
    wtnup = state.wtnup + jnp.sum(_divide(uno3 + unh4, c.kg_ha_per_g_m2))  # a true division
    # 2. fertiliser additions
    add = forcing_t.additions
    fert = jnp.asarray(add.fert_day, bool)
    add_no3 = jnp.where(active, a(add.add_no3), zero)
    add_nh4 = jnp.where(active, a(add.add_nh4), zero)
    add_urea = jnp.where(active, a(add.add_urea), zero)
    dltsno3 = jnp.where(fert, add_no3, zero)
    dltsnh4 = jnp.where(fert, add_nh4, zero)
    dlturea = jnp.where(fert, add_urea, zero)
    cumsumfert = state.cumsumfert + jnp.where(fert, jnp.sum(add_no3 + add_nh4 + add_urea), 0.0)
    # 3. oxidation layer (RATE) on layer 1, after SoilNi clears DailyCalc on a fertiliser day
    ox0 = OxCarry(*(getattr(state, k) for k in OxCarry._fields))
    ox0 = ox0._replace(daily_calc=jnp.where(fert, False, ox0.daily_calc))
    ox = oxlayer_rate(
        ox0, uninco=add.uninco, yrdoy=forcing_t.yrdoy, lfd10=add.lfd10, urea1=state.urea[..., 0],
        sno31=sno3[..., 0], snh41=snh4[..., 0], dlturea1=dlturea[..., 0], dltsno31=dltsno3[..., 0],
        dltsnh41=dltsnh4[..., 0], add_oxu=add.add_oxu, add_oxh4=add.add_oxh4, add_oxn3=add.add_oxn3,
        fertype=add.fertype, sw1=sw[..., 0], sat1=sat[..., 0], dul1=dul[..., 0], ll1=ll[..., 0],
        dlayr1=dlayr[..., 0], ph1=a(params.initial.ph)[..., 0], oc1=state.oc1,
        surcec=a(params.initial.cec)[..., 0], st1=st[..., 0], es=forcing_t.es, srad=forcing_t.srad,
        tmax=forcing_t.tmax, tmin=forcing_t.tmin, xhlai=state.canopy.lai[..., 0], msalb=state.albedo.msalb,
        c=c,
    )  # fmt: skip
    dlturea = dlturea.at[..., 0].set(ox.dlturea1)
    dltsno3 = dltsno3.at[..., 0].set(ox.dltsno31)
    dltsnh4 = dltsnh4.at[..., 0].set(ox.dltsnh41)
    # the OC(1) of the next RATE call: SOILDYN INTEGR on yesterday's SomLitC and today's soil
    oc1 = safe_div(a(state.som_flux.somlitc)[..., 1] * c.oc_conv, bd[..., 0] * dlayr[..., 0]) * c.oc_percent
    # 4. urea flush
    flush = jnp.asarray(add.urea_flush, bool)
    dltsnh4 = jnp.where(flush & active, dltsnh4 + state.urea, dltsnh4)
    dlturea = jnp.where(flush & active, dlturea - state.urea, dlturea)
    # 5. NO pulse, diffusivity
    pulse = nox_pulse(
        state.ppt, state.pulse_l, state.pulse_m, state.pulse_h, state.pflag,
        rain=forcing_t.rain, snow=forcing_t.snow, c=c,
    )  # fmt: skip
    krain_no = pulse.nox_puls
    poros = porosity(bd, dul, sat, c)
    dd0 = daycent_diffusivity(sw, dul, poros, active, c)
    # 6. water factor, hydrolysis, mineralisation, nitrification
    iuon = jnp.asarray(add.iuon, bool)
    wf = wfsom(sw, ll, dul, sat, state.swef, c)
    hyd = urea_hydrolysis(
        state.urea, dlturea, dltsnh4, iuon=iuon, ssomc=a(state.som_flux.ssomc)[1:], kg2ppm=kg2ppm,
        ph=a(params.initial.ph), wf=wf, tf=tfurea(st, c), c=c,
    )  # fmt: skip
    dlturea = jnp.where(active, hyd.dlturea, dlturea)
    dltsnh4 = jnp.where(active, hyd.dltsnh4, dltsnh4)
    mn = net_mineralisation(
        a(state.som_flux.mnr), a(state.som_flux.imm), snh4, dltsnh4, sno3, dltsno3, active
    )
    nit = nitrification(
        st=st, sw=sw, dul=dul, sat=sat, ph=a(params.initial.ph), nh4=nh4, kg2ppm=kg2ppm, tfnity=state.tfnity,
        snh4=snh4, dltsnh4=mn.dltsnh4, dltsno3=mn.dltsno3, dd0=dd0, krain_no=krain_no, active=active, c=c,
    )  # fmt: skip
    # 7. denitrification and its NO
    den = denit_ceres(
        no3=no3, sw=sw, dul=dul, sat=sat, st=st, ssomc=a(state.som_flux.ssomc)[1:],
        litc=a(state.som_flux.litc)[1:], kg2ppm=kg2ppm, sno3=sno3, dltsno3=nit.dltsno3,
        wfps=wfps(sw, poros), dlag=state.dlag, ndays_wet=state.ndays_wet, active=active, c=c,
    )  # fmt: skip
    dltsnh4, dno = no_from_denit(
        no_n2o_ratio=nit.no_n2o_ratio, n2o_denit=den.n2o_denit, krain_no=krain_no, snh4=snh4,
        dltsnh4=nit.dltsnh4, active=active,
    )  # fmt: skip
    noflux = nit.no_nitrif + dno
    # 8. urea and nitrate flow
    common = dict(
        adcoef=a(params.initial.adcoef), bd=bd, dlayr=dlayr, drn=a(forcing_t.drn), dul=dul,
        upflow=a(forcing_t.upflow), sw=sw,
    )  # fmt: skip
    fu = nflux(state.urea, dlturea, urea=True, active=active, c=c, **common)
    dlturea = jnp.where(iuon, fu.dltn, dlturea)
    leach_urea = jnp.where(iuon, fu.leach, 0.0)
    fn = nflux(sno3, den.dltsno3, urea=False, active=active, c=c, **common)
    dltsno3 = fn.dltn
    tleachd = leach_urea + fn.leach
    # 9. pseudo-integration
    no3_plant = (sno3 + dltsno3) * kg2ppm
    nh4_plant = (snh4 + dltsnh4) * kg2ppm
    new = dict(
        sno3=sno3, snh4=snh4, dltsno3=dltsno3, dltsnh4=dltsnh4, dlturea=dlturea, tfnity=nit.tfnity,
        dlag=den.dlag, ndays_wet=den.ndays_wet, ppt=pulse.ppt, pulse_l=pulse.pulse_l,
        pulse_m=pulse.pulse_m, pulse_h=pulse.pulse_h, pflag=pulse.pflag, nitrif=nit.nitrif,
        n2o_nitrif=nit.n2o_nitrif, noflux=noflux, denitrif=den.denitrif, n2o_denit=den.n2o_denit,
        n2_flux=den.n2_flux, tnitrify=jnp.sum(nit.nitrif), tnofluxd=jnp.sum(noflux), tleachd=tleachd,
        nnom_residual=mn.nnom, no3_plant=no3_plant, nh4_plant=nh4_plant, wtnup=wtnup,
        cumsumfert=cumsumfert, cnox=state.cnox + jnp.sum(den.denitrif),
        cn2odenit=state.cn2odenit + jnp.sum(den.n2o_denit), cn2=state.cn2 + jnp.sum(den.n2_flux),
        cleach=(state.cleach + leach_urea) + fn.leach, dltoxu=ox.carry.dltoxu, dltoxh4=ox.carry.dltoxh4,
        dltoxn3=ox.carry.dltoxn3, ibp=ox.carry.ibp, daily_calc=ox.carry.daily_calc, algact=ox.carry.algact,
        oxni=ox.carry.oxni, oxph=ox.carry.oxph, totaml=ox.carry.totaml, amloss=ox.amloss, ox_gain=ox.gain,
        oc1=oc1,
    )  # fmt: skip
    names = tuple(new)
    vals = tuple(jnp.asarray(new[k]).astype(getattr(state, k).dtype) for k in names)
    return eqx.tree_at(lambda s: tuple(getattr(s, k) for k in names), state, vals)
