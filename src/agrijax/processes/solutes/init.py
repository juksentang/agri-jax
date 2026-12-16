"""Season initialisation of the DSSAT-CSM v4.8.6.0 inorganic soil nitrogen: ``SoilNi`` SEASINIT.

``SoilNi`` SEASINIT (``S/Inorganic_N/SOILNI.for:224-334``) zeroes the season accumulators, the
denitrification lag and the rates, calls ``SoilNi_init`` (``S/Inorganic_N/SoilNi_init.for:32``)
and ``NCHECK_inorg`` (``S/Inorganic_N/NCHECK_inorg.for:13``), forms ``SWEF`` from the SEASINIT top
layer (``:292``), initialises ``Denit_Ceres`` (``S/GHG/Denit_Ceres.for:59-69``: ``DLAG``,
``NDAYS_WET``) and ``nox_pulse`` (``S/GHG/nox_pulse.f90:83-99``), then runs its INTEGR part once
(``:888-999``, ``SEASINIT .OR. INTEGR``: ``NO3 = SNO3 KG2PPM``, ``NCHECK_inorg``):

* ``KG2PPM = 10 / (BD DLAYR)`` of the SEASINIT soil, as ``SOILDYN``'s SEASINIT call before it forms
  it (``S/SoilUtilities/SOILDYN.for:997``): the conversion of the pools and the value the first RATE
  call reads (``solutes``' carried ``kg2ppm``; ``SOILDYN`` changes it next in its INTEGR, ``:1368``);
* ``TFNITY = 0`` below 5 degC, else ``0.0009766 ST^2`` (``SoilNi_init.for:115-119``), at the SEASINIT
  ``ST`` (:data:`SEASINIT_ST`, 0: no soil temperature exists yet);
* ``NO3 = max(NO3, 1e-6)``, ``NH4 = max(NH4, 1e-6)``, ``SNO3 = NO3 / KG2PPM``,
  ``SNH4 = NH4 / KG2PPM``, ``UREA = 0`` (``:127-135``) on the layers ``1..NLAYR``;
* ``SWEF = 0.9 - 0.00038 (DLAYR(1) - 30)^2`` (``SOILNI.for:292``) from the SEASINIT ``DLAYR(1)``;
  the daily replayed ``DLAYR(1)`` moves with the soil organic matter and is never used for it;
* the SEASINIT calls of ``FLOOD_CHEM`` and ``OXLAYER`` (``:294-307``,
  :func:`~agrijax.processes.solutes.oxlayer.oxlayer_seasinit`) on the initialised top layer, with
  ``BD1 = BD(1)`` of the SEASINIT soil and the season-start ``OC(1)`` of ``SoilNInitial``, which the
  first RATE call also reads (``SOILDYN`` replaces it in its first INTEGR, ``SOILDYN.for:1202``).

The DayCent denitrification (``MEGHG = 1``) and the N2O outputs (``N2Oemit``, ``OpN2O``) are not ported.

Source: DSSAT-CSM v4.8.6.0 Soil/Inorganic_N/SOILNI.for, SoilNi_init.for, NCHECK_inorg.for,
OXLAYER.for; Soil/FloodN/Flood_Chem.for; Soil/GHG/Denit_Ceres.for, nox_pulse.f90 (BSD-3).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, NamedTuple

import equinox as eqx
import jax.numpy as jnp
from jax.typing import ArrayLike
from jaxtyping import Array

from agrijax.core.grad import safe_div
from agrijax.core.process import process
from agrijax.iface.nitrogen import SoilNConc
from agrijax.iface.soil import SoilMineralN

from .coefficients import SOILNI_COEFFICIENTS, SoilNiCoefficients
from .oxlayer import OxCarry, oxlayer_seasinit
from .state import SolutesParams, SolutesState

__all__ = [
    "INIT_FORCING",
    "INIT_WRITES",
    "SEASINIT_ST",
    "NCheck",
    "SoilNiInit",
    "ncheck_inorg",
    "nox_pulse_initial",
    "soilni_init",
    "soilni_init_layers",
    "solutes_initial",
    "swef_initial",
]


class SoilNiInit(NamedTuple):
    """The outputs of ``SoilNi_init`` (``SoilNi_init.for:110-136``) on the layers."""

    no3: Array  # mg kg-1, floored initial concentration
    nh4: Array  # mg kg-1
    sno3: Array  # kg ha-1
    snh4: Array  # kg ha-1
    urea: Array  # kg ha-1
    tfnity: Array  # -


class NCheck(NamedTuple):
    """``NCHECK_inorg``'s zero floors and the nitrogen they add (a day's diagnostic)."""

    sno3: Array
    snh4: Array
    urea: Array
    gain: Array  # kg ha-1, sum of the negative values set to 0


#: the soil temperature ``SoilNi_init`` reads at the season initialisation [degC]: ``LAND`` calls
#: ``SOIL`` SEASINIT (``CSM_Main/LAND.for:239``) before ``SPAM`` SEASINIT (``:254``), whose ``STEMP``
#: initialisation first sets ``ST`` (``SPAM/STEMP.for:191``), so ``ST`` still holds the zero of its
#: declaration (``LAND.for:68``); measured on the call dumps (``test_solutes_season_dssat.py``). Below
#: ``tfnity_st_min``, so ``TFNITY`` starts at 0.
SEASINIT_ST = 0.0


def soilni_init_layers(
    no3_init: ArrayLike,
    nh4_init: ArrayLike,
    kg2ppm: ArrayLike,
    st: ArrayLike,
    active: ArrayLike,
    c: SoilNiCoefficients = SOILNI_COEFFICIENTS,
) -> SoilNiInit:
    """``SoilNi_init`` on the layers ``1..NLAYR`` (``active``); padded layers hold nothing.

    Source: DSSAT-CSM v4.8.6.0 Soil/Inorganic_N/SoilNi_init.for:110-136 (BSD-3).
    """
    active = jnp.asarray(active)
    st = jnp.asarray(st)
    tfnity = jnp.where(st < c.tfnity_st_min, 0.0, c.tfnity_st2 * st * st)
    no3 = jnp.maximum(jnp.asarray(no3_init), c.n_init_floor)
    nh4 = jnp.maximum(jnp.asarray(nh4_init), c.n_init_floor)
    sno3 = safe_div(no3, kg2ppm)
    snh4 = safe_div(nh4, kg2ppm)
    zero = jnp.zeros_like(sno3)
    return SoilNiInit(
        no3=jnp.where(active, no3, zero),
        nh4=jnp.where(active, nh4, zero),
        sno3=jnp.where(active, sno3, zero),
        snh4=jnp.where(active, snh4, zero),
        urea=zero,
        tfnity=jnp.where(active, tfnity, zero),
    )


def ncheck_inorg(sno3: ArrayLike, snh4: ArrayLike, urea: ArrayLike) -> NCheck:
    """``NCHECK_inorg``: a negative ``SNO3``, ``SNH4`` or ``UREA`` is set to 0 (and with it ``NO3``,
    ``NH4``, which the callers form from the floored amounts). The reference's warning is never
    written (it tests the value after setting it to 0, ``NCHECK_inorg.for:40-64``).

    Source: DSSAT-CSM v4.8.6.0 Soil/Inorganic_N/NCHECK_inorg.for:35-65 (BSD-3).
    """
    sno3, snh4, urea = jnp.asarray(sno3), jnp.asarray(snh4), jnp.asarray(urea)
    gain = -(
        jnp.sum(jnp.minimum(sno3, 0.0), axis=-1)
        + jnp.sum(jnp.minimum(snh4, 0.0), axis=-1)
        + jnp.sum(jnp.minimum(urea, 0.0), axis=-1)
    )
    return NCheck(
        sno3=jnp.where(sno3 < 0.0, 0.0, sno3),
        snh4=jnp.where(snh4 < 0.0, 0.0, snh4),
        urea=jnp.where(urea < 0.0, 0.0, urea),
        gain=gain,
    )


def swef_initial(dlayr1: ArrayLike, c: SoilNiCoefficients = SOILNI_COEFFICIENTS) -> Array:
    """``SWEF = 0.9 - 0.00038 (DLAYR(1) - 30)^2`` from the SEASINIT top layer.

    Source: DSSAT-CSM v4.8.6.0 Soil/Inorganic_N/SOILNI.for:292 (BSD-3).
    """
    d = jnp.asarray(dlayr1) - c.swef_dlayr_ref
    return c.swef_max - c.swef_curv * (d * d)


def nox_pulse_initial(dtype: Any = None) -> tuple[Array, Array, Array, Array, Array]:
    """``nox_pulse`` SEASINIT: the rain record 0, the pulse multipliers 1, ``PFLAG = 0``
    (``(ppt, pulse_l, pulse_m, pulse_h, pflag)``; the pointers are implicit, the buffers are kept
    rotated with the current entry first).

    Source: DSSAT-CSM v4.8.6.0 Soil/GHG/nox_pulse.f90:83-99 (BSD-3).
    """
    c = SOILNI_COEFFICIENTS
    return (
        jnp.zeros((c.ppt_days,), dtype),
        jnp.ones((c.pl_days,), dtype),
        jnp.ones((c.pm_days,), dtype),
        jnp.ones((c.ph_days,), dtype),
        jnp.zeros((), jnp.int32),
    )


#: the forcing fields ``soilni_init`` reads: the SEASINIT soil (the first row)
INIT_FORCING: tuple[str, ...] = ("dlayr", "bd")
#: the state paths ``soilni_init`` writes: every own field and the P19/PN7 records
INIT_WRITES: tuple[str, ...] = (
    "sno3", "snh4", "urea", "dltsno3", "dltsnh4", "dlturea", "tfnity", "dlag", "ndays_wet", "swef",
    "ppt", "pulse_l", "pulse_m", "pulse_h", "pflag", "nitrif", "n2o_nitrif", "noflux", "denitrif",
    "n2o_denit", "n2_flux", "tnitrify", "tnofluxd", "tleachd", "nnom_residual", "ncheck_gain",
    "no3_plant", "nh4_plant", "wtnup", "cumsumfert", "cminern", "cimmobn", "cnitrify", "cn2onitrif",
    "cnoflux", "cnox", "cn2odenit", "cn2", "cleach", "cntiledr", "soil_n", "soil_n_conc", *OxCarry._fields,
    "amloss", "ox_gain", "oc1", "kg2ppm",
)  # fmt: skip


@process(
    reads=(),
    writes=INIT_WRITES,
    source=(
        "DSSAT-CSM v4.8.6.0 Soil/Inorganic_N/SOILNI.for SEASINIT, SoilNi_init.for, NCHECK_inorg.for (BSD-3)"
    ),
    fortran_name="SoilNi_init",
    key="solutes/soilni_init@dssat-4.8.6.0:faithful",
    provenance="translated_bsd3",
    grid="dssat_layers",
    ref_build=(
        "dscsm048 v4.8.6.0 (gfortran, instrumented build that dumps the SoilNi_init and SoilNi entry and "
        "exit values; its printed outputs equal those of the plain build)"
    ),
    sources=(
        ("season accumulators, rates and lags to 0", "Soil/Inorganic_N/SOILNI.for:227-280"),
        ("KG2PPM of the SEASINIT soil", "Soil/SoilUtilities/SOILDYN.for:997"),
        ("SOIL SEASINIT before SPAM SEASINIT: ST = 0", "CSM_Main/LAND.for:239, 254; SPAM/STEMP.for:191"),
        ("TFNITY from the SEASINIT ST", "Soil/Inorganic_N/SoilNi_init.for:110-119"),
        ("initial NO3, NH4 floors and kg ha-1, urea 0", "Soil/Inorganic_N/SoilNi_init.for:124-136"),
        ("negative pools to 0", "Soil/Inorganic_N/NCHECK_inorg.for:35-65"),
        ("SWEF from the SEASINIT DLAYR(1)", "Soil/Inorganic_N/SOILNI.for:292"),
        ("DLAG, NDAYS_WET to 0", "Soil/GHG/Denit_Ceres.for:59-69"),
        ("NO pulse buffers", "Soil/GHG/nox_pulse.f90:83-99"),
        ("INTEGR part of SEASINIT: NO3 = SNO3 KG2PPM, NCHECK", "Soil/Inorganic_N/SOILNI.for:888-934"),
        ("FLOOD_CHEM SEASINIT: BD1, OXLAYR % ALGACT", "Soil/FloodN/Flood_Chem.for:109-131, 340-350"),
        ("OXLAYER SEASINIT", "Soil/Inorganic_N/OXLAYER.for:119-142, 458-465; SOILNI.for:294-307"),
    ),
    deviates=(
        (
            "sequential and forecast runs (RNMODE Q or F, RUN > 1) are not supported: the reference keeps "
            "the previous season's pools there (SoilNi_init.for:77)",
            "the init always initialises; a caller chaining seasons carries the state itself",
            "soilni_init",
        ),
        (
            "the initial concentrations are read from SolutesParams (SoilNInitial), not from the FileX "
            "*INITIAL CONDITIONS section (SoilNi_init.for:81-101)",
            "file reading is host-side (io/dssat), the kernel takes the values",
            "SolutesParams",
        ),
    ),
)
def soilni_init(state: SolutesState, params: SolutesParams, forcing_t: Any) -> SolutesState:
    """``SoilNi`` SEASINIT on the SEASINIT soil (forcing fields read: :data:`INIT_FORCING`; a padded
    layer has ``dlayr = 0``): every own field, the carried ``KG2PPM``, the oxidation layer and the
    P19/PN7 records of the first day.

    Source: DSSAT-CSM v4.8.6.0 Soil/Inorganic_N/SOILNI.for:224-334, 888-934;
    Soil/SoilUtilities/SOILDYN.for:997 (BSD-3).
    """
    c = params.coef()
    dt = state.sno3.dtype
    # the SEASINIT soil (no port has been written yet) and SOILDYN's SEASINIT KG2PPM of it (0 on a
    # padded layer)
    dlayr = jnp.asarray(forcing_t.dlayr, dt)
    bd = jnp.asarray(forcing_t.bd, dt)
    kg2ppm = safe_div(c.kg2ppm_num, bd * dlayr).astype(dt)
    active = dlayr > 0.0
    st = jnp.full(dlayr.shape, SEASINIT_ST, dt)
    ini = soilni_init_layers(params.initial.no3_init, params.initial.nh4_init, kg2ppm, st, active, c)
    chk = ncheck_inorg(ini.sno3, ini.snh4, ini.urea)
    # the INTEGR part of SEASINIT adds the zero rates and forms the concentrations again
    chk = ncheck_inorg(chk.sno3 + 0.0, chk.snh4 + 0.0, chk.urea + 0.0)
    no3 = chk.sno3 * kg2ppm
    nh4 = chk.snh4 * kg2ppm
    ppt, pl, pm, ph, pflag = nox_pulse_initial(dt)
    z = jnp.zeros_like(state.sno3)
    s = jnp.zeros((), dt)
    iz = jnp.zeros(state.sno3.shape, jnp.int32)
    ox = oxlayer_seasinit(
        bd1=bd[..., 0], oc1=jnp.asarray(params.initial.oc, dt)[..., 0],
        ph1=jnp.asarray(params.initial.ph, dt)[..., 0], urea1=chk.urea[..., 0], sno31=chk.sno3[..., 0],
        snh41=chk.snh4[..., 0], kg2ppm1=kg2ppm[..., 0], c=c,
    )  # fmt: skip
    soil_n = SoilMineralN(no3=chk.sno3, nh4=chk.snh4)
    conc = SoilNConc(no3_ppm=no3, nh4_ppm=nh4, kg2ppm=kg2ppm)
    new = dict(
        sno3=chk.sno3, snh4=chk.snh4, urea=chk.urea, dltsno3=z, dltsnh4=z, dlturea=z,
        tfnity=ini.tfnity.astype(dt), dlag=iz, ndays_wet=iz, swef=swef_initial(dlayr[..., 0], c).astype(dt),
        ppt=ppt, pulse_l=pl, pulse_m=pm, pulse_h=ph, pflag=pflag, nitrif=z, n2o_nitrif=z, noflux=z,
        denitrif=z, n2o_denit=z, n2_flux=z, tnitrify=s, tnofluxd=s, tleachd=s, nnom_residual=s,
        ncheck_gain=s, no3_plant=no3, nh4_plant=nh4, wtnup=s, cumsumfert=s, cminern=s, cimmobn=s,
        cnitrify=s, cn2onitrif=s, cnoflux=s, cnox=s, cn2odenit=s, cn2=s, cleach=s, cntiledr=s,
        soil_n=soil_n, soil_n_conc=conc, **ox._asdict(), amloss=s, ox_gain=s,
        oc1=jnp.asarray(params.initial.oc, dt)[..., 0], kg2ppm=kg2ppm,
    )  # fmt: skip
    names = tuple(new)
    return eqx.tree_at(lambda s: tuple(getattr(s, k) for k in names), state, tuple(new.values()))


def solutes_initial(
    params: SolutesParams,
    dlayr: ArrayLike,
    *,
    bd: ArrayLike,
    n_crop: int = 1,
    dtype: Any = None,
) -> SolutesState:
    """The initialised state on the SEASINIT soil (``dlayr``, ``bd`` [n_layer]), with the input ports
    empty (:func:`soilni_init` on :meth:`SolutesState.zeros`).

    Source: DSSAT-CSM v4.8.6.0 Soil/Inorganic_N/SOILNI.for:224-334 (BSD-3).
    """
    dlayr = jnp.asarray(dlayr, dtype)
    zeros = SolutesState.zeros(dlayr.shape[-1], n_crop, dlayr.dtype)
    day = SimpleNamespace(dlayr=dlayr, bd=jnp.asarray(bd, dlayr.dtype))
    return soilni_init(zeros, params, day)
