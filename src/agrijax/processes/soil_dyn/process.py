"""The two registered processes of DSSAT-CSM v4.8.6.0 ``SOILDYN`` without tillage.

* ``soil_dyn/som_rate@dssat-4.8.6.0:faithful`` (:func:`soildyn_som_rate`): the organic-matter
  block of RATE (``Soil/SoilUtilities/SOILDYN.for:1056-1160``) on PS2 ``som_mass.somlit`` of the
  day before (``SOILDYN`` runs first in ``SOIL``, before the organic matter module, ``S/SOIL.for:126-160``)
  and the carried ``BD_SOM``: the pending ``BD_SOM``, ``DLAYR_SOM``, ``DUL_SOM``, ``LL_SOM``. With
  ``MEINF`` outside ``R``, ``S``, ``M`` (the static switch of the parameters, :1056) the block does
  not run and the pending values stay as they are (the baseline: SEASINIT sets them, :988-992, and
  nothing else touches them);
* ``soil_dyn/integr@dssat-4.8.6.0:faithful`` (:func:`soildyn_integr`): INTEGR (:1193-1409 without
  the tillage branch :1215-1353): ``OC`` from PN5 ``som_flux.somlitc`` of the day before on the
  routine's ``BD``, ``DLAYR`` of before the update, then the record from the pending values, written
  to PS1 ``soil_prop`` and kept as the routine's own ``BD``, ``DLAYR``, ``SAT``.

The first-call values ``SOM_PCT_init`` and ``BD_calc_init`` (:1026-1049) are formed by the season
start :func:`~.state.initial`. ``ALBEDO_avg`` (:1053) is the albedo row ``soil_water/soil_albedo``;
tillage (``TillEvent`` :1163-1185 and the tilled branch of INTEGR) is not ported.

Source: DSSAT-CSM v4.8.6.0 Soil/SoilUtilities/SOILDYN.for (BSD-3, Copyright 1998-2026 DSSAT
Foundation, University of Florida, International Fertilizer Development Center).
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp

from agrijax.core.process import GradientConvention, process

from .kernels import SomPending, soil_update, som_rate_pending
from .state import SoilDynParams, SoilDynState, SoilProperties

__all__ = [
    "INTEGR_READS",
    "INTEGR_WRITES",
    "SOM_RATE_READS",
    "SOM_RATE_WRITES",
    "soildyn_integr",
    "soildyn_som_rate",
]

#: the state paths ``soil_dyn.som_rate`` reads (the pending values too: with the block off they are
#: kept)
SOM_RATE_READS: tuple[str, ...] = (
    "som_mass.somlit", "somlit_init", "som_pct_init", "bd_calc_init",
    "bd_som", "dlayr_som", "dul_som", "ll_som",
)  # fmt: skip
#: the state paths ``soil_dyn.som_rate`` writes
SOM_RATE_WRITES: tuple[str, ...] = ("bd_som", "dlayr_som", "dul_som", "ll_som")
#: the state paths ``soil_dyn.integr`` reads
INTEGR_READS: tuple[str, ...] = (
    "bd_som", "dlayr_som", "dul_som", "ll_som", "bd", "dlayr", "sat", "som_flux.somlitc",
)  # fmt: skip
#: the state paths ``soil_dyn.integr`` writes
INTEGR_WRITES: tuple[str, ...] = ("bd", "dlayr", "sat", "soil_prop")

_REF_BUILD = (
    "dscsm048 v4.8.6.0 (gfortran -O3, no fused multiply-add; instrumented builds that dump the SOILDYN "
    "entry and exit values of every call, the SAVEd locals of the organic-matter block included; their "
    "printed outputs equal those of the plain build)"
)
_NO_TILLAGE = (
    "tillage is not ported: TillEvent (SOILDYN.for:1163-1185) and the tilled branch of INTEGR "
    "(:1215-1353: tilled BD, DLAYR, SAT, SWCN, CN, texture mixing, the settling by rain)",
    "the native readers refuse a tillage level, so none of the admitted runs tills; none of the 72 "
    "maize and 57 nitrogen reference runs tills",
    "io/dssat native readers (tillage refusal)",
)
_WATER_ON = (
    "water off (ISWWAT = N) is not modelled: the reference returns at once from RATE and INTEGR "
    "(SOILDYN.for:1022, 1194) and keeps SOILPROP at its season start, the port would update it",
    "the native readers refuse WATER other than Y, so no run reaches these processes with water off",
    "io/dssat/native_management.py (WATER != Y refusal)",
)


def _pending(state: SoilDynState) -> SomPending:
    """The pending values of ``state`` as the tuple :func:`~.kernels.soil_update` takes (no
    diagnostics: ``changed`` and ``limited`` are False)."""
    no = jnp.zeros(jnp.shape(state.bd_som), bool)
    return SomPending(state.bd_som, state.dlayr_som, state.dul_som, state.ll_som, no, no)


@process(
    reads=SOM_RATE_READS,
    writes=SOM_RATE_WRITES,
    source="DSSAT-CSM v4.8.6.0 Soil/SoilUtilities/SOILDYN.for RATE, organic-matter block (BSD-3)",
    fortran_name="SOILDYN",
    key="soil_dyn/som_rate@dssat-4.8.6.0:faithful",
    provenance="translated_bsd3",
    grid="dssat_layers",
    ref_build=_REF_BUILD,
    sources=(
        ("dSOM and its threshold, the reset to the baseline", "Soil/SoilUtilities/SOILDYN.for:1073-1083"),
        (
            "layer thickness from the organic matter gained (Adams 1973)",
            "Soil/SoilUtilities/SOILDYN.for:1086-1101",
        ),
        (
            "SOM_PCT on yesterday's BD_SOM, BD_calc, BD_SOM and its four limits",
            "Soil/SoilUtilities/SOILDYN.for:1103-1122",
        ),
        (
            "dOC, DUL_SOM (coarse / fine, Gupta and Larson 1979), LL_SOM",
            "Soil/SoilUtilities/SOILDYN.for:1132-1155",
        ),
        ("the block runs for MEINF in R, S, M", "Soil/SoilUtilities/SOILDYN.for:1056"),
        (
            "SOILDYN first in SOIL, before the organic matter module (SomLit of the day before)",
            "Soil/SOIL.for:126-160",
        ),
    ),
    deviates=(
        _NO_TILLAGE,
        _WATER_ON,
        (
            "DS_SOM (SOILDYN.for:1126-1130) is not formed",
            "only the tillage branch reads it (:1166), and tillage is not ported",
            "SOILDYN.for:1166",
        ),
    ),
)
def soildyn_som_rate(state: SoilDynState, params: SoilDynParams, forcing_t: Any) -> SoilDynState:
    """``SOILDYN`` RATE, the organic-matter block: the pending ``BD_SOM``, ``DLAYR_SOM``,
    ``DUL_SOM``, ``LL_SOM`` from ``SomLit`` of the day before (PS2), ``SomLit_init``,
    ``SOM_PCT_init``, ``BD_calc_init``, yesterday's ``BD_SOM`` and the baseline; kept unchanged with
    the block off (``MEINF`` not in ``R``, ``S``, ``M``). Reads no forcing.

    Source: DSSAT-CSM v4.8.6.0 Soil/SoilUtilities/SOILDYN.for:1056-1160 (BSD-3).
    """
    p = som_rate_pending(
        params.som_on, _pending(state),
        somlit=state.som_mass.somlit, somlit_init=state.somlit_init, bd_som=state.bd_som,
        som_pct_init=state.som_pct_init, bd_calc_init=state.bd_calc_init, bd_init=params.bd_init,
        dlayr_init=params.dlayr_init, dul_init=params.dul_init, ll_init=params.ll_init,
        coarse=params.coarse, c=params.coef(),
    )  # fmt: skip
    a = lambda x, like: jnp.asarray(x, jnp.result_type(like))  # noqa: E731
    return state.replace(
        bd_som=a(p.bd_som, state.bd_som),
        dlayr_som=a(p.dlayr_som, state.dlayr_som),
        dul_som=a(p.dul_som, state.dul_som),
        ll_som=a(p.ll_som, state.ll_som),
    )


@process(
    reads=INTEGR_READS,
    writes=INTEGR_WRITES,
    source="DSSAT-CSM v4.8.6.0 Soil/SoilUtilities/SOILDYN.for INTEGR without tillage (BSD-3)",
    fortran_name="SOILDYN",
    key="soil_dyn/integr@dssat-4.8.6.0:faithful",
    provenance="translated_bsd3",
    grid="dssat_layers",
    ref_build=_REF_BUILD,
    sources=(
        ("OC from SomLitC on the BD, DLAYR of before the update", "Soil/SoilUtilities/SOILDYN.for:1200-1203"),
        (
            "BD, DLAYR, DUL, LL from the pending values (no tillage)",
            "Soil/SoilUtilities/SOILDYN.for:1355-1361",
        ),
        ("KG2PPM, the running sum DS, POROS", "Soil/SoilUtilities/SOILDYN.for:1365-1380"),
        ("the protections SAT = DUL + 0.01, LL = DUL - 0.01", "Soil/SoilUtilities/SOILDYN.for:1382-1396"),
        ("the record SOILPROP", "Soil/SoilUtilities/SOILDYN.for:1399-1411"),
    ),
    deviates=(
        _NO_TILLAGE,
        _WATER_ON,
        (
            "the warnings of the two protections (SOILDYN.for:1385-1388, 1392-1395) are not written",
            "messages only; the values are those of the reference",
            "SOILDYN.for:1383-1396",
        ),
        (
            "TOTAW (SOILDYN.for:1378) is not formed",
            "read only by the daily output SoilDyn.OUT",
            "SOILDYN.for:1378, 1833-1842",
        ),
    ),
    gradient_conventions=(
        GradientConvention(
            "agrijax.processes.soil_dyn.kernels.soil_update",
            "real4_store",
            "the record stored in the REAL arrays of SOILPROP (SOILDYN.for:1399-1409, ModuleDefs.for; "
            "SoilDynParams.real4); ste / exact: the convert pair's derivative (identity, tangent rounded "
            "to binary32); under agrijax.core.grad.unrounded the identity",
            "a relative change of at most 2**-24: the derivative of the store is kept as the cast's",
            "core/grad.py real4_store docstring; tests/unit/test_soil_dyn_kernels.py",
        ),
    ),
)
def soildyn_integr(state: SoilDynState, params: SoilDynParams, forcing_t: Any) -> SoilDynState:
    """``SOILDYN`` INTEGR without tillage: ``OC`` from ``SomLitC`` of the day before (PN5) on the
    routine's ``BD``, ``DLAYR`` of the last INTEGR, then ``BD``, ``DLAYR``, ``DUL``, ``LL`` from the
    pending values, ``KG2PPM``, ``DS``, ``POROS``, the two protections; the record written to PS1 and
    the routine's own ``BD``, ``DLAYR``, ``SAT``. ``SWCN``, ``CN`` and ``SWCON`` are the baseline (only
    tillage changes them). Reads no forcing.

    Source: DSSAT-CSM v4.8.6.0 Soil/SoilUtilities/SOILDYN.for:1193-1409 (BSD-3).
    """
    act = jnp.asarray(params.dlayr_init) > 0.0
    u = soil_update(
        pending=_pending(state), bd=state.bd, dlayr=state.dlayr, sat=state.sat,
        somlitc=jnp.asarray(state.som_flux.somlitc)[..., 1:], active=act, c=params.coef(),
        real4=params.real4,
    )  # fmt: skip
    dt = jnp.result_type(state.bd)
    a = lambda x: jnp.asarray(x, dt)  # noqa: E731
    out = SoilProperties(
        dlayr=a(u.dlayr), ds=a(u.ds), ll=a(u.ll), dul=a(u.dul), sat=a(u.sat),
        swcn=a(jnp.where(act, jnp.asarray(params.swcn_init), 0.0)), bd=a(u.bd), kg2ppm=a(u.kg2ppm),
        oc=a(u.oc), poros=a(u.poros), cn=a(params.cn_init), swcon=a(params.swcon),
    )  # fmt: skip
    return state.replace(bd=out.bd, dlayr=out.dlayr, sat=out.sat, soil_prop=out)
