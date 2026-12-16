"""Conformance case of the soil-heat slot of a DSSAT day: ``STEMP``
``soil_heat/stemp@dssat-4.8.6.0:faithful`` (``processes/soil_heat``).

Synthetic soil on five DSSAT layers and one padded layer (``dlayr = 0``), mid-season spring days
at a northern site: the default method ``METMP = D`` with water simulated (nominal), the ``METMP =
R`` albedo equation (``ritchie``) and water off (``dry``: the ``DUL`` profile's ``PESW``). The
initial state is the reference's season initialisation (``stemp_initial``: eight ``SOILT`` calls on
the simulation start day, the day before the first simulated day).
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np

from agrijax.iface.surface import DssatSoilTemperature, SoilAlbedo
from agrijax.processes.soil_heat import (
    STEMP_COEFFICIENTS,
    SoilTempParams,
    SoilTempState,
    SoilTempWeather,
    stemp_initial,
)

from ..case import ConformanceCase, Tolerance

N_DAYS = 3
DLAYR = np.array([5.0, 10.0, 15.0, 30.0, 30.0, 0.0])
DS = np.cumsum(DLAYR)

#: the port of the DSSAT layer temperatures, outside the RZWQM2 contract (P14 is on the soil nodes)
NO_SLOT_CONTRACT = (
    "the RZWQM2 soil_heat slot contract is HEATFX on the soil nodes (P14 SoilTemperature, read by the "
    "nutrient modules after the water day); STEMP is the DSSAT day's module, run first in SPAM RATE "
    "on the DSSAT layers and read by the crop the same day: its port iface.soil_temp_dssat comes with "
    "the nitrogen day's contract table"
)


def make(rng: np.random.Generator, dtype: Any, variant: str) -> tuple[Any, Any, Any]:
    """Soil, weather and the initialised state for ``variant`` (nominal, ritchie, dry)."""
    a = lambda x: jnp.asarray(np.asarray(x, dtype=float), dtype)  # noqa: E731
    nl = DLAYR.shape[0]
    real = DLAYR > 0
    ll = np.where(real, rng.uniform(0.06, 0.12, nl), 0.0)
    dul = np.where(real, ll + rng.uniform(0.12, 0.2, nl), 0.0)
    bd = np.where(real, rng.uniform(1.25, 1.55, nl), 0.0)
    sw = np.where(real, ll + rng.uniform(0.3, 0.9, nl) * (dul - ll), 0.0)
    params = SoilTempParams(
        ds=a(DS), dlayr=a(DLAYR), bd=a(bd), ll=a(ll), dul=a(dul), xlat=a(42.0), tav=a(10.5),
        tamp=a(23.0), water=variant != "dry", method="R" if variant == "ritchie" else "D",
        coefficients=STEMP_COEFFICIENTS.as_arrays(dtype),
    )  # fmt: skip
    tmax = rng.uniform(22.0, 30.0, N_DAYS)
    weather = SoilTempWeather(
        doy=a(120 + np.arange(N_DAYS)),
        srad=a(rng.uniform(14.0, 24.0, N_DAYS)),
        tmax=a(tmax),
        tavg=a(tmax - rng.uniform(6.0, 9.0, N_DAYS)),
    )
    msalb = a(0.17)
    # the simulation start day (YRSIM), the day before the first simulated day
    day0 = SoilTempWeather(
        doy=a(119), srad=a(rng.uniform(14.0, 24.0)), tmax=a(tmax[0] - 1.0), tavg=a(tmax[0] - 8.0)
    )
    own, rec = stemp_initial(params, a(sw), msalb, day0)
    state = SoilTempState(
        tma=own.tma,
        atot=own.atot,
        tdl=own.tdl,
        dsmid=own.dsmid,
        cumdpt=own.cumdpt,
        sw=a(sw),
        albedo=SoilAlbedo(msalb=msalb, swalb=msalb),
        soil_temp=DssatSoilTemperature(st=rec.st, srftemp=rec.srftemp),
    )
    return state, params, weather


def cases() -> list[ConformanceCase]:
    return [
        ConformanceCase(
            key="soil_heat/stemp@dssat-4.8.6.0:faithful",
            make=make,
            variants=("nominal", "ritchie", "dry"),
            n_days=N_DAYS,
            own="soil_heat",
            ports={
                "sw": "soil_water.theta",
                "albedo": "iface.soil_albedo",
                "soil_temp": "iface.soil_temp_dssat",
            },
            slot_contract=None,
            no_slot_contract=NO_SLOT_CONTRACT,
            exempt_checks={
                "units": "port soil_temp -> iface.soil_temp_dssat is not a port of the coupling contract yet "
                "(the nitrogen day's contract table adds it); every field's unit is checked",
            },
            no_balance=(
                "a temperature profile from the weather and the soil, no stock: the 5-day buffer and its "
                "sum are carried, not conserved"
            ),
            grad=None,
            no_grad=(
                "ST and TMA are rounded to 3 and 4 decimals (NINT, STEMP.for:320, 357), so finite "
                "differences see a staircase; finite gradients in both precisions and their agreement "
                "with central differences without the rounding are in tests/unit/test_stemp.py"
            ),
            # one rounding step of ST (1e-3 degC) between float32 and float64 at a rounding boundary
            f32=Tolerance(1e-4, 1.1e-3),
            coefficient_sets=("coefficients",),
            forcing_fields=("doy", "srad", "tmax", "tavg"),
        ),
    ]
