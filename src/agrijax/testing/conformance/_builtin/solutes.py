"""Conformance cases of the inorganic soil nitrogen of a DSSAT day: ``SoilNi``
(``processes/solutes``): ``solutes/soilni_init``, ``solutes/soilni_rate``, ``solutes/soilni_integr``
``@dssat-4.8.6.0:faithful``.

Synthetic soil on six DSSAT layers and two padded layers (``dlayr = 0``), initialised by the
season initialisation; spring days with rain, drainage, a urea and nitrate application on the
first day and today's mineralisation and immobilisation of the organic-matter record (PN5), the
uptake of yesterday (P22), the soil water (P7), soil temperature (PC3), canopy (P6) and albedo
(PD2) records. Variants: ``nominal`` (the application left on the surface: the
oxidation layer runs, ``UNINCO``); ``wet`` (above ``DUL``, warm: denitrification after its 5-day
lag, the lag counters seeded; on the surface too); ``dry`` (no urea, below ``DUL``, cold,
incorporated).
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np

from agrijax.iface.crop import CanopyRecord
from agrijax.iface.nitrogen import SoilNAdditions, SoilNInitial, SomNFlux
from agrijax.iface.soil import NodeNUptake
from agrijax.iface.surface import DssatSoilTemperature, SoilAlbedo
from agrijax.processes.solutes import integrate as _integrate  # noqa: F401  (registers the entry)
from agrijax.processes.solutes import model as _model  # noqa: F401  (registers the entry)
from agrijax.processes.solutes.coefficients import SOILNI_COEFFICIENTS
from agrijax.processes.solutes.init import solutes_initial
from agrijax.processes.solutes.state import SolutesForcing, SolutesParams

from ..case import Balance, ConformanceCase, GradSpec

N_DAYS = 3
DLAYR = np.array([5.0, 10.0, 15.0, 15.0, 30.0, 30.0, 0.0, 0.0])
NL = DLAYR.size
ACT = DLAYR > 0

#: the DSSAT-layer records of the nitrogen day are outside the post-M3 slot contracts
NO_SLOT_CONTRACT = (
    "the post-M3 slot contract of nitrogen is the node-grid soil_om.day (P19 out, P22 in, "
    "RZWQM2 nodes); SoilNi is the DSSAT day's inorganic nitrogen on the DSSAT layers, with SoilOrg "
    "and SoilNi two routines with an ordered exchange (PN5): its ports come with the nitrogen day's "
    "contract table"
)
_PORTS = {
    "sw": "soil_water.theta",
    "soil_temp": "iface.soil_temp_dssat",
    "canopy": "iface.canopy.{slot}",
    "albedo": "iface.soil_albedo",
    "som_flux": "iface.som_n_flux",
    "uptake": "iface.root_n_uptake.{slot}",
    "soil_n": "iface.soil_n",
    "soil_n_conc": "iface.soil_n_conc",
}
_UNITS = (
    "the nitrogen day's records PN5 (iface.som_n_flux) and PN7 (iface.soil_n_conc) and the DSSAT soil "
    "temperature PC3 (iface.soil_temp_dssat) are not ports of the coupling contract yet (the nitrogen "
    "day's contract table adds them); every field's unit is checked"
)
_RATE_FORCING = (
    "drn",
    "upflow",
    "rain",
    "snow",
    "bd",
    "dlayr",
    "ll",
    "dul",
    "sat",
    "additions",
    "yrdoy",
    "es",
    "srad",
    "tmax",
    "tmin",
)
#: the canopy's leaf area index of each variant (P6, yesterday's XHLAI of the oxidation layer)
_LAI = {"nominal": 0.4, "wet": 2.0, "dry": 0.0}
#: the first simulated day (YYYYDDD)
YRSIM = 2026100
#: days from the fertiliser day to LFD10 (S/Inorganic_N/SOILNI.for:390)
LFD_DAYS = 10


def _soil(rng: np.random.Generator) -> dict[str, np.ndarray]:
    bd = np.where(ACT, rng.uniform(1.25, 1.55, NL), 0.0)
    ll = np.where(ACT, rng.uniform(0.06, 0.12, NL), 0.0)
    dul = np.where(ACT, ll + rng.uniform(0.12, 0.2, NL), 0.0)
    sat = np.where(ACT, dul + rng.uniform(0.08, 0.15, NL), 0.0)
    kg2ppm = np.where(ACT, 10.0 / np.where(ACT, bd * DLAYR, 1.0), 0.0)
    return dict(bd=bd, ll=ll, dul=dul, sat=sat, kg2ppm=kg2ppm)


def make(rng: np.random.Generator, dtype: Any, variant: str) -> tuple[Any, Any, Any]:
    """Soil, the initialised state with PN5/P22 filled, and ``N_DAYS`` days of forcing."""
    a = lambda x: jnp.asarray(np.asarray(x, dtype=float), dtype)  # noqa: E731
    soil = _soil(rng)
    L = lambda x: np.where(ACT, x, 0.0)  # noqa: E731
    initial = SoilNInitial(
        no3_init=a(L(rng.uniform(2.0, 12.0, NL))), nh4_init=a(L(rng.uniform(0.5, 4.0, NL))),
        ph=a(L(rng.uniform(5.5, 7.5, NL))), cec=a(L(rng.uniform(5.0, 20.0, NL))),
        adcoef=a(L(rng.uniform(0.0, 0.3, NL))), oc=a(L(rng.uniform(0.3, 2.5, NL))),
    )  # fmt: skip
    params = SolutesParams(initial=initial, coefficients=SOILNI_COEFFICIENTS.as_arrays(dtype))
    state = solutes_initial(params, a(DLAYR), bd=a(soil["bd"]), dtype=dtype)
    som = SomNFlux(
        mnr=a(np.r_[0.02, L(rng.uniform(0.0, 0.1, NL))]), imm=a(np.r_[0.01, L(rng.uniform(0.0, 0.05, NL))]),
        ssomc=a(np.r_[100.0, L(rng.uniform(5e3, 3e4, NL))]),
        litc=a(np.r_[50.0, L(rng.uniform(0.0, 800.0, NL))]),
        somlitc=a(np.r_[150.0, L(rng.uniform(5e3, 3e4, NL))]),
    )  # fmt: skip
    state = state.replace(
        som_flux=som,
        uptake=NodeNUptake(
            no3=a(L(rng.uniform(0.0, 0.05, NL))[None]), nh4=a(L(rng.uniform(0.0, 0.02, NL))[None])
        ),
    )
    wet, dry = variant == "wet", variant == "dry"
    if wet:
        state = state.replace(dlag=jnp.where(jnp.asarray(ACT), 4, 0).astype(jnp.int32))
    frac = rng.uniform(1.05, 1.3, (N_DAYS, NL)) if wet else rng.uniform(0.5, 0.95, (N_DAYS, NL))
    sw = np.where(ACT, soil["dul"] * frac, 0.0)
    sw = np.where(ACT, np.minimum(sw, soil["sat"] - 0.01), 0.0)
    st = np.where(
        ACT, (rng.uniform(2.0, 6.0, (N_DAYS, NL)) if dry else rng.uniform(14.0, 26.0, (N_DAYS, NL))), 0.0
    )
    first = (np.arange(N_DAYS) == 0)[:, None]
    top = (np.arange(NL) < 2)[None, :]
    rep = lambda x: a(np.broadcast_to(x, (N_DAYS, NL)))  # noqa: E731
    # the ports of the soil and the canopy, as the first day's RATE reads them
    lai = a([_LAI[variant]])
    state = state.replace(
        sw=a(sw[0]), soil_temp=DssatSoilTemperature(st=a(st[0]), srftemp=a(st[0, 0])),
        canopy=CanopyRecord(lai=lai, tlai=lai, height=a([0.0 if dry else 80.0])),
        albedo=SoilAlbedo(msalb=a(rng.uniform(0.1, 0.2)), swalb=a(0.15)),
    )  # fmt: skip
    forcing = SolutesForcing(
        drn=a(np.where(ACT, rng.uniform(0.0, 1.5, (N_DAYS, NL)) * (not dry), 0.0)),
        upflow=a(np.where(ACT, rng.uniform(-0.2, 0.2, (N_DAYS, NL)), 0.0)),
        rain=a(np.array([0.4, 12.0, 0.0])[:N_DAYS]), snow=a(np.zeros(N_DAYS)), bd=rep(soil["bd"]),
        dlayr=rep(DLAYR), ll=rep(soil["ll"]), dul=rep(soil["dul"]), sat=rep(soil["sat"]),
        kg2ppm_integr=rep(soil["kg2ppm"]),
        additions=SoilNAdditions.none(N_DAYS, NL, YRSIM, dtype).replace(
            fert_day=jnp.asarray(np.arange(N_DAYS) == 0), add_no3=a(np.where(first & top & ACT, 8.0, 0.0)),
            add_nh4=a(np.where(first & top & ACT, 2.0, 0.0)),
            add_urea=a(np.where(first & top & ACT & (not dry), 15.0, 0.0)), iuon=jnp.full((N_DAYS,), not dry),
            add_oxu=a(np.where(np.arange(N_DAYS) == 0, 0.0 if dry else 1.5, 0.0)),
            add_oxh4=a(np.where(np.arange(N_DAYS) == 0, 0.2, 0.0)),
            add_oxn3=a(np.where(np.arange(N_DAYS) == 0, 0.8, 0.0)),
            fertype=jnp.full((N_DAYS,), 5, jnp.int32), uninco=jnp.full((N_DAYS,), not dry),
            lfd10=jnp.full((N_DAYS,), YRSIM + LFD_DAYS, jnp.int32),
        ),
        yrdoy=jnp.asarray(YRSIM + np.arange(N_DAYS), jnp.int32), es=a(rng.uniform(0.5, 3.0, N_DAYS)),
        srad=a(rng.uniform(8.0, 24.0, N_DAYS)), tmax=a(rng.uniform(22.0, 32.0, N_DAYS)),
        tmin=a(rng.uniform(8.0, 16.0, N_DAYS)),
    )  # fmt: skip
    return state, params, forcing


def _pools(s: Any, params: Any) -> Any:
    return jnp.sum(s.sno3) + jnp.sum(s.snh4) + jnp.sum(s.urea)


def _integr_in(before: Any, after: Any, params: Any, forcing_t: Any) -> Any:
    return jnp.sum(before.dltsno3 + before.dltsnh4 + before.dlturea) + after.ncheck_gain


def _none(before: Any, after: Any, params: Any, forcing_t: Any) -> Any:
    return jnp.zeros((), after.sno3.dtype)


def cases() -> list[ConformanceCase]:
    common: dict[str, Any] = dict(
        make=make, variants=("nominal", "wet", "dry"), n_days=N_DAYS, own="solutes", ports=_PORTS,
        slot_contract=None, no_slot_contract=NO_SLOT_CONTRACT, exempt_checks={"units": _UNITS},
        coefficient_sets=("coefficients",),
        # the profile sums (the day's totals added to the season totals, SOILNI.for:948-971) are
        # reductions XLA compiles separately in the replay and the coupled program: within 4 ulp
        # (measured on a CPU node: CIMMOBN differed in its last bit)
        binding_exact=False,
    )  # fmt: skip
    return [
        ConformanceCase(
            key="solutes/soilni_init@dssat-4.8.6.0:faithful",
            no_balance="the season initialisation sets the pools from the initial concentrations; no flow",
            grad=None,
            no_grad=(
                "the initialisation is a floor and a division of the initial concentrations; its derivatives "
                "are those of the rate and integration entries, checked there"
            ),
            forcing_fields=("dlayr", "bd"),
            **common,
        ),
        ConformanceCase(
            key="solutes/soilni_rate@dssat-4.8.6.0:faithful",
            no_balance=(
                "the rate entry forms the day's rates and leaves the integration to solutes.integr; the "
                "inorganic nitrogen balance of RATE + INTEGR closes every day in "
                "tests/unit/test_solutes_integrate.py"
            ),
            grad=GradSpec(),
            forcing_fields=_RATE_FORCING,
            **common,
        ),
        ConformanceCase(
            key="solutes/soilni_integr@dssat-4.8.6.0:faithful",
            balances=(Balance("inorganic nitrogen", "kg ha-1", _pools, _integr_in, _none),),
            grad=None,
            no_grad=(
                "the integration adds the day's rates and floors negative pools: no coefficient; the "
                "season's derivatives through it are checked in tests/unit/test_solutes_integrate.py"
            ),
            forcing_fields=("kg2ppm_integr",),
            **common,
        ),
    ]
