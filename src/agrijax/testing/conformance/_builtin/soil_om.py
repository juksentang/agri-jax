"""Conformance cases of the CERES soil organic matter of a DSSAT day: ``SoilOrg``
(``processes/soil_om``): ``soil_om/soilorg_init``, ``soil_om/soilorg_rate``, ``soil_om/soilorg_integr``
``@dssat-4.8.6.0:faithful``.

Synthetic soil on six DSSAT layers and two padded layers (``dlayr = 0``), initialised by the season
initialisation with an incorporated initial residue and root residue; spring days with the soil
water, the soil temperature and yesterday's mineral nitrogen in the ports, yesterday's senesced
matter of the crop (P18) and a fully incorporated residue applied on the second day. Variants:
``nominal``; ``wet`` (above ``DUL``, warm); ``dry`` (below ``DUL``, cold, no mineral nitrogen: the
immobilisation limited to nothing).
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np

from agrijax.iface.crop import CropResidueOut
from agrijax.iface.nitrogen import SoilNConc, SoilNInitial, SoilOmAdditions, SoilOmInitial
from agrijax.iface.surface import DssatSoilTemperature
from agrijax.processes.soil_om import init as _init  # noqa: F401  (registers the entry)
from agrijax.processes.soil_om import integrate as _integrate  # noqa: F401  (registers the entry)
from agrijax.processes.soil_om import model as _model  # noqa: F401  (registers the entry)
from agrijax.processes.soil_om.coefficients import SOILORG_COEFFICIENTS
from agrijax.processes.soil_om.init import soil_om_initial
from agrijax.processes.soil_om.state import SoilOmForcing, SoilOmParams

from ..case import Balance, ConformanceCase, GradSpec, Tolerance

N_DAYS = 3
DLAYR = np.array([5.0, 10.0, 15.0, 15.0, 30.0, 30.0, 0.0, 0.0])
DS = np.where(DLAYR > 0, np.cumsum(DLAYR), 0.0)
NL = DLAYR.size
ACT = DLAYR > 0

#: the DSSAT-layer records of the nitrogen day are outside the post-M3 slot contracts
NO_SLOT_CONTRACT = (
    "the post-M3 slot contract of nitrogen is the node-grid soil_om.day (P19 out, P22 in, RZWQM2 "
    "nodes); SoilOrg is the DSSAT day's organic matter on the DSSAT layers, with SoilOrg and SoilNi two "
    "routines with an ordered exchange (PN5): its ports come with the nitrogen day's contract table"
)
_PORTS = {
    "sw": "soil_water.theta",
    "soil_temp": "iface.soil_temp_dssat",
    "soil_n_conc": "iface.soil_n_conc",
    "residue": "iface.crop_residue.{slot}",
    "som_flux": "iface.som_n_flux",
}
_UNITS = (
    "the nitrogen day's records PN5 (iface.som_n_flux) and PN7 (iface.soil_n_conc) and the DSSAT soil "
    "temperature PC3 (iface.soil_temp_dssat) are not ports of the coupling contract yet (the nitrogen "
    "day's contract table adds them); every field's unit is checked"
)


def make(rng: np.random.Generator, dtype: Any, variant: str) -> tuple[Any, Any, Any]:
    """The initialised state with its ports filled, the parameters and ``N_DAYS`` days of forcing."""
    a = lambda x: jnp.asarray(np.asarray(x, dtype=float), dtype)  # noqa: E731
    L = lambda x: np.where(ACT, x, 0.0)  # noqa: E731
    wet, dry = variant == "wet", variant == "dry"
    bd = L(rng.uniform(1.25, 1.55, NL))
    initial = SoilOmInitial(
        icrt=a(rng.uniform(200.0, 600.0)), icnod=a(0.0), icres=a(rng.uniform(1000.0, 3000.0)),
        icren=a(rng.uniform(0.5, 1.2)), icrip=a(100.0), icrid=a(15.0), init_frac=a([0.2, 0.7, 0.1]),
        init_rcn=a(0.8), sen_frac=a([0.2, 0.7, 0.1]), oc=a(L(np.linspace(1.6, 0.2, NL))),
        totn=a(L(rng.uniform(0.08, 0.15, NL))), bd=a(bd), dmod=a(rng.uniform(0.5, 1.0)),
    )  # fmt: skip
    n_initial = SoilNInitial.zeros(NL, dtype).replace(
        no3_init=a(L(rng.uniform(2.0, 12.0, NL))), nh4_init=a(L(rng.uniform(0.5, 4.0, NL))),
        ph=a(L(rng.uniform(5.5, 7.5, NL))),
    )  # fmt: skip
    params = SoilOmParams(
        initial=initial, n_initial=n_initial, coefficients=SOILORG_COEFFICIENTS.as_arrays(dtype)
    )
    state = soil_om_initial(params, a(DLAYR), a(DS), dtype=dtype)
    ll = L(rng.uniform(0.06, 0.12, NL))
    dul = L(ll + rng.uniform(0.12, 0.2, NL))
    sat = L(dul + rng.uniform(0.08, 0.15, NL))
    frac = rng.uniform(1.05, 1.3, NL) if wet else rng.uniform(0.5, 0.95, NL)
    sw = L(np.minimum(dul * frac, sat - 0.01))
    st = L(rng.uniform(2.0, 6.0, NL) if dry else rng.uniform(14.0, 28.0, NL))
    kg2ppm = L(10.0 / np.where(ACT, bd * DLAYR, 1.0))
    no3 = L(np.zeros(NL) if dry else rng.uniform(1.0, 10.0, NL))
    nh4 = L(np.zeros(NL) if dry else rng.uniform(0.2, 3.0, NL))
    root = L(rng.uniform(0.0, 4.0, NL))
    state = state.replace(
        sw=a(sw), soil_temp=DssatSoilTemperature(st=a(st), srftemp=a(st[0])),
        soil_n_conc=SoilNConc(no3_ppm=a(no3), nh4_ppm=a(nh4), kg2ppm=a(kg2ppm)),
        residue=CropResidueOut(
            surface_dm=a([rng.uniform(0.0, 3.0)]), surface_n=a([0.02]), root_dm=a(root[None]),
            root_n=a(0.012 * root[None]), kind=a([0.0]),
        ),
    )  # fmt: skip
    rep = lambda x: a(np.broadcast_to(x, (N_DAYS, NL)))  # noqa: E731
    second = np.arange(N_DAYS) == 1
    res_wt = np.zeros((N_DAYS, NL + 1))
    res_wt[1, 1:3] = (500.0, 1000.0)
    adds = SoilOmAdditions.none(N_DAYS, NL, dtype).replace(
        res_day=jnp.asarray(second), res_wt=a(res_wt), res_n=a(0.01 * res_wt),
        res_frac=a(np.where(second[:, None], [0.3, 0.6, 0.1], 0.0)),
        restype=jnp.asarray(np.where(second, 1, 0), jnp.int32),
        cum_res_wt=a(np.cumsum(res_wt.sum(axis=1))), cum_res_n=a(np.cumsum(0.01 * res_wt.sum(axis=1))),
    )  # fmt: skip
    forcing = SoilOmForcing(
        dlayr=rep(DLAYR), ds=rep(DS), ll=rep(ll), dul=rep(dul), sat=rep(sat), additions=adds
    )
    return state, params, forcing


def _organic_n(s: Any, params: Any) -> Any:
    return jnp.sum(s.fon) + jnp.sum(s.ssome) + s.mulchn


def _integr_in(before: Any, after: Any, params: Any, forcing_t: Any) -> Any:
    return jnp.sum(before.dltfon) + jnp.sum(before.dlthume) + before.dltsrfn + after.ncheck_gain


def _none(before: Any, after: Any, params: Any, forcing_t: Any) -> Any:
    return jnp.zeros((), after.fon.dtype)


#: the replay binding of the rate entry against the coupled one. DLTFON (SoilOrg.for:639-640) is
#: ADDFON + (IMMOBN - FOMFRAC * FON), a cancelling difference: on the nominal inputs, layer 1,
#: 0.023 + (0.227 - 0.253) = -0.0031, with operands up to 81 times the result. On an AVX-512 CPU XLA
#: contracts the product and the difference into one fused multiply-add in one of the two programs
#: and not in the other (the two are compiled separately): one rounding of the product, at most
#: half an ulp of 0.253 (1.5e-8 in float32), is 64 ulp of the result. Measured on four CPU node
#: configurations (rorqual, AMD EPYC 9654, at its native AVX-512, with XLA_FLAGS=--xla_cpu_max_isa=AVX2
#: and with =AVX; Fir, AMD EPYC 9655, native AVX-512), every variant:
#: * float32: DLTFON differs on the two AVX-512 nodes alike, by 5.6e-9 on the nominal inputs (24 ulp of
#:   -0.0030, 1.5 ulp of the layer profile's largest value; 0.18 of the criterion) and by 4.5e-8 on the
#:   wet ones (8 ulp of -0.112, 6 ulp of the largest; 0.54 of the criterion; the check runs the nominal
#:   inputs), the dry ones and every other leaf bit for bit; with AVX2 or AVX the two bindings are equal
#:   bit for bit. The criterion: 4 ulp relative (the kit's) plus one ulp of the operands' magnitude
#:   0.25 absolute (2**-25), twice the one-rounding bound.
#: * float64: bit for bit on all four, every variant: the kit's 4-ulp relative criterion, no absolute
#:   term.
_RATE_BINDING_TOL = (Tolerance(4 * 2.0**-52, 0.0), Tolerance(4 * 2.0**-23, 2.0**-25))
_RATE_BINDING_WHY = (
    "DLTFON = ADDFON + (IMMOBN - FOMFRAC * FON) cancels (operands up to 81 times the result): one "
    "fused multiply-add contracted in one compiled program and not in the other is half an ulp of the "
    "operand, 24 ulp of the result (float32 on AVX-512, measured on two clusters; bit for bit on AVX2 "
    "and AVX, and in float64 on all of them)"
)
#: vmap(jit) against jit of the rate entry: the profile sums TOMINFOM, TOMINSOM, TNIMBSOM
#: (SoilOrg.for:641-645, 689-695) are reductions whose order XLA chooses by the vector width of the batched
#: program; measured TNIMBSOM 1 ulp in float32 on AVX2 (and AVX) CPUs, bit for bit on AVX-512.
_RATE_TRANSFORMS_EXACT = False


def cases() -> list[ConformanceCase]:
    common: dict[str, Any] = dict(
        make=make, variants=("nominal", "wet", "dry"), n_days=N_DAYS, own="soil_om", ports=_PORTS,
        slot_contract=None, no_slot_contract=NO_SLOT_CONTRACT, exempt_checks={"units": _UNITS},
        coefficient_sets=("coefficients",),
        # the profile sums (the day's totals, TOMINFOM, TNIMBSOM, the profile totals) are reductions
        # XLA compiles separately in the replay and the coupled program: within 4 ulp
        binding_exact=False,
    )  # fmt: skip
    return [
        ConformanceCase(
            key="soil_om/soilorg_init@dssat-4.8.6.0:faithful",
            no_balance="the season initialisation sets the pools from the season's inputs; no flow",
            grad=None,
            no_grad=(
                "the initialisation spreads the initial residue and forms the humus from OC and TOTN; its "
                "derivatives are those of the season's inputs, checked in tests/unit/test_soil_om_init.py"
            ),
            forcing_fields=("dlayr", "ds"),
            **common,
        ),
        ConformanceCase(
            key="soil_om/soilorg_rate@dssat-4.8.6.0:faithful",
            no_balance=(
                "the rate entry forms the day's rates and leaves the integration to soil_om.integr; the "
                "organic nitrogen ledger of RATE + INTEGR closes every day in "
                "tests/unit/test_soil_om_integrate.py"
            ),
            grad=GradSpec(),
            forcing_fields=("dlayr", "ll", "dul", "sat", "additions"),
            transforms_exact=_RATE_TRANSFORMS_EXACT,
            binding_tol=_RATE_BINDING_TOL,
            binding_why=_RATE_BINDING_WHY,
            **common,
        ),
        ConformanceCase(
            key="soil_om/soilorg_integr@dssat-4.8.6.0:faithful",
            balances=(Balance("organic nitrogen", "kg ha-1", _organic_n, _integr_in, _none),),
            grad=None,
            no_grad=(
                "the integration adds the day's rates and floors small pools: no coefficient enters its "
                "derivatives; the season's derivatives through it are checked in "
                "tests/unit/test_soil_om_integrate.py"
            ),
            **common,
        ),
    ]
