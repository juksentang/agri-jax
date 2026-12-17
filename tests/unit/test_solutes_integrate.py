"""``SoilNi`` INTEGR and the whole RATE + INTEGR day (``agrijax.processes.solutes``).

* INTEGR equals a transcription of ``S/Inorganic_N/SOILNI.for:912-971`` (pools plus rates,
  ``NCHECK_inorg``, the concentrations with the phase-``soil_integr`` ``KG2PPM``, the season totals);
  it writes P19 and PN7;
* a 60-day season of RATE + INTEGR on a synthetic soil (fertiliser with urea, mineralisation and
  immobilisation, uptake, rain pulses, drainage): the inorganic nitrogen ledger
  (:func:`agrijax.core.ledger_n.nitrogen_ledger`) closes every day under ``AGRI_JAX_CHECK=1`` (which
  also checks the declared writes of both entries) to 1e-10 kg ha-1 in float64 with the channels
  fertiliser, mineralisation, immobilisation actually met, uptake, leaching, the nitrification's
  gaseous and lost N, the denitrification, the NO of the denitrification, ``NCHECK``'s floors and,
  from the first surface application on (``UNINCO``), the oxidation layer's ammonia volatilisation
  and the nitrogen of its zero floors;
* the soil water, soil temperature, canopy and albedo of each day enter through the ports P7, PC3,
  P6 and PD2 (set before the day's RATE call), ``KG2PPM`` of the RATE call is the module's carried
  state (stored by INTEGR);
* both precisions; finite gradients of the season's leaching with respect to the initial nitrate,
  the drainage and the soil temperature (PC3), across padded layers and empty pools.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agrijax.core.ledger_n import NitrogenLedger, nitrogen_ledger
from agrijax.core.process import CHECK_ENV
from agrijax.core.state import State
from agrijax.iface.crop import CanopyRecord
from agrijax.iface.nitrogen import SoilNAdditions, SoilNInitial, SomNFlux
from agrijax.iface.soil import NodeNUptake
from agrijax.iface.surface import DssatSoilTemperature, SoilAlbedo
from agrijax.processes.solutes.init import solutes_initial
from agrijax.processes.solutes.integrate import soilni_integr
from agrijax.processes.solutes.model import soilni_rate
from agrijax.processes.solutes.state import SolutesForcing, SolutesParams, SolutesState

pytestmark = pytest.mark.allow_skip(
    reason="the float64 cases need jax_enable_x64 (skipped in the float32 tier)"
)

X64 = pytest.mark.skipif(not jax.config.jax_enable_x64, reason="float64 needs x64")
NL = 8
NLAYR = 6
DAYS = 60


def _soil(dtype):
    act = np.arange(NL) < NLAYR
    dlayr = np.where(act, [5.0, 10.0, 15.0, 15.0, 30.0, 30.0, 0, 0], 0.0)
    bd = np.where(act, [1.3, 1.35, 1.4, 1.45, 1.5, 1.5, 0, 0], 0.0)
    kg2ppm = np.where(act, 10.0 / np.where(act, bd * dlayr, 1.0), 0.0)
    a = lambda x: jnp.asarray(x, dtype)  # noqa: E731
    soil = dict(dlayr=a(dlayr), bd=a(bd), kg2ppm=a(kg2ppm), ll=a(np.where(act, 0.1, 0.0)),
                dul=a(np.where(act, 0.25, 0.0)), sat=a(np.where(act, 0.4, 0.0)))  # fmt: skip
    initial = SoilNInitial(no3_init=a(np.where(act, 6.0, 0.0)), nh4_init=a(np.where(act, 1.5, 0.0)),
                           ph=a(np.full(NL, 6.4)), cec=a(np.full(NL, 12.0)), adcoef=a(np.where(act, 0.1, 0.0)),
                           oc=a(np.where(act, 1.1, 0.0)))  # fmt: skip
    params = SolutesParams(initial=initial)
    return act, soil, params


class Ports(NamedTuple):
    """The port records each day's RATE call reads (time axis first): P7, PC3, P6, PD2."""

    sw: jax.Array
    soil_temp: DssatSoilTemperature
    canopy: CanopyRecord
    albedo: SoilAlbedo


def _forcing(dtype, seed: int = 0) -> tuple[SolutesForcing, Ports]:
    rng = np.random.default_rng(seed)
    act, soil, _ = _soil(dtype)
    t = np.arange(DAYS)
    a = lambda x: jnp.asarray(x, dtype)  # noqa: E731
    L = lambda x: jnp.asarray(np.where(act[None, :], x, 0.0), dtype)  # noqa: E731
    rain = np.where(rng.uniform(size=DAYS) < 0.2, rng.choice([0.4, 1.0, 12.0, 40.0], DAYS), 0.0)
    wet = rain > 10.0
    sw = np.where(wet[:, None], rng.uniform(0.27, 0.39, (DAYS, NL)), rng.uniform(0.12, 0.25, (DAYS, NL)))
    drn = np.where(wet[:, None], rng.uniform(0.0, 2.0, (DAYS, NL)), 0.0)
    upflow = rng.uniform(-0.2, 0.2, (DAYS, NL))
    fert = (t == 3) | (t == 30)
    add_urea = np.where(fert[:, None] & (np.arange(NL) < 2)[None, :], 25.0, 0.0)
    add_no3 = np.where(fert[:, None] & (np.arange(NL) == 0)[None, :], 10.0, 0.0)
    iuon = (t >= 3) & (t < 24) | (t >= 30) & (t < 51)
    flush = (t == 24) | (t == 51)
    yrdoy = 2026100 + t
    lfd10 = np.where(t >= 30, 2026140, np.where(t >= 3, 2026113, 2026100))
    rep = lambda x: jnp.broadcast_to(x, (DAYS, NL))  # noqa: E731
    lai = a(np.clip((t - 15) / 10.0, 0.0, 3.0))[:, None]
    zt = a(np.zeros(DAYS))
    ports = Ports(
        sw=L(sw), soil_temp=DssatSoilTemperature(st=L(10.0 + 12.0 * np.sin(t / 20.0)[:, None] + 0.0 * sw), srftemp=zt),
        canopy=CanopyRecord(lai=lai, tlai=lai, height=a(np.zeros((DAYS, 1)))),
        albedo=SoilAlbedo(msalb=a(np.full(DAYS, 0.13)), swalb=a(np.full(DAYS, 0.13))),
    )  # fmt: skip
    forcing = SolutesForcing(
        drn=L(drn), upflow=L(upflow),
        rain=a(rain), snow=a(np.zeros(DAYS)), bd=rep(soil["bd"]), dlayr=rep(soil["dlayr"]), ll=rep(soil["ll"]),
        dul=rep(soil["dul"]), sat=rep(soil["sat"]), kg2ppm_integr=rep(soil["kg2ppm"]),
        additions=SoilNAdditions.none(DAYS, NL, 2026100, dtype).replace(
            fert_day=jnp.asarray(fert), add_no3=L(add_no3), add_urea=L(add_urea), iuon=jnp.asarray(iuon),
            urea_flush=jnp.asarray(flush), add_oxu=a(np.where(fert, 2.5, 0.0)), add_oxn3=a(np.where(fert, 1.0, 0.0)),
            fertype=jnp.full((DAYS,), 5, jnp.int32), uninco=jnp.asarray(t >= 3), lfd10=jnp.asarray(lfd10, jnp.int32),
        ),
        yrdoy=jnp.asarray(yrdoy, jnp.int32), es=a(rng.uniform(0.2, 4.0, DAYS)), srad=a(rng.uniform(5.0, 26.0, DAYS)),
        tmax=a(24.0 + 6.0 * np.sin(t / 9.0)), tmin=a(11.0 + 4.0 * np.sin(t / 9.0)),
    )  # fmt: skip
    return forcing, ports


class Day(State):
    s: SolutesState
    ledger: dict[str, NitrogenLedger]


def _inorganic(s: SolutesState) -> jax.Array:
    return jnp.sum(s.sno3) + jnp.sum(s.snh4) + jnp.sum(s.urea)


def _dust(s: SolutesState) -> jax.Array:
    """Nitrified N of the layers at or below 1e-6 kg ha-1: taken from the ammonium and given to
    nothing (SOILNI.for:719-728, the reference loses it; negative where yesterday's uptake left the
    ammonium below zero, then the reference gains it)."""
    return jnp.sum(jnp.where(s.nitrif <= 1e-6, s.nitrif, 0.0))


#: the inorganic N ledger of one RATE + INTEGR day, read after INTEGR (the day's rates are kept)
LEDGER = nitrogen_ledger(
    pools={"inorganic": lambda st, p, f: _inorganic(st.s)},
    inflows={
        "fertiliser": lambda st, p, f: jnp.where(
            f.additions.fert_day,
            jnp.sum(f.additions.add_no3 + f.additions.add_nh4 + f.additions.add_urea),
            0.0,
        ),
        "mineralisation_met": lambda st, p, f: (
            jnp.sum(st.s.som_flux.mnr) - jnp.sum(st.s.som_flux.imm) - st.s.nnom_residual
        ),
        "ncheck": "s.ncheck_gain",
        "oxidation_layer_floors": "s.ox_gain",
    },
    outflows={
        "uptake": lambda st, p, f: jnp.sum(st.s.uptake.no3) + jnp.sum(st.s.uptake.nh4),
        "leaching": "s.tleachd",
        "denitrification": lambda st, p, f: jnp.sum(st.s.denitrif),
        "no": "s.tnofluxd",
        "n2o_nitrification": lambda st, p, f: jnp.sum(st.s.n2o_nitrif),
        "nitrification_lost": lambda st, p, f: _dust(st.s),
        "ammonia": "s.amloss",
    },
    reads=("s",),
    at="ledger.n",
)


def _season(dtype):
    act, soil, params = _soil(dtype)
    forcing, ports = _forcing(dtype)
    s0 = solutes_initial(params, soil["dlayr"], bd=soil["bd"], dtype=dtype)
    rng = np.random.default_rng(2)
    mnr = jnp.asarray(rng.uniform(0, 0.08, (DAYS, NL + 1)) * np.r_[True, act][None, :], dtype)
    imm = jnp.asarray(rng.uniform(0, 0.4, (DAYS, NL + 1)) * np.r_[True, act][None, :], dtype)
    upt = jnp.asarray(np.where(act, 0.05, 0.0)[None, :] * (np.arange(DAYS) > 20)[:, None], dtype)
    return params, forcing, ports, s0, mnr, imm, upt


def _run(params, forcing, ports, s0, mnr, imm, upt):
    led0 = NitrogenLedger.init(
        {"inorganic": _inorganic(s0)},
        inflows=["fertiliser", "mineralisation_met", "ncheck", "oxidation_layer_floors"],
        outflows=[
            "uptake",
            "leaching",
            "denitrification",
            "no",
            "n2o_nitrification",
            "nitrification_lost",
            "ammonia",
        ],
    )

    def body(day: Day, x):
        f, p, m, i, u = x
        som = SomNFlux(mnr=m, imm=i, ssomc=jnp.full_like(m, 2e4), litc=jnp.full_like(m, 300.0),
                       somlitc=jnp.full_like(m, 2.03e4))  # fmt: skip
        s = day.s.replace(som_flux=som, uptake=NodeNUptake(no3=u[None] * 0.6, nh4=u[None] * 0.4), sw=p.sw,
                          soil_temp=p.soil_temp, canopy=p.canopy, albedo=p.albedo)  # fmt: skip
        s = soilni_integr(soilni_rate(s, params, f), params, f)
        day = LEDGER.fn(day.replace(s=s), params, f)
        return day, jnp.sum(s.sno3)

    return jax.lax.scan(body, Day(s=s0, ledger={"n": led0}), (forcing, ports, mnr, imm, upt))


def test_integr_equals_the_transcription() -> None:
    act, soil, params = _soil(jnp.float32)
    s = solutes_initial(params, soil["dlayr"], bd=soil["bd"], dtype=jnp.float32)
    rng = np.random.default_rng(1)
    d3 = jnp.asarray(np.where(act, rng.uniform(-1, 1, NL), 0.0), jnp.float32)
    s = s.replace(dltsno3=d3 - 30.0 * jnp.asarray(np.arange(NL) == 2, jnp.float32), dltsnh4=d3,
                  tnitrify=jnp.asarray(0.3, jnp.float32))  # fmt: skip
    day = jax.tree_util.tree_map(lambda x: x[0], _forcing(jnp.float32)[0])
    out = soilni_integr.fn(s, params, day)
    sno3 = np.maximum(np.asarray(s.sno3) + np.asarray(s.dltsno3), 0.0)
    np.testing.assert_allclose(np.asarray(out.sno3), sno3, rtol=1e-6)
    np.testing.assert_allclose(
        np.asarray(out.soil_n_conc.no3_ppm), sno3 * np.asarray(soil["kg2ppm"]), rtol=1e-6
    )
    np.testing.assert_array_equal(np.asarray(out.soil_n.no3), np.asarray(out.sno3))
    # the carried KG2PPM of tomorrow's RATE is today's phase-soil_integr value, the one of PN7
    np.testing.assert_array_equal(np.asarray(out.kg2ppm), np.asarray(day.kg2ppm_integr))
    np.testing.assert_array_equal(np.asarray(out.soil_n_conc.kg2ppm), np.asarray(day.kg2ppm_integr))
    assert float(out.ncheck_gain) > 0.0
    assert float(out.cnitrify) == pytest.approx(0.3)


@pytest.mark.parametrize("dtype", [jnp.float32, pytest.param(jnp.float64, marks=X64)])
def test_season_closes_and_writes(dtype, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(CHECK_ENV, "1")  # the ledger closes every day; the entries check their writes
    params, forcing, ports, s0, mnr, imm, upt = _season(dtype)
    day, sno3 = _run(params, forcing, ports, s0, mnr, imm, upt)
    s, led = day.s, day.ledger["n"]
    assert s.sno3.dtype == dtype and bool(jnp.all(jnp.isfinite(sno3)))
    assert float(s.cleach) > 0.0 and float(s.cnox) >= 0.0
    assert float(s.cumsumfert) == pytest.approx(2 * 60.0)
    assert float(jnp.sum(s.urea)) == 0.0  # flushed on the IUOF days
    assert np.all(np.asarray(s.sno3)[NLAYR:] == 0.0)
    if dtype == jnp.float64:
        assert float(led.max_abs_residual) <= 1e-10
    assert float(jnp.max(led.outflow["uptake"].total)) > 0.0
    assert float(s.totaml) > 0.0 and float(jnp.max(led.outflow["ammonia"].total)) > 0.0


@pytest.mark.parametrize("dtype", [jnp.float32, pytest.param(jnp.float64, marks=X64)])
def test_finite_gradients(dtype) -> None:
    params, forcing, ports, s0, mnr, imm, upt = _season(dtype)

    def loss(no3_scale, drn_scale, st_shift):
        s = s0.replace(sno3=s0.sno3 * no3_scale)
        f = forcing.replace(drn=forcing.drn * drn_scale)
        p = ports._replace(soil_temp=ports.soil_temp.replace(st=ports.soil_temp.st + st_shift))
        day, _ = _run(params, f, p, s, mnr, imm, upt)
        return day.s.cleach + jnp.sum(day.s.sno3) + day.s.cnox

    one = jnp.asarray(1.0, dtype)
    g = jax.grad(loss, argnums=(0, 1, 2))(one, one, jnp.asarray(0.0, dtype))
    for x in g:
        assert x.dtype == dtype and bool(jnp.isfinite(x))
