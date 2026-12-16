"""``SoilOrg`` INTEGR (``agrijax.processes.soil_om.integrate``) and the organic nitrogen balance of
``SoilNoPoBal``, data-free.

* the integration: pools plus the day's rates, ``SomLit = SSOMC / 0.526 + FOM``, ``LITC = 0.4 FOM``,
  ``SomLitC = SSOMC + LITC`` (formed before ``NCHECK_organic``), the surface layer 0 of PN5 from the
  mulch, the profile totals after the floors;
* the organic nitrogen ledger closes on a synthetic transfer chain (40 days of RATE + INTEGR with
  senesced matter and an applied residue, f64): the change of the humus, litter and mulch nitrogen
  equals the senesced and applied nitrogen plus the immobilisation minus the mineralisation plus what
  the floors add, to 1e-10 kg ha-1, and the season terms of ``SoilNoBal.OUT`` balance;
* finite gradients through a few days (the pools at zero included); both precisions.
"""

from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agrijax.iface.nitrogen import SoilNConc, SoilNInitial, SoilOmAdditions, SoilOmInitial
from agrijax.processes.soil_om.balance import organic_n_balance
from agrijax.processes.soil_om.init import soil_om_initial
from agrijax.processes.soil_om.integrate import soilorg_integr
from agrijax.processes.soil_om.model import soilorg_rate
from agrijax.processes.soil_om.state import SoilOmParams

NL = 8
DLAYR = np.array([5.0, 10.0, 15.0, 15.0, 30.0, 30.0, 0.0, 0.0])
DS = np.where(DLAYR > 0, np.cumsum(DLAYR), 0.0)
ACT = DLAYR > 0
N_DAYS = 40


def _setup(dt):
    a = lambda x: jnp.asarray(np.asarray(x, float), dt)  # noqa: E731
    L = lambda x: a(np.where(ACT, x, 0.0))  # noqa: E731
    init = SoilOmInitial(
        icrt=a(300.0), icnod=a(0.0), icres=a(2500.0), icren=a(0.6), icrip=a(100.0), icrid=a(15.0),
        init_frac=a([0.2, 0.7, 0.1]), init_rcn=a(0.8), sen_frac=a([0.2, 0.7, 0.1]),
        oc=L(np.linspace(1.5, 0.1, NL)), totn=L(np.full(NL, 0.12)), bd=L(np.full(NL, 1.4)), dmod=a(0.8),
    )  # fmt: skip
    nin = SoilNInitial.zeros(NL, dt).replace(
        no3_init=L(np.full(NL, 6.0)), nh4_init=L(np.full(NL, 1.0)), ph=L(np.full(NL, 6.5))
    )
    params = SoilOmParams(initial=init, n_initial=nin)
    state = soil_om_initial(params, DLAYR, DS, dtype=dt)
    rng = np.random.default_rng(3)
    kg2ppm = np.where(ACT, 10.0 / np.where(ACT, 1.4 * DLAYR, 1.0), 0.0)
    soil = dict(ll=L(np.full(NL, 0.1)), dul=L(np.full(NL, 0.25)), sat=L(np.full(NL, 0.4)), dlayr=a(DLAYR))
    days = []
    for t in range(N_DAYS):
        res = t == 10
        res_wt = np.r_[0.0, np.where(np.arange(NL) < 2, 400.0, 0.0)] if res else np.zeros(NL + 1)
        days.append(
            dict(
                sw=L(rng.uniform(0.12, 0.38, NL)), st=L(rng.uniform(2.0, 30.0, NL)),
                no3=a(np.where(ACT, rng.uniform(0.0, 3.0, NL), 0.0) * (t % 7 != 3)), kg2ppm=a(kg2ppm),
                sen_wt=a(np.r_[0.0, np.where(ACT, rng.uniform(0.0, 4.0, NL), 0.0)] * (t > 20)),
                sen_n=a(np.r_[0.0, np.where(ACT, rng.uniform(0.0, 0.05, NL), 0.0)] * (t > 20)),
                add=SoilOmAdditions(
                    res_day=jnp.asarray(res), res_wt=a(res_wt), res_n=a(res_wt * 0.01),
                    res_frac=a([0.3, 0.5, 0.2]), restype=jnp.asarray(int(res), jnp.int32),
                    cum_res_wt=a(800.0 if t >= 10 else 0.0), cum_res_n=a(8.0 if t >= 10 else 0.0),
                ),
            )
        )  # fmt: skip
    return params, state, soil, days


def _day(state, params, soil, d, *, wrapped: bool = True):
    rate = soilorg_rate if wrapped else soilorg_rate.fn
    integr = soilorg_integr if wrapped else soilorg_integr.fn
    s = state.replace(
        sw=d["sw"], soil_temp=state.soil_temp.replace(st=d["st"]),
        soil_n_conc=SoilNConc(no3_ppm=d["no3"], nh4_ppm=jnp.zeros_like(d["no3"]), kg2ppm=d["kg2ppm"]),
        residue=state.residue.replace(
            surface_dm=d["sen_wt"][:1], surface_n=d["sen_n"][:1], root_dm=d["sen_wt"][None, 1:],
            root_n=d["sen_n"][None, 1:],
        ),
    )  # fmt: skip
    f = SimpleNamespace(**soil, ds=jnp.asarray(DS, soil["dlayr"].dtype), additions=d["add"])
    return integr(rate(s, params, f), params, f)


def _torge(s) -> float:
    return float(jnp.sum(s.ssome) + jnp.sum(s.fon) + s.mulchn)


@pytest.mark.allow_skip(reason="the ledger closure runs in float64 (skipped in the float32 pass)")
def test_organic_n_ledger_closes() -> None:
    if not jax.config.read("jax_enable_x64"):
        pytest.skip("needs float64")
    params, state, soil, days = _setup(jnp.float64)
    torgei = _torge(state)
    sen_total = res_total = 0.0
    for d in days:
        state = _day(state, params, soil, d)
        sen_total += float(jnp.sum(d["sen_n"]))
        res_total += float(jnp.sum(d["add"].res_n)) if bool(d["add"].res_day) else 0.0
        lhs = _torge(state) - torgei
        rhs = sen_total + res_total + float(state.cumimmob) - float(state.cumminer) + float(state.cumncheck)
        assert abs(lhs - rhs) < 1e-10, (lhs, rhs)
    assert float(state.cumminer) > 0.0 and float(state.cumimmob) > 0.0 and sen_total > 0.0
    np.testing.assert_allclose(float(state.cumsenn), sen_total, rtol=1e-12)
    bal = organic_n_balance(state, cum_res_n=days[-1]["add"].cum_res_n, last_senesced_n=jnp.zeros(()))
    assert abs(float(bal.balance) - float(state.cumncheck)) < 1e-10


@pytest.mark.allow_skip(reason="the float64 case needs jax_enable_x64 (skipped in the float32 pass)")
@pytest.mark.parametrize("dt", [jnp.float32, jnp.float64])
def test_integration_identities(dt) -> None:
    if dt is jnp.float64 and not jax.config.read("jax_enable_x64"):
        pytest.skip("needs float64")
    params, state, soil, days = _setup(dt)
    for d in days[:12]:
        prev = state
        state = _day(state, params, soil, d)
    f = state.som_flux
    fom = np.asarray(jnp.sum(state.fpool, axis=-1))
    rel = 1e-6 if dt is jnp.float32 else 1e-12
    # LITC and SomLitC are formed before the floors; the floors leave these pools above 1e-5 unchanged
    np.testing.assert_allclose(np.asarray(f.litc)[1:], 0.4 * fom, rtol=rel)
    np.testing.assert_allclose(np.asarray(f.somlitc)[1:], np.asarray(state.ssomc) + 0.4 * fom, rtol=rel)
    np.testing.assert_allclose(np.asarray(state.somlit), np.asarray(state.ssomc) / 0.526 + fom, rtol=rel)
    np.testing.assert_allclose(float(state.tsome), float(jnp.sum(state.ssome)), rtol=rel)
    assert float(f.ssomc[0]) == 0.0 and float(state.mulchmass) == 0.0
    assert np.all(np.asarray(state.ssomc)[~ACT] == 0.0) and np.all(np.asarray(f.litc)[1:][~ACT] == 0.0)
    assert np.all(np.asarray(state.ssome) <= np.asarray(prev.ssome) + 1.0)


def test_gradients_finite_over_days() -> None:
    params, state, soil, days = _setup(jnp.float32)
    state = state.replace(fpool=state.fpool.at[0].set(0.0), fon=state.fon.at[0].set(0.0))

    def f(oc_scale, dmod):
        p = params.replace(initial=params.initial.replace(dmod=dmod))
        s = state.replace(ssomc=state.ssomc * oc_scale)
        for d in days[:5]:
            s = _day(s, p, soil, d, wrapped=False)
        return jnp.sum(s.som_flux.somlitc) + s.cumminer

    g = jax.grad(f, argnums=(0, 1))(jnp.float32(1.0), params.initial.dmod)
    assert all(np.isfinite(np.asarray(x)) for x in g)
