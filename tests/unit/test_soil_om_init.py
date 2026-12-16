"""``SoilOrg`` SEASINIT (``agrijax.processes.soil_om.init``): ``SoilOrg_init``, ``SWEF``, the soil's organic
nitrogen and the integration pass of SEASINIT, data-free.

* the humus ``SSOMC = OC 1000 BD DLAYR`` and ``SSOME`` = the organic nitrogen ``(TOTN 1e4 - NO3 - NH4) /
  KG2PPM`` (C:N at least 10, else ``SSOMC / 10``; at least 0.01), the litter pools ``FOM (PRCHO, PRCEL,
  PRLIG)``; padded layers hold nothing;
* the residue distribution is mass-preserving: the incorporated surface residue over the
  incorporation depth, the root and nodule residue over the profile, with their nitrogen;
* the surface share of the initial residue is the mulch; ``SomLitC(0) = 0.4 MULCHMASS``; ``SomLitC =
  SSOMC + LITC`` in every layer;
* both precisions; finite gradients of the pools with respect to the soil carbon, nitrogen and residue
  (zero residue and zero total nitrogen included); the writes under ``AGRI_JAX_CHECK=1``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agrijax.iface.nitrogen import SoilNInitial, SoilOmInitial
from agrijax.processes.soil_om.init import soil_om_initial, soilorg_init_layers, swef_initial, totorgn
from agrijax.processes.soil_om.state import SoilOmParams

NL = 8
DLAYR = np.array([5.0, 10.0, 15.0, 15.0, 30.0, 30.0, 0.0, 0.0])
DS = np.where(DLAYR > 0, np.cumsum(DLAYR), 0.0)
ACT = DLAYR > 0


def _params(dt, *, icres: float = 1200.0, icrip: float = 100.0, icrt: float = 150.0, icnod: float = 20.0,
            totn: float = 0.1, oc: float = 1.2) -> SoilOmParams:  # fmt: skip
    a = lambda x: jnp.asarray(np.asarray(x, float), dt)  # noqa: E731
    L = lambda x: a(np.where(ACT, x, 0.0))  # noqa: E731
    init = SoilOmInitial(
        icrt=a(icrt), icnod=a(icnod), icres=a(icres), icren=a(0.75), icrip=a(icrip), icrid=a(20.0),
        init_frac=a([0.2, 0.7, 0.1]), init_rcn=a(0.9), sen_frac=a([0.2, 0.7, 0.1]),
        oc=L(np.linspace(oc, 0.2, NL)), totn=L(np.full(NL, totn)), bd=L(np.linspace(1.3, 1.6, NL)), dmod=a(1.0),
    )  # fmt: skip
    nin = SoilNInitial.zeros(NL, dt).replace(no3_init=L(np.full(NL, 4.0)), nh4_init=L(np.full(NL, 1.0)))
    return SoilOmParams(initial=init, n_initial=nin)


def _dt(name: str):
    if name == "f64" and not jax.config.read("jax_enable_x64"):
        pytest.skip("needs float64")
    return jnp.float64 if name == "f64" else jnp.float32


@pytest.mark.allow_skip(reason="the float64 case needs jax_enable_x64 (skipped in the float32 pass)")
@pytest.mark.parametrize("prec", ["f32", "f64"])
def test_humus_and_litter(prec: str) -> None:
    dt = _dt(prec)
    p = _params(dt)
    ini = soilorg_init_layers(p, jnp.asarray(DLAYR, dt), jnp.asarray(DS, dt))
    bd, oc = np.asarray(p.initial.bd, float), np.asarray(p.initial.oc, float)
    rel = 1e-6 if dt is jnp.float32 else 1e-12
    np.testing.assert_allclose(np.asarray(ini.ssomc), oc * 1000.0 * bd * DLAYR, rtol=rel)
    kg2ppm = np.where(ACT, 10.0 / np.where(ACT, bd * DLAYR, 1.0), 1.0)
    org = (0.1 * 1e4 - 4.0 - 1.0) / kg2ppm
    cn = np.asarray(ini.ssomc) / org
    want = np.where(cn < 10.0, np.asarray(ini.ssomc) / 10.0, org)
    np.testing.assert_allclose(np.asarray(ini.ssome)[ACT], np.maximum(want, 0.01)[ACT], rtol=rel)
    np.testing.assert_allclose(
        np.asarray(ini.fpool), np.asarray(ini.fom)[:, None] * [0.2, 0.7, 0.1], rtol=rel
    )
    for x in (ini.fom, ini.fon, ini.ssomc, ini.ssome, ini.fpool):
        assert np.all(np.asarray(x)[~ACT] == 0.0)
        assert np.asarray(x).dtype == dt


@pytest.mark.allow_skip(reason="the float64 case needs jax_enable_x64 (skipped in the float32 pass)")
@pytest.mark.parametrize("prec", ["f32", "f64"])
@pytest.mark.parametrize("icrip", [100.0, 40.0])
def test_residue_mass_preserving(prec: str, icrip: float) -> None:
    dt = _dt(prec)
    p = _params(dt, icrip=icrip)
    ini = soilorg_init_layers(p, jnp.asarray(DLAYR, dt), jnp.asarray(DS, dt))
    rel = 1e-6 if dt is jnp.float32 else 1e-12
    ressol = 1200.0 * icrip / 100.0
    np.testing.assert_allclose(float(jnp.sum(ini.fom)), ressol + 150.0 + 20.0, rtol=rel)
    np.testing.assert_allclose(
        float(jnp.sum(ini.fon)), 0.75 / 100 * ressol + 150.0 * 0.9 / 100 + 0.30 / 6.25 * 20.0, rtol=rel
    )
    np.testing.assert_allclose(float(ini.mulchmass), 1200.0 - ressol, rtol=rel, atol=1e-9)
    np.testing.assert_allclose(float(ini.mulchn), 0.75 / 100 * (1200.0 - ressol), rtol=rel, atol=1e-9)
    # the incorporated residue sits in the top 20 cm (layers 1-3), the roots everywhere
    no_roots = soilorg_init_layers(
        _params(dt, icrip=icrip, icrt=0.0, icnod=0.0), jnp.asarray(DLAYR, dt), jnp.asarray(DS, dt)
    )
    fom = np.asarray(no_roots.fom)
    assert np.all(fom[3:] == 0.0) and np.all(fom[:3] > 0.0)
    np.testing.assert_allclose(fom[:3], ressol * np.array([5.0, 10.0, 5.0]) / 20.0, rtol=rel)


@pytest.mark.allow_skip(reason="the float64 case needs jax_enable_x64 (skipped in the float32 pass)")
@pytest.mark.parametrize("prec", ["f32", "f64"])
def test_seasinit_pass(prec: str) -> None:
    dt = _dt(prec)
    p = _params(dt, icrip=40.0)
    s = soil_om_initial(p, DLAYR, DS, dtype=dt)
    f = s.som_flux
    np.testing.assert_array_equal(np.asarray(f.somlitc)[1:], np.asarray(f.ssomc)[1:] + np.asarray(f.litc)[1:])
    assert float(f.ssomc[0]) == 0.0
    np.testing.assert_allclose(float(f.litc[0]), 0.4 * float(s.mulchmass), rtol=1e-6)
    assert float(f.somlitc[0]) == float(f.litc[0])
    assert np.all(np.asarray(f.mnr) == 0.0) and np.all(np.asarray(f.imm) == 0.0)
    np.testing.assert_allclose(float(s.swef), float(swef_initial(5.0)), rtol=1e-7)
    assert float(s.tsomei) == float(s.tsome) and float(s.tlitei) == float(s.tlite)
    assert float(s.resleftei) == float(s.mulchn)
    np.testing.assert_allclose(float(s.tsome), float(jnp.sum(s.ssome)), rtol=1e-6)


def test_totorgn_missing() -> None:
    act = jnp.asarray([True, True, False])
    t = totorgn(jnp.asarray([0.0, 0.1, 0.1]), jnp.asarray([5.0, 5.0, 0.0]), jnp.asarray([0.0, 0.0, 0.0]),
                jnp.asarray([1.3, 1.3, 0.0]), jnp.asarray([10.0, 10.0, 0.0]), act)  # fmt: skip
    assert float(t[0]) == -99.0 and float(t[2]) == -99.0 and float(t[1]) > 0.0
    # without total nitrogen the humus takes a C:N of 10
    p = _params(jnp.float32, totn=0.0)
    ini = soilorg_init_layers(p, jnp.asarray(DLAYR, jnp.float32), jnp.asarray(DS, jnp.float32))
    np.testing.assert_allclose(np.asarray(ini.ssome)[ACT], np.asarray(ini.ssomc)[ACT] / 10.0, rtol=1e-6)


@pytest.mark.parametrize(("icres", "totn"), [(0.0, 0.0), (1200.0, 0.1)])
def test_gradients_finite(icres: float, totn: float) -> None:
    p = _params(jnp.float32, icres=icres, totn=totn, icrt=0.0 if icres == 0.0 else 150.0, icnod=0.0)

    def f(oc, totn_, bd, icres_):
        q = p.replace(initial=p.initial.replace(oc=oc, totn=totn_, bd=bd, icres=icres_))
        s = soil_om_initial(q, DLAYR, DS, dtype=jnp.float32)
        return jnp.sum(s.som_flux.somlitc) + jnp.sum(s.ssome) + jnp.sum(s.fon)

    g = jax.grad(f, argnums=(0, 1, 2, 3))(p.initial.oc, p.initial.totn, p.initial.bd, p.initial.icres)
    for x in g:
        assert np.all(np.isfinite(np.asarray(x)))
