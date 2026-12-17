"""``SoilNi``'s soil water factor and urea hydrolysis (``agrijax.processes.solutes.hydrolysis``).

* ``WFSOM``, ``TFUREA`` and the hydrolysis equal a transcription of
  ``S/Inorganic_N/SOILNI.for:479-551`` on 200 random profiles (float64, 1e-12; dry, wet, the top
  layer's ``SWEF`` limit, the ``AK`` floor and the pool limit included); nothing moves without urea
  (``IUON`` false);
* both precisions run; the derivatives are finite at zero urea, at ``SW = DUL`` and on padded layers.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agrijax.processes.solutes.hydrolysis import tfurea, urea_hydrolysis, wfsom

pytestmark = pytest.mark.allow_skip(
    reason="the float64 cases need jax_enable_x64 (skipped in the float32 tier)"
)

X64 = pytest.mark.skipif(not jax.config.jax_enable_x64, reason="float64 needs x64")
NL = 8


def _transcription(sw, ll, dul, sat, swef, st, urea, dlturea, dltsnh4, ssomc, kg2ppm, ph, iuon, nlayr):
    dlturea, dltsnh4 = list(dlturea), list(dltsnh4)
    wfs, tfs = [], []
    for L in range(nlayr):
        if sw[L] <= dul[L]:
            ad = ll[L] * swef if L == 0 else ll[L]
            w = (sw[L] - ad) / (dul[L] - ad)
        else:
            xl = (sw[L] - dul[L]) / (sat[L] - dul[L])
            w = 1.0 - 0.5 * xl
        w = max(min(w, 1.0), 0.0)
        tf = max(min(st[L] / 40.0 + 0.20, 1.0), 0.0)
        wfs.append(w)
        tfs.append(tf)
        if iuon:
            ak = (
                -1.12
                + 1.31 * ssomc[L] * 1e-4 * kg2ppm[L]
                + 0.203 * ph[L]
                - 0.155 * ssomc[L] * 1e-4 * kg2ppm[L] * ph[L]
            )
            ak = max(ak, 0.25)
            wfu = max(min(w + 0.20, 1.0), 0.0)
            uh = ak * min(wfu, tf) * (urea[L] + dlturea[L])
            uh = min(uh, urea[L] + dlturea[L])
            dlturea[L] -= uh
            dltsnh4[L] += uh
    return np.array(wfs), np.array(tfs), np.array(dlturea), np.array(dltsnh4)


@X64
def test_hydrolysis_equals_the_transcription() -> None:
    rng = np.random.default_rng(7)
    for _ in range(200):
        nl = int(rng.integers(2, NL + 1))
        act = np.arange(NL) < nl
        ll = np.where(act, rng.uniform(0.03, 0.15, NL), 0.0)
        dul = np.where(act, ll + rng.uniform(0.05, 0.2, NL), 0.0)
        sat = np.where(act, dul + rng.uniform(0.05, 0.2, NL), 0.0)
        sw = np.where(act, rng.uniform(0.0, 1.0, NL) * sat, 0.0)
        swef = float(rng.uniform(0.6, 0.9))
        st = rng.uniform(-5.0, 40.0, NL)
        urea = np.where(act, rng.uniform(0, 30, NL) * (rng.uniform(size=NL) < 0.6), 0.0)
        dlturea = np.where(act, rng.uniform(0, 30, NL) * (rng.uniform(size=NL) < 0.4), 0.0)
        dltsnh4 = rng.uniform(-1, 1, NL)
        ssomc = rng.uniform(1e3, 6e4, NL)
        kg2ppm = np.where(act, rng.uniform(0.1, 2.0, NL), 0.0)
        ph = rng.uniform(4.0, 8.5, NL)
        iuon = bool(rng.uniform() < 0.8)
        w_wf, w_tf, w_du, w_dn = _transcription(sw, ll, dul, sat, swef, st, urea, dlturea, dltsnh4, ssomc, kg2ppm,
                                                ph, iuon, nl)  # fmt: skip
        wf = wfsom(sw, ll, dul, sat, swef)
        tf = tfurea(st)
        np.testing.assert_allclose(np.asarray(wf)[:nl], w_wf, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(np.asarray(tf)[:nl], w_tf, rtol=1e-12, atol=1e-14)
        h = urea_hydrolysis(urea, dlturea, dltsnh4, iuon=jnp.asarray(iuon), ssomc=ssomc, kg2ppm=kg2ppm, ph=ph,
                            wf=wf, tf=tf)  # fmt: skip
        np.testing.assert_allclose(np.asarray(h.dlturea)[:nl], w_du[:nl], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.asarray(h.dltsnh4)[:nl], w_dn[:nl], rtol=1e-12, atol=1e-12)
        if not iuon:
            assert np.all(np.asarray(h.uhydr) == 0.0)


@pytest.mark.parametrize("dtype", [jnp.float32, pytest.param(jnp.float64, marks=X64)])
def test_finite_gradients(dtype) -> None:
    act = jnp.arange(NL) < 5
    dul = jnp.where(act, 0.2, 0.0).astype(dtype)
    z = jnp.zeros((NL,), dtype)

    def loss(sw, urea):
        wf = wfsom(sw, jnp.where(act, 0.08, 0.0).astype(dtype), dul, jnp.where(act, 0.4, 0.0).astype(dtype),
                   jnp.asarray(0.8, dtype))  # fmt: skip
        h = urea_hydrolysis(urea, z, z, iuon=jnp.asarray(True), ssomc=jnp.full((NL,), 2e4, dtype),
                            kg2ppm=jnp.where(act, 0.7, 0.0).astype(dtype), ph=jnp.full((NL,), 6.5, dtype),
                            wf=wf, tf=tfurea(jnp.full((NL,), 15.0, dtype)))  # fmt: skip
        return jnp.sum(h.dltsnh4**2) + jnp.sum(wf)

    for sw in (dul, z):
        g = jax.grad(loss, argnums=(0, 1))(sw, z)
        for x in g:
            assert x.dtype == dtype and bool(jnp.all(jnp.isfinite(x)))
