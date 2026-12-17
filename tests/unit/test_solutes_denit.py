"""``Denit_Ceres`` and the NO of the denitrification (``agrijax.processes.solutes.denit``).

* ``Denit_Ceres`` RATE equals a transcription of ``S/GHG/Denit_Ceres.for:89-265`` on 200 random
  profiles and 6-day sequences (float64, 1e-12): the gates, ``CW``, the factors, the 5-day lag
  ``DLAG``, the nitrate limit, the N2:N2O ratio with the wet-day count ``NDAYS_WET`` (kept outside the
  gates, reset below 0.8 WFPS inside);
* the NO step equals ``S/Inorganic_N/SOILNI.for:775-803``;
* both precisions run; the derivatives are finite at zero nitrate and on padded layers.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agrijax.processes.solutes.denit import denit_ceres, no_from_denit

pytestmark = pytest.mark.allow_skip(
    reason="the float64 cases need jax_enable_x64 (skipped in the float32 tier)"
)

X64 = pytest.mark.skipif(not jax.config.jax_enable_x64, reason="float64 needs x64")
NL = 7


def _transcription(p, dlag, ndw, nlayr):
    dlag, ndw = list(dlag), list(ndw)
    dlt = list(p["dltsno3"])
    den, n2o, n2 = np.zeros(NL), np.zeros(NL), np.zeros(NL)
    for L in range(nlayr):
        if p["no3"][L] > 0.01 and p["sw"][L] > p["dul"][L] and p["st"][L] >= 5.0:
            cw = 24.5 + 0.0031 * (p["ssomc"][L] + 0.2 * p["litc"][L]) * p["kg2ppm"][L]
            tf = max(min(0.1 * math.exp(0.046 * p["st"][L]), 1.0), 0.0)
            wf = 1.0 - (p["sat"][L] - p["sw"][L]) / (p["sat"][L] - p["dul"][L])
            wf = max(min(wf, 1.0), 0.0)
            dlag[L] = dlag[L] + 1 if wf > 0.0 else 0
            if dlag[L] < 5:
                wf = 0.0
            d = max(6.0 * 1e-4 * cw * p["no3"][L] * wf * tf / p["kg2ppm"][L], 0.0)
            avail = p["sno3"][L] + min(dlt[L], 0.0)
            if d > avail:
                d = avail
            d = max(d, 0.0)
            ratio1 = 1.0 / (p["no3"][L] / (p["no3"][L] + 30.0)) - 1.0
            ndw[L] = min(7, ndw[L] + 1) if p["wfps"][L] >= 0.80 else 0
            ratio2 = max(-330.0 + 334 * p["wfps"][L] + 18.4 * ndw[L], 0.0) if ndw[L] > 0 else 0.0
            r = max(ratio1, ratio2)
            n2o[L] = d / (r + 1.0)
            n2[L] = d - n2o[L]
            den[L] = d
            dlt[L] -= d
        else:
            dlag[L] = 0
    return np.array(dlt), den, n2o, n2, np.array(dlag), np.array(ndw)


@X64
def test_denit_ceres_equals_the_transcription() -> None:
    rng = np.random.default_rng(3)
    for _ in range(200):
        nl = int(rng.integers(2, NL + 1))
        act = np.arange(NL) < nl
        dlag = np.where(act, rng.integers(0, 7, NL), 0)
        ndw = np.where(act, rng.integers(0, 8, NL), 0)
        for _day in range(6):
            sat = np.where(act, rng.uniform(0.35, 0.5, NL), 0.0)
            dul = np.where(act, sat - rng.uniform(0.02, 0.15, NL), 0.0)
            kg2ppm = np.where(act, rng.uniform(0.2, 2.0, NL), 0.0)
            sno3 = np.where(act, rng.uniform(0, 30, NL) * rng.choice([0.0, 1e-4, 1.0], NL), 0.0)
            p = dict(
                sw=np.where(act, rng.uniform(0.6, 1.0, NL) * sat, 0.0), dul=dul, sat=sat, st=rng.uniform(0, 30, NL),
                ssomc=rng.uniform(1e3, 5e4, NL), litc=rng.uniform(0, 3e3, NL), kg2ppm=kg2ppm, sno3=sno3,
                no3=sno3 * kg2ppm, dltsno3=np.where(act, rng.uniform(-1, 1, NL), 0.0),
                wfps=np.where(act, rng.uniform(0.5, 1.0, NL), 0.0),
            )  # fmt: skip
            want = _transcription(p, dlag, ndw, nl)
            got = denit_ceres(**p, dlag=jnp.asarray(dlag, jnp.int32), ndays_wet=jnp.asarray(ndw, jnp.int32),
                              active=jnp.asarray(act))  # fmt: skip
            for g, w in zip((got.dltsno3, got.denitrif, got.n2o_denit, got.n2_flux), want[:4], strict=True):
                np.testing.assert_allclose(np.asarray(g), w, rtol=1e-12, atol=1e-15)
            np.testing.assert_array_equal(np.asarray(got.dlag), want[4])
            np.testing.assert_array_equal(np.asarray(got.ndays_wet), want[5])
            dlag, ndw = want[4], want[5]


@X64
def test_no_from_denit() -> None:
    rng = np.random.default_rng(4)
    for _ in range(50):
        ratio = rng.uniform(0, 10, NL)
        n2o = rng.uniform(0, 1e-3, NL)
        krain = float(rng.choice([0.0, 0.5, 3.0]))
        snh4 = rng.uniform(0, 1e-3, NL)
        dlt = rng.uniform(-1e-3, 1e-3, NL)
        got_dlt, dno = no_from_denit(no_n2o_ratio=ratio, n2o_denit=n2o, krain_no=krain, snh4=snh4, dltsnh4=dlt,
                                     active=jnp.ones(NL, bool))  # fmt: skip
        pot = ratio * n2o * min(1.0, krain)
        avail = np.maximum(0.0, snh4 + dlt)
        w = np.where(pot <= avail, pot, avail)
        np.testing.assert_allclose(np.asarray(dno), w, rtol=1e-14)
        np.testing.assert_allclose(np.asarray(got_dlt), dlt - w, rtol=1e-14, atol=1e-18)


@pytest.mark.parametrize("dtype", [jnp.float32, pytest.param(jnp.float64, marks=X64)])
def test_finite_gradients(dtype) -> None:
    act = jnp.arange(NL) < 4
    z = jnp.zeros((NL,), dtype)
    f = lambda v: jnp.where(act, v, 0.0).astype(dtype)  # noqa: E731

    def loss(sno3, sw):
        out = denit_ceres(no3=sno3 * f(0.7), sw=sw, dul=f(0.3), sat=f(0.4), st=f(20.0), ssomc=f(2e4), litc=z,
                          kg2ppm=f(0.7), sno3=sno3, dltsno3=z, wfps=f(0.9), dlag=jnp.full((NL,), 6, jnp.int32),
                          ndays_wet=jnp.zeros((NL,), jnp.int32), active=act)  # fmt: skip
        return jnp.sum(out.denitrif) + jnp.sum(out.n2o_denit**2)

    for sno3 in (z, f(5.0)):
        g = jax.grad(loss, argnums=(0, 1))(sno3, f(0.38))
        for x in g:
            assert x.dtype == dtype and bool(jnp.all(jnp.isfinite(x)))
