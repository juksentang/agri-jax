"""``DayCent_diffusivity`` and the porosity of the day (``agrijax.processes.solutes.diffusiv``).

* ``dD0`` equals a transcription of ``S/GHG/diffusiv.for:119-154`` on 200 random profiles (float64,
  1e-12), below and above ``DUL``, at saturation and at ``SW = DUL``;
* ``POROS = 1 - BD / 2.65``, ``SAT`` where that is below ``DUL`` (``SOILDYN.for:1379-1380``), with both
  branches finite, and a true division (float32: the quotient of IEEE division, not XLA's
  reciprocal product);
* both precisions run; the derivatives are finite at ``SW = 0``, ``SW = DUL`` and on padded layers.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agrijax.processes.solutes.diffusiv import daycent_diffusivity, porosity

pytestmark = pytest.mark.allow_skip(
    reason="the float64 cases need jax_enable_x64 (skipped in the float32 tier)"
)

X64 = pytest.mark.skipif(not jax.config.jax_enable_x64, reason="float64 needs x64")
NL = 8


def _transcription(sw, dul, poros, nlayr):
    out = np.zeros(NL)
    for L in range(nlayr):
        poroser = poros[L] - dul[L]
        pfc = sw[L] / dul[L] * 100.0
        if pfc >= 100.0:
            vfrac = (sw[L] - dul[L]) / poroser
            theta_v = dul[L] + min(vfrac, 1.0) * (poros[L] - dul[L])
        else:
            theta_v = sw[L]
        theta_p = max(0.0, theta_v - dul[L])
        theta_a = min(dul[L], theta_v)
        s_wat = min(1.0, sw[L] / dul[L])
        sw_p = min(1.0, theta_p / poroser)
        tp1 = (1.0 - s_wat) ** 2.0
        tp2 = (dul[L] - theta_a) / (1.0 - poroser)
        tp3 = tp2 ** (0.5 * tp2 + 1.16)
        tp4 = 1.0 - poroser ** (0.5 * poroser + 1.16)
        tp5 = poroser - theta_p
        tp6 = max(0.0, tp5 ** (0.5 * tp5 + 1.16))
        tp7 = (1.0 - sw_p) ** 2.0
        tp8 = max(0.0, (tp1 * tp3 * tp4 * (tp5 - tp6)) / (1e-6 + (tp1 * tp3 * tp4) + tp5 - tp6) * 1e7)
        out[L] = max(0.0, (tp8 / 1e7 + tp7 * tp6))
    return out


@X64
def test_diffusivity_equals_the_transcription() -> None:
    rng = np.random.default_rng(9)
    for _ in range(200):
        nl = int(rng.integers(2, NL + 1))
        act = np.arange(NL) < nl
        bd = np.where(act, rng.uniform(1.0, 1.7, NL), 0.0)
        dul = np.where(act, rng.uniform(0.08, 0.35, NL), 0.0)
        sat = np.where(act, dul + rng.uniform(0.02, 0.2, NL), 0.0)
        poros = np.asarray(porosity(bd, dul, sat))
        sw = np.where(act, rng.choice([0.0, 0.3, 0.8, 1.0, 1.2, 9.0], NL) * dul, 0.0)
        sw = np.where(act, np.minimum(sw, poros), 0.0)
        got = daycent_diffusivity(sw, dul, poros, jnp.asarray(act))
        np.testing.assert_allclose(np.asarray(got)[:nl], _transcription(sw, dul, poros, nl)[:nl], rtol=1e-12,
                                   atol=1e-15)  # fmt: skip
        assert np.all(np.asarray(got)[nl:] == 0.0)


def test_porosity_branches_and_true_division() -> None:
    bd = np.array([1.3, 1.7, 2.4], np.float32)
    dul = np.array([0.2, 0.2, 0.3], np.float32)
    sat = np.array([0.4, 0.4, 0.35], np.float32)
    got = np.asarray(porosity(jnp.asarray(bd), jnp.asarray(dul), jnp.asarray(sat)))
    want = np.float32(1.0) - bd / np.float32(2.65)  # IEEE float32 quotient
    np.testing.assert_array_equal(got[:2], want[:2])
    assert got[2] == sat[2]
    rng = np.random.default_rng(0)
    bds = rng.uniform(0.9, 1.9, 1000).astype(np.float32)
    jit = np.asarray(
        jax.jit(porosity)(jnp.asarray(bds), jnp.zeros(1000, jnp.float32), jnp.zeros(1000, jnp.float32))
    )
    np.testing.assert_array_equal(jit, np.float32(1.0) - bds / np.float32(2.65))


@pytest.mark.parametrize("dtype", [jnp.float32, pytest.param(jnp.float64, marks=X64)])
def test_finite_gradients(dtype) -> None:
    act = jnp.arange(NL) < 5
    f = lambda v: jnp.where(act, v, 0.0).astype(dtype)  # noqa: E731

    def loss(sw, bd):
        return jnp.sum(daycent_diffusivity(sw, f(0.25), porosity(bd, f(0.25), f(0.42)), act))

    for sw in (f(0.0), f(0.25), f(0.35)):
        g = jax.grad(loss, argnums=(0, 1))(sw, f(1.35))
        for x in g:
            assert x.dtype == dtype and bool(jnp.all(jnp.isfinite(x)))
