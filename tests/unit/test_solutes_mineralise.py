"""``SoilNi``'s net mineralisation with its downward carry (``agrijax.processes.solutes.mineralise``).

* the :func:`~agrijax.core.depth_scan.depth_scan` equals a plain-Python transcription of
  ``S/Inorganic_N/SOILNI.for:556-615`` on 200 random profiles (float64, 1e-12), padded layers and
  every branch (mineralisation, immobilisation from ammonium, from nitrate, unmet demand carried
  down and left below the last layer) included;
* both precisions run; the derivatives are finite at empty pools and on padded layers.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agrijax.processes.solutes.mineralise import net_mineralisation

pytestmark = pytest.mark.allow_skip(
    reason="the float64 cases need jax_enable_x64 (skipped in the float32 tier)"
)

X64 = pytest.mark.skipif(not jax.config.jax_enable_x64, reason="float64 needs x64")
NL = 8


def _transcription(mnr, imm, snh4, dltsnh4, sno3, dltsno3, nlayr):
    """SOILNI.for:556-615, layer by layer (XMIN = 0)."""
    dltsnh4, dltsno3 = list(dltsnh4), list(dltsno3)
    nnom = 0.0
    xmin = 0.0
    for L in range(nlayr):
        if L == 0:
            nnom = mnr[0] + mnr[1] - imm[0] - imm[1]
        else:
            nnom = nnom + mnr[L + 1] - imm[L + 1]
        if nnom >= 0.0:
            dltsnh4[L] = dltsnh4[L] + nnom
            nnom = 0.0
        elif abs(nnom) > (snh4[L] + dltsnh4[L] - xmin):
            nnom_a = -(snh4[L] - xmin + dltsnh4[L])
            nnom_b = nnom - nnom_a
            dltsnh4[L] = -(snh4[L] - xmin)
            nnom = nnom_b
            avail = sno3[L] + dltsno3[L]
            if abs(nnom) > (avail + dltsno3[L] - xmin):
                dltsno3[L] = dltsno3[L] + xmin - avail
                nnom = nnom + avail - xmin
            else:
                dltsno3[L] = dltsno3[L] + nnom
                nnom = 0.0
        else:
            dltsnh4[L] = dltsnh4[L] + nnom
            nnom = 0.0
    return np.array(dltsnh4), np.array(dltsno3), nnom


def _profile(rng: np.random.Generator):
    nlayr = int(rng.integers(2, NL + 1))
    act = np.arange(NL) < nlayr
    scale = rng.choice([0.05, 1.0, 20.0])
    mnr = rng.uniform(0, 1, NL + 1) * scale * (rng.uniform(size=NL + 1) < 0.7)
    imm = rng.uniform(0, 2, NL + 1) * scale * (rng.uniform(size=NL + 1) < 0.7)
    snh4 = np.where(act, rng.uniform(0, 1, NL) * rng.choice([0.0, 0.2, 5.0], NL), 0.0)
    sno3 = np.where(act, rng.uniform(0, 1, NL) * rng.choice([0.0, 0.5, 10.0], NL), 0.0)
    dltsnh4 = np.where(act, rng.uniform(-0.5, 1.0, NL) * (rng.uniform(size=NL) < 0.5), 0.0)
    dltsnh4 = np.maximum(dltsnh4, -snh4)
    dltsno3 = np.where(act, rng.uniform(-0.5, 1.0, NL) * (rng.uniform(size=NL) < 0.5), 0.0)
    dltsno3 = np.maximum(dltsno3, -sno3)
    return mnr, imm, snh4, dltsnh4, sno3, dltsno3, nlayr, act


@X64
def test_carry_equals_the_transcription() -> None:
    rng = np.random.default_rng(20261031)
    f = jax.jit(net_mineralisation)
    seen = {"carried": 0, "from_no3": 0, "unmet": 0}
    for _ in range(200):
        mnr, imm, snh4, dltsnh4, sno3, dltsno3, nlayr, act = _profile(rng)
        w_nh4, w_no3, w_nnom = _transcription(mnr, imm, snh4, dltsnh4, sno3, dltsno3, nlayr)
        a = lambda x: jnp.asarray(x, jnp.float64)  # noqa: E731
        got = f(a(mnr), a(imm), a(snh4), a(dltsnh4), a(sno3), a(dltsno3), jnp.asarray(act))
        np.testing.assert_allclose(np.asarray(got.dltsnh4)[:nlayr], w_nh4[:nlayr], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.asarray(got.dltsno3)[:nlayr], w_no3[:nlayr], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(float(got.nnom), w_nnom, rtol=1e-12, atol=1e-12)
        # padded layers are left as they were
        np.testing.assert_array_equal(np.asarray(got.dltsnh4)[nlayr:], dltsnh4[nlayr:])
        seen["carried"] += int(np.any(w_nh4[:nlayr] == -snh4[:nlayr]))
        seen["from_no3"] += int(np.any(w_no3[:nlayr] != dltsno3[:nlayr]))
        seen["unmet"] += int(w_nnom < 0.0)
    assert all(v > 5 for v in seen.values()), seen


@pytest.mark.parametrize("dtype", [jnp.float32, pytest.param(jnp.float64, marks=X64)])
def test_finite_gradients_at_empty_pools(dtype) -> None:
    n = NL
    act = jnp.arange(n) < 5
    z = jnp.zeros((n,), dtype)

    def loss(mnr, imm, snh4):
        out = net_mineralisation(mnr, imm, snh4, z, z, z, act)
        return jnp.sum(out.dltsnh4**2) + jnp.sum(out.dltsno3**2) + out.nnom**2

    g = jax.grad(loss, argnums=(0, 1, 2))(jnp.zeros((n + 1,), dtype), jnp.full((n + 1,), 0.1, dtype), z)
    for x in g:
        assert x.dtype == dtype
        assert bool(jnp.all(jnp.isfinite(x)))
