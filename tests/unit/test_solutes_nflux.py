"""``NFLUX`` (``agrijax.processes.solutes.nflux``): urea and nitrate moving with the soil water.

* the saturated-flow cascade (``S/Inorganic_N/NFLUX.for:81-95``, a
  :func:`~agrijax.core.depth_scan.depth_scan`) and the whole call equal a plain-Python transcription
  of ``NFLUX.for:56-172`` on 200 random profiles (float64, 1e-12), for urea and for nitrate,
  upward and downward unsaturated flow and the outflow limit included;
* the call conserves the solute: ``sum(DLTN_new - DLTN) = -NDOWN(NLAYR)``;
* both precisions run, the derivatives are finite on dry and padded layers.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agrijax.processes.solutes.nflux import nflux

pytestmark = pytest.mark.allow_skip(
    reason="the float64 cases need jax_enable_x64 (skipped in the float32 tier)"
)

X64 = pytest.mark.skipif(not jax.config.jax_enable_x64, reason="float64 needs x64")
NL = 9


def _transcription(adcoef, bd, dlayr, drn, dul, upflow, nlayr, norig, nsource, sw, dltn):
    """NFLUX.for:56-172 without a tile drain (TDLNO = -99)."""
    dltn = list(dltn)
    nup = [0.0] * (nlayr + 1)
    ndown_sat = [0.0] * nlayr
    ndown_unsat = [0.0] * nlayr
    ndown = [0.0] * nlayr
    for L in range(nlayr):
        frac = 1.0 if nsource == 1 else 1.0 / (1.0 + bd[L] * adcoef[L] / dul[L])
        ntemp = norig[L] if L == 0 else norig[L] + ndown_sat[L - 1]
        if (sw[L] * dlayr[L] + drn[L]) > 0.001:
            ndown_sat[L] = max(ntemp * frac, 0.0) * drn[L] / (sw[L] * dlayr[L] + drn[L])
        if upflow[L] < 0.0:
            ndown_unsat[L] = max(norig[L] * frac, 0.0) * abs(upflow[L]) / (sw[L] * dlayr[L] + abs(upflow[L]))
        elif upflow[L] > 0 and L > 0:
            nup[L] = max(norig[L] * frac, 0.0) * upflow[L] / (sw[L] * dlayr[L] + upflow[L])
        ndown[L] = ndown_sat[L] + ndown_unsat[L]
        avail = norig[L] + min(dltn[L], 0.0)
        if ndown[L] + nup[L] > avail and ndown[L] + nup[L] > 1e-6:
            red = avail / (ndown[L] + nup[L])
            ndown[L] *= red
            nup[L] *= red
    leach = ndown[nlayr - 1]
    for L in range(nlayr):
        if L == 0:
            dltn[L] = dltn[L] - ndown[L] + nup[L + 1]
        elif L == nlayr - 1:
            dltn[L] = dltn[L] - ndown[L] - nup[L] + ndown[L - 1]
        else:
            dltn[L] = dltn[L] - ndown[L] - nup[L] + ndown[L - 1] + nup[L + 1]
    return np.array(dltn), leach


def _profile(rng: np.random.Generator):
    nlayr = int(rng.integers(2, NL + 1))
    act = np.arange(NL) < nlayr
    dlayr = np.where(act, rng.choice([5.0, 10.0, 15.0, 30.0], NL), 0.0)
    bd = np.where(act, rng.uniform(1.1, 1.7, NL), 0.0)
    dul = np.where(act, rng.uniform(0.1, 0.35, NL), 0.0)
    sw = np.where(act, dul * rng.uniform(0.3, 1.4, NL), 0.0)
    adcoef = np.where(act, rng.choice([0.0, 0.0, 0.2, 1.5], NL), 0.0)
    drn = np.where(act, rng.uniform(0, 3, NL) * (rng.uniform(size=NL) < 0.6), 0.0)
    upflow = np.where(act, rng.uniform(-0.5, 0.5, NL) * (rng.uniform(size=NL) < 0.7), 0.0)
    norig = np.where(act, rng.uniform(0, 30, NL) * (rng.uniform(size=NL) < 0.85), 0.0)
    dltn = np.where(act, rng.uniform(-1, 1, NL) * norig * (rng.uniform(size=NL) < 0.5), 0.0)
    return (
        dict(adcoef=adcoef, bd=bd, dlayr=dlayr, drn=drn, dul=dul, upflow=upflow, sw=sw),
        norig,
        dltn,
        nlayr,
        act,
    )


@X64
@pytest.mark.parametrize("urea", [True, False])
def test_nflux_equals_the_transcription(urea: bool) -> None:
    rng = np.random.default_rng(31 + int(urea))
    f = jax.jit(nflux, static_argnames=("urea",))
    limited = 0
    for _ in range(200):
        soil, norig, dltn, nlayr, act = _profile(rng)
        w_dltn, w_leach = _transcription(
            soil["adcoef"], soil["bd"], soil["dlayr"], soil["drn"], soil["dul"], soil["upflow"], nlayr,
            norig, 1 if urea else 2, soil["sw"], dltn,
        )  # fmt: skip
        a = {k: jnp.asarray(v, jnp.float64) for k, v in soil.items()}
        got = f(jnp.asarray(norig), jnp.asarray(dltn), urea=urea, active=jnp.asarray(act), **a)
        np.testing.assert_allclose(np.asarray(got.dltn)[:nlayr], w_dltn[:nlayr], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(float(got.leach), w_leach, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(np.asarray(got.dltn)[nlayr:], dltn[nlayr:])
        np.testing.assert_allclose(float(jnp.sum(got.dltn - dltn)), -w_leach, rtol=1e-10, atol=1e-11)
        out = np.asarray(got.ndown + got.nup)[:nlayr]
        limited += int(np.any(np.isclose(out, norig[:nlayr] + np.minimum(dltn[:nlayr], 0.0)) & (out > 1e-6)))
    assert limited > 5


@pytest.mark.parametrize("dtype", [jnp.float32, pytest.param(jnp.float64, marks=X64)])
@pytest.mark.parametrize("urea", [True, False])
def test_finite_gradients_dry_and_padded(dtype, urea: bool) -> None:
    n = NL
    act = jnp.arange(n) < 4
    z = jnp.zeros((n,), dtype)
    soil = dict(adcoef=z, bd=jnp.where(act, 1.4, 0.0).astype(dtype), dlayr=jnp.where(act, 10.0, 0.0).astype(dtype),
                drn=z, dul=jnp.where(act, 0.2, 0.0).astype(dtype), upflow=z)  # fmt: skip

    def loss(norig, sw):
        out = nflux(norig, z, urea=urea, sw=sw, active=act, **soil)
        return jnp.sum(out.dltn**2) + out.leach

    g = jax.grad(loss, argnums=(0, 1))(z, z)
    for x in g:
        assert x.dtype == dtype
        assert bool(jnp.all(jnp.isfinite(x)))
