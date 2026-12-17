"""Gilmour nitrification, its N2O and NO, and the NO pulse (``agrijax.processes.solutes.nitrify``).

* the nitrification equals a transcription of ``S/Inorganic_N/SOILNI.for:620-731`` on 200 random
  profiles (float64, 1e-12): the water, temperature and pH factors, the ammonium limit, the lag
  counter ``TFNITY``, the N2O share and the NO limited by the nitrified N, the ``1e-6`` threshold
  below which nothing reaches the nitrate;
* ``nox_pulse`` with its buffers kept rotated equals a transcription of ``S/GHG/nox_pulse.f90:107-170``
  with the reference's ring pointers over a 400-day rain series (low, medium and high pulses, snow) and on rain under snow after a
  dry spell, which starts no pulse;
* both precisions run; the derivatives are finite at zero ammonium and on padded layers.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agrijax.processes.solutes.init import nox_pulse_initial
from agrijax.processes.solutes.nitrify import nitrification, nox_pulse

pytestmark = pytest.mark.allow_skip(
    reason="the float64 cases need jax_enable_x64 (skipped in the float32 tier)"
)

X64 = pytest.mark.skipif(not jax.config.jax_enable_x64, reason="float64 needs x64")
NL = 8
PI = 3.14159265


def _transcription(p, nlayr):
    out = {k: np.zeros(NL) for k in ("nitrif", "n2o", "no", "ratio", "to_no3")}
    dltsnh4, dltsno3, tfnity = list(p["dltsnh4"]), list(p["dltsno3"]), list(p["tfnity"])
    for L in range(nlayr):
        tfactor = math.exp(-6572 / (p["st"][L] + 273.0) + 21.4)
        wfpl = p["sw"][L] / p["sat"][L]
        if p["sw"][L] > p["dul"][L]:
            wf2 = -2.5 * wfpl + 2.55
        else:
            wf2 = 1.0 if wfpl > 0.4 else 3.15 * wfpl - 0.1
        wf2 = min(1.0, max(wf2, 0.0))
        phfact = min(1.0, 0.33 * p["ph"][L] - 1.36)
        nfac = max(0.0, min(1.0, tfactor * wf2 * phfact * 1.0))
        nitrif = nfac * p["nh4"][L] / p["kg2ppm"][L]
        if p["nh4"][L] <= 0.01:
            tfnity[L] = 0.0
        elif p["sw"][L] < p["sat"][L]:
            tfnity[L] += 1.0
        avail = max(0.0, p["snh4"][L] + dltsnh4[L])
        nitrif = min(nitrif, avail)
        dltsnh4[L] -= nitrif
        rem = 0.0
        if nitrif > 1e-6:
            n2o = 0.001 * nitrif
            rem = nitrif - n2o
            ratio = (8.0 + (18.0 * math.atan(0.75 * PI * (10 * p["dd0"][L] - 1.86))) / PI) * 0.5
            pot = ratio * p["krain"] * n2o
            if pot <= rem:
                to_no = pot
                rem -= pot
            else:
                to_no = rem
                rem = 0.0
            out["n2o"][L], out["no"][L], out["ratio"][L] = n2o, max(to_no, 0.0), ratio
        dltsno3[L] += rem
        out["nitrif"][L], out["to_no3"][L] = nitrif, rem
    return out, np.array(dltsnh4), np.array(dltsno3), np.array(tfnity)


@X64
def test_nitrification_equals_the_transcription() -> None:
    rng = np.random.default_rng(11)
    for _ in range(200):
        nl = int(rng.integers(2, NL + 1))
        act = np.arange(NL) < nl
        sat = np.where(act, rng.uniform(0.3, 0.5, NL), 0.0)
        dul = np.where(act, sat - rng.uniform(0.05, 0.2, NL), 0.0)
        p = dict(
            st=rng.uniform(-5.0, 35.0, NL), sw=np.where(act, rng.uniform(0.05, 1.0, NL) * sat, 0.0), dul=dul,
            sat=sat, ph=rng.uniform(4.0, 8.5, NL), kg2ppm=np.where(act, rng.uniform(0.1, 2.0, NL), 0.0),
            tfnity=np.where(act, rng.integers(0, 5, NL).astype(float), 0.0),
            snh4=np.where(act, rng.uniform(0, 20, NL) * rng.choice([0.0, 1e-7, 1.0], NL), 0.0),
            dltsnh4=np.where(act, rng.uniform(-0.5, 2.0, NL), 0.0), dltsno3=np.where(act, rng.uniform(-1, 1, NL), 0.0),
            dd0=rng.uniform(0.0, 0.5, NL), krain=float(rng.choice([1.0, 2.5, 4.0])),
        )  # fmt: skip
        p["dltsnh4"] = np.maximum(p["dltsnh4"], -p["snh4"])
        p["nh4"] = p["snh4"] * p["kg2ppm"]
        want, w_nh4, w_no3, w_tf = _transcription(p, nl)
        got = nitrification(
            st=p["st"], sw=p["sw"], dul=dul, sat=sat, ph=p["ph"], nh4=p["nh4"], kg2ppm=p["kg2ppm"],
            tfnity=p["tfnity"], snh4=p["snh4"], dltsnh4=p["dltsnh4"], dltsno3=p["dltsno3"], dd0=p["dd0"],
            krain_no=p["krain"], active=jnp.asarray(act),
        )  # fmt: skip
        for k, f in (("nitrif", "nitrif"), ("n2o", "n2o_nitrif"), ("no", "no_nitrif"), ("ratio", "no_n2o_ratio"),
                     ("to_no3", "to_no3")):  # fmt: skip
            np.testing.assert_allclose(np.asarray(getattr(got, f))[:nl], want[k][:nl], rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(np.asarray(got.dltsnh4), w_nh4, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(np.asarray(got.dltsno3), w_no3, rtol=1e-12, atol=1e-14)
        np.testing.assert_array_equal(np.asarray(got.tfnity), w_tf)


def _nox_transcription(rains, snows):
    cumppt, pl, pm, ph, mtplr = [0.0] * 15, [1.0] * 2, [1.0] * 6, [1.0] * 13, [1.0] * 13
    npl = npm = nph = nppt = mptr = pflag = 0
    out = []
    for rain, snow in zip(rains, snows, strict=True):
        cumppt[nppt] = rain
        sumppt = sum(cumppt[(nppt + ii) % 15] for ii in range(1, 15))
        if snow > 0.0:
            mtplr[mptr] = 0.0
        elif sumppt <= 1.0 and rain > 0.1:
            if rain < 0.5:
                for ii in range(2):
                    pl[(npl + ii) % 2] = 2.8 * math.exp(-0.805 * (ii + 1))
                pflag = 2
            elif rain <= 1.5:
                for ii in range(6):
                    pm[(npm + ii) % 6] = 3.67 * math.exp(-0.384 * (ii + 1))
                pflag = 6
            else:
                for ii in range(13):
                    ph[(nph + ii) % 13] = 4.615 * math.exp(-0.208 * (ii + 1))
                pflag = 13
            mtplr[mptr] = max(pl[npl], pm[npm], ph[nph])
            pflag -= 1
        elif pflag > 0:
            mtplr[mptr] = max(pl[npl], pm[npm], ph[nph])
            pflag -= 1
        else:
            mtplr[mptr] = 1.0
        out.append(mtplr[mptr])
        pl[npl] = pm[npm] = ph[nph] = 1.0
        npl, npm, nph, nppt, mptr = (
            (npl + 1) % 2,
            (npm + 1) % 6,
            (nph + 1) % 13,
            (nppt + 1) % 15,
            (mptr + 1) % 13,
        )
    return np.array(out)


@X64
def test_nox_pulse_equals_the_transcription() -> None:
    rng = np.random.default_rng(5)
    n = 400
    rains = np.where(rng.uniform(size=n) < 0.15, rng.choice([0.3, 0.8, 1.2, 5.0, 20.0], n), 0.0)
    snows = np.where((np.arange(n) > 300) & (np.arange(n) < 320), 10.0, 0.0)
    want = _nox_transcription(rains, snows)

    def body(s, x):
        out = nox_pulse(*s, rain=x[0], snow=x[1])
        return (out.ppt, out.pulse_l, out.pulse_m, out.pulse_h, out.pflag), out.nox_puls

    _, got = jax.lax.scan(body, nox_pulse_initial(jnp.float64), (jnp.asarray(rains), jnp.asarray(snows)))
    np.testing.assert_allclose(np.asarray(got), want, rtol=1e-12)
    assert {1.0, 0.0} <= set(np.round(want, 6)) and np.max(want) > 3.7  # a high pulse: 4.615 exp(-0.208)


@X64
def test_nox_pulse_snow_day_starts_no_pulse() -> None:
    """Rain on a snow day after 14 dry days leaves the buffers alone (the snow branch comes first,
    ``nox_pulse.f90:118``): 0.6 mm under snow and 0.3 mm the next day give the low pulse 1.25 of
    the second day, not the stale medium buffer 1.70."""
    rains = np.array([0.0] * 14 + [0.6, 0.3, 0.0, 0.0])
    snows = np.array([0.0] * 14 + [10.0, 0.0, 0.0, 0.0])
    want = _nox_transcription(rains, snows)
    s = nox_pulse_initial(jnp.float64)
    got = []
    for rain, snow in zip(rains, snows, strict=True):
        out = nox_pulse(*s, rain=rain, snow=snow)
        s = (out.ppt, out.pulse_l, out.pulse_m, out.pulse_h, out.pflag)
        got.append(float(out.nox_puls))
        if snow > 0.0:
            for buf in (out.pulse_l, out.pulse_m, out.pulse_h):
                np.testing.assert_array_equal(np.asarray(buf), 1.0)
    np.testing.assert_allclose(got, want, rtol=1e-12)
    assert want[14] == 0.0 and abs(want[15] - 2.8 * math.exp(-0.805)) < 1e-12


@pytest.mark.parametrize("dtype", [jnp.float32, pytest.param(jnp.float64, marks=X64)])
def test_finite_gradients(dtype) -> None:
    act = jnp.arange(NL) < 5
    z = jnp.zeros((NL,), dtype)
    f = lambda v: jnp.where(act, v, 0.0).astype(dtype)  # noqa: E731

    def loss(snh4, st):
        out = nitrification(st=st, sw=f(0.25), dul=f(0.3), sat=f(0.45), ph=f(6.5), nh4=snh4 * f(0.7),
                            kg2ppm=f(0.7), tfnity=z, snh4=snh4, dltsnh4=z, dltsno3=z, dd0=f(0.1),
                            krain_no=jnp.asarray(1.0, dtype), active=act)  # fmt: skip
        return jnp.sum(out.dltsno3**2) + jnp.sum(out.nitrif)

    g = jax.grad(loss, argnums=(0, 1))(z, jnp.full((NL,), 15.0, dtype))
    for x in g:
        assert x.dtype == dtype and bool(jnp.all(jnp.isfinite(x)))
