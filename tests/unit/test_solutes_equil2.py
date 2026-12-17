"""``EQUIL2`` and ``AMTHERM`` of the oxidation layer without flood water
(``agrijax.processes.solutes.equil2``).

* the port equals a plain-Python transcription of ``S/Inorganic_N/EQUIL2.for:36-298`` (the
  ``FLOOD = 0`` path) and ``:313-383`` (``AMTHERM``) on 600 random states, the three species, both
  ``IHDAY``, to 1e-12 in float64 (the amounts, ``IBP`` and every saved local the call writes);
* no carry: the transcription run from a ``SAVE`` frame filled with NaN gives the same outputs and
  written locals as the run from a fresh frame (``EQUIL2.for:22``: with ``FLOOD = 0`` every saved
  local is written before it is read), and the read-before-write names of the reference's index are
  all flood-only;
* finite gradients of the amounts with respect to the pools, the water content and the CEC at zero
  ammonium (the isotherm's ``LOG(C)`` and the powers on clamped arguments).
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agrijax.processes.solutes.equil2 import AMMONIUM, NITRATE, UREA, equil2
from agrijax.processes.solutes.state import OXLAYER_CARRIED

pytestmark = pytest.mark.allow_skip(
    reason="the float64 cases need jax_enable_x64 (skipped in the float32 tier)"
)

X64 = pytest.mark.skipif(not jax.config.jax_enable_x64, reason="float64 needs x64")

#: the 36 saved locals of EQUIL2 (blanket SAVE, EQUIL2.for:22-31), from the reference's index
EQUIL2_SAVED: tuple[str, ...] = (
    "AQDC", "BP", "BPOXL", "BPS", "DE", "DELC", "DELX", "DFAC", "DIFFN", "DLAYR1", "EQUILC", "EXDFAC", "FAC1",
    "FIS", "FLOODC", "OXC", "OXDIFF", "OXFAC", "OXMIN", "OXMINC", "OXSC", "OXSPP", "PART", "POTFLUX", "SAMT",
    "SMIN", "SOILC", "SPPM", "SSPP", "VOLFLD", "VOLOX", "VOLSW", "XAMT", "YOXSPEC", "YSMIN", "YSSPEC",
)  # fmt: skip
#: the read-before-write SAVE names of EQUIL2 in the reference's index (port_index/soil_n.json):
#: each is read on a flood path only (``FLOOD > 1e-6``) or after its write without flood
EQUIL2_READ_BEFORE_WRITE: tuple[str, ...] = (
    "AQDC", "DELX", "FIS", "FLOODC", "OXDIFF", "OXMIN", "OXSC", "OXSPP", "SMIN", "SOILC", "VOLFLD", "YOXSPEC",
    "YSMIN", "YSSPEC",
)  # fmt: skip
#: the locals a FLOOD = 0 call never writes (flood only, and BP of AMTHERM's caller)
FLOOD_ONLY = frozenset({"DFAC", "EQUILC", "EXDFAC", "FLOODC", "OXDIFF", "POTFLUX", "VOLFLD", "YOXSPEC", "YSMIN",
                        "YSSPEC"})  # fmt: skip


def amtherm_t(
    sppm: float, pbd: float, surcec: float, kflag: int, bpox: float, sminc: float, ibp: int
) -> tuple[float, float, float, int]:
    """Transcription of AMTHERM (EQUIL2.for:313-383): returns (SPPM, SOILC, BPOX, IBP)."""
    effc = min(4.0, 0.225 * surcec**0.65)
    b = 4.1 - effc
    b = max(b, 0.001)
    bp1 = 30.0 * (1.0 - math.exp(-0.065 * surcec))
    c = (sppm - sminc) / 14.0 * pbd
    if c > -0.1 and c < 1.0e-6:
        c = 0.0
        sppm = sminc
    if c < 0.00001 and c > 1.0e-6:
        c = 0.0
    if abs(c) < 1.0e-6:
        bp = bp1 + 1.0
        soilc = 0.0
        if kflag == 2:
            return sppm, soilc, bp, ibp
    else:
        a = 1.83
        alnsol = b * math.log(c) - a
        soln = math.exp(alnsol)
        soilc = soln * 14.0
        soilc = min(soilc, sppm - sminc)
        bp = c / soln
        bp = max(bp, 1.0)
        bpox = bp
        if kflag == 2:
            return sppm, soilc, bpox, ibp
    if bp < bp1:
        ibp = 1
    return sppm, soilc, bpox, ibp


def equil2_t(
    frame: dict[str, float], *, bd1: float, surcec: float, dlayr1: float, ihday: int, isi: int, oxlt: float,
    oxmin3: float, oxmin4: float, sw1: float, ibp: int, oxspec: float, sspec: float,
) -> tuple[float, float, int, dict[str, float]]:  # fmt: skip
    """Transcription of EQUIL2 with FLOOD = 0 (EQUIL2.for:36-298) from the SAVE frame ``frame``:
    returns (OXSPEC, SSPEC, IBP, the saved locals after the call)."""
    v = dict(frame)
    v["DLAYR1"] = dlayr1
    v["FAC1"] = 1.0 / (bd1 * 1.0e-01 * v["DLAYR1"])
    v["OXFAC"] = 1.0 / (bd1 * oxlt * 1.0e-01)
    v["OXC"] = oxspec * v["OXFAC"]
    v["SPPM"] = sspec * v["FAC1"]
    v["DLAYR1"] = dlayr1 - oxlt  # FLOOD .LE. 1.E-6
    v["FAC1"] = 1.0 / (bd1 * 1.0e-01 * v["DLAYR1"])
    if v["SPPM"] > v["OXC"]:
        v["OXC"] = v["SPPM"]
        oxspec = v["OXC"] / v["OXFAC"]
    v["PART"] = v["DLAYR1"] / dlayr1
    if isi == 1:
        v.update(XAMT=0.0, SAMT=0.0, SMIN=0.0, OXMIN=0.0, FIS=0.9, BP=1.0, AQDC=1.8)
    elif isi == 2:
        v.update(XAMT=oxmin3, SAMT=0.0, BP=1.0, SMIN=0.0, OXMIN=oxmin3, FIS=0.9, AQDC=1.8)
    else:
        v.update(XAMT=oxmin4, SAMT=0.0, SMIN=0.0, OXMIN=oxmin4, FIS=1.0, AQDC=0.8)
    v["VOLSW"] = v["DLAYR1"] * sw1 * 1.0e5
    v["VOLOX"] = oxlt * sw1 * 1.0e5
    if oxspec < 1.0e-10:
        oxspec = 0.0
    if (sspec - oxspec) < v["SMIN"]:
        oxspec = sspec - v["SMIN"]
        sspec = v["SMIN"]
        oxspec = max(oxspec, v["OXMIN"])
    else:
        sspec = sspec - oxspec
    v["OXC"] = oxspec * v["OXFAC"]
    v["SPPM"] = sspec * v["FAC1"]
    v["OXSPP"] = (oxspec - v["OXMIN"]) * v["FIS"]
    v["OXSC"] = v["OXSPP"] / v["VOLOX"] * 1.0e6 if v["VOLOX"] > 0.0 else 0.0
    if oxspec < 1.0e-6:
        v["OXSPP"] = 0.0
    v["BPS"] = 1.0
    if isi == 3:
        v["OXMINC"] = 0.0
        v["SPPM"], v["SOILC"], v["BPS"], ibp = amtherm_t(
            v["SPPM"], bd1, surcec, 1, v["BPS"], v["OXMINC"], ibp
        )
        v["OXC"], v["OXSC"], v["BPOXL"], ibp = amtherm_t(
            v["OXC"], bd1, surcec, 2, v["BPOXL"], v["OXMINC"], ibp
        )
        v["BPS"] = min(v["BPOXL"], v["BPS"])
    v["SSPP"] = (sspec - v["SMIN"]) * v["FIS"]
    if v["SSPP"] < 1.0e-6:
        v["SSPP"] = 0.0
    if isi == 3:
        v["OXSPP"] = v["OXSC"] * v["VOLOX"] * 1.0e-6
        v["SSPP"] = v["SOILC"] * v["VOLSW"] * 1.0e-6
        if v["SSPP"] < 1.0e-6:
            v["SSPP"] = 0.0
    else:
        v["SOILC"] = v["SSPP"] / v["VOLSW"] * 1.0e6 if v["VOLSW"] > 0.0 else 0.0
    v["SOILC"] = max(v["SOILC"], 0.0)
    if v["OXSPP"] < 1.0e-6:
        v["OXSPP"] = 0.0
    v["DELX"] = v["DLAYR1"] * 0.5 - oxlt * 0.5
    v["DELC"] = v["SOILC"] - v["OXSC"]
    v["DE"] = v["AQDC"] * 1.0e-5 * math.sqrt(sw1) * sw1 / v["BPS"]
    if abs(v["DELC"]) > 1.0e-10 and abs(v["DE"]) > 1.0e-10:
        v["DIFFN"] = v["DELC"] / v["DELX"] * v["DE"] * 360.0 * 24.0 / float(ihday)
    else:
        v["DIFFN"] = 0.0
    if v["DIFFN"] < 1.0e-10:
        if (v["DIFFN"] + oxspec - v["OXMIN"]) < 1.0e-6:
            v["DIFFN"] = v["OXMIN"] - oxspec
    elif v["DIFFN"] > sspec - v["SMIN"]:
        v["DIFFN"] = sspec - v["SMIN"]
    sspec = sspec - v["DIFFN"]
    if (v["SMIN"] - sspec) > 1.0e-10:
        sspec = v["SMIN"]
    oxspec = oxspec + v["DIFFN"]
    if (v["OXMIN"] - oxspec) > 1.0e-10:
        oxspec = v["OXMIN"]
    v["OXC"] = oxspec * v["OXFAC"]
    sspec = sspec + oxspec
    v["SPPM"] = sspec * v["FAC1"]
    return oxspec, sspec, ibp, v


def random_call(rng: np.random.Generator, isi: int) -> dict[str, float | int]:
    """One EQUIL2 call: an oxidised layer of 0.05-0.5 cm in a top layer of 2-20 cm, pools from 0
    (and below 1e-10) to 60 kg ha-1, the oxidised layer richer or poorer than the rest."""
    dlayr1 = float(rng.uniform(2.0, 20.0))
    oxlt = float(rng.uniform(0.05, 0.5))
    sspec = float(rng.choice([0.0, 1e-12, rng.uniform(0.0, 2.0), rng.uniform(0.0, 60.0)]))
    oxspec = float(rng.choice([0.0, 1e-11, rng.uniform(0.0, 0.5) * sspec, rng.uniform(0.0, 3.0)]))
    oxmin = float(rng.choice([0.0, 0.0, 0.0, rng.uniform(0.0, 0.05)]))
    return dict(
        bd1=float(rng.uniform(0.9, 1.7)), surcec=float(rng.uniform(2.0, 45.0)), dlayr1=dlayr1,
        ihday=int(rng.choice([1, 12])), isi=isi, oxlt=oxlt, oxmin3=oxmin, oxmin4=oxmin,
        sw1=float(rng.uniform(0.03, 0.48)), ibp=int(rng.choice([0, 1])), oxspec=oxspec, sspec=sspec,
    )  # fmt: skip


_ARGS = ("bd1", "surcec", "dlayr1", "ihday", "oxlt", "oxmin3", "oxmin4", "sw1", "oxspec", "sspec")


@functools.cache
def _jitted(isi: int):
    return jax.jit(lambda ibp, *x: equil2(isi=isi, ibp=ibp, **dict(zip(_ARGS, x, strict=True))))


def _port(call: dict[str, float | int], dtype=jnp.float64):
    x = [jnp.asarray(call[k], dtype) for k in _ARGS]
    return _jitted(int(call["isi"]))(jnp.asarray(call["ibp"], jnp.int32), *x)


def _close(g: float, w: float, scale: float = 1.0) -> bool:
    return abs(g - w) <= 1e-12 * max(abs(w), scale * 1e-3) + 1e-300


@X64
def test_equil2_equals_the_transcription() -> None:
    rng = np.random.default_rng(0)
    bad: list[str] = []
    fresh = dict.fromkeys(EQUIL2_SAVED, 0.0)
    n_moved = 0
    for k in range(600):
        isi = (UREA, NITRATE, AMMONIUM)[k % 3]
        call = random_call(rng, isi)
        ox, ss, ibp, v = equil2_t(fresh, **call)  # type: ignore[arg-type]
        out = _port(call)
        scale = abs(float(call["sspec"])) + abs(float(call["oxspec"]))
        n_moved += v["DIFFN"] != 0.0
        if not (_close(float(out.oxspec), ox, scale) and _close(float(out.sspec), ss, scale)):
            bad.append(f"{k} isi={isi}: {float(out.oxspec)}, {float(out.sspec)} vs {ox}, {ss}")
        if int(out.ibp) != ibp:
            bad.append(f"{k}: IBP {int(out.ibp)} vs {ibp}")
        for name, got in out.locals.items():
            if not _close(float(got), v[name], abs(v[name]) + scale):
                bad.append(f"{k} isi={isi} {name}: {float(got)} vs {v[name]}")
    assert not bad, "\n".join(bad[:30])
    assert n_moved > 150, n_moved


def test_no_carry_without_flood() -> None:
    """The NaN frame and the fresh frame give the same outputs and written locals; the
    read-before-write names of the index are flood-only or written first without flood."""
    rng = np.random.default_rng(1)
    nan = dict.fromkeys(EQUIL2_SAVED, math.nan)
    fresh = dict.fromkeys(EQUIL2_SAVED, 0.0)
    for k in range(300):
        call = random_call(rng, (UREA, NITRATE, AMMONIUM)[k % 3])
        a = equil2_t(nan, **call)  # type: ignore[arg-type]
        b = equil2_t(fresh, **call)  # type: ignore[arg-type]
        assert a[:3] == b[:3], (k, a[:3], b[:3])
        written = {n for n in EQUIL2_SAVED if not math.isnan(a[3][n])}
        for n in written:
            assert a[3][n] == b[3][n], (k, n)
        assert set(EQUIL2_SAVED) - written <= FLOOD_ONLY | {"BP", "BPOXL", "OXMINC"}, (
            k,
            set(EQUIL2_SAVED) - written,
        )
    assert set(OXLAYER_CARRIED["EQUIL2"]) == set(EQUIL2_READ_BEFORE_WRITE)
    assert set(EQUIL2_READ_BEFORE_WRITE) <= set(EQUIL2_SAVED)


@pytest.mark.parametrize("dtype", [jnp.float32, pytest.param(jnp.float64, marks=X64)])
def test_finite_gradients_at_zero_ammonium(dtype) -> None:
    for isi in (AMMONIUM, NITRATE, UREA):
        for ox0, s0 in ((0.0, 0.0), (0.0, 3.0), (0.4, 0.0), (1e-7, 1e-7)):

            def f(oxspec, sspec, sw1, surcec):
                e = equil2(
                    bd1=jnp.asarray(1.3, dtype), surcec=surcec, dlayr1=jnp.asarray(5.0, dtype),
                    ihday=jnp.asarray(12.0, dtype), isi=isi, oxlt=jnp.asarray(0.3, dtype),  # noqa: B023
                    oxmin3=jnp.asarray(0.0, dtype), oxmin4=jnp.asarray(0.0, dtype), sw1=sw1,
                    ibp=jnp.asarray(0, jnp.int32), oxspec=oxspec, sspec=sspec,
                )  # fmt: skip
                return e.oxspec + 2.0 * e.sspec + e.locals["SOILC"]

            x = [jnp.asarray(v, dtype) for v in (ox0, s0, 0.2, 12.0)]
            g = jax.grad(f, argnums=(0, 1, 2, 3))(*x)
            assert all(bool(jnp.isfinite(v)) and v.dtype == dtype for v in g), (isi, ox0, s0, g)
