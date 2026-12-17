"""DSSAT ``STEMP`` / ``SOILT`` (``agrijax.processes.soil_heat``), no data.

Synthetic seasons on five DSSAT layers and a padded one, against a plain scalar transcription of
``SPAM/STEMP.for`` (season initialisation with its eight ``SOILT`` calls, then the daily RATE, the
``SAVE``d ``TDL`` included), in both precisions:

* the layer and surface temperatures and the carried ``TMA``, ``ATOT``, ``TDL`` equal the
  transcription (float64 1e-12 apart from a rounding step at a ``NINT`` boundary; float32 to a print
  step of ``ST``), for ``METMP = D`` (default) and ``R``, water on and off;
* ``TMA`` rolls: yesterday's buffer moves down one day and the new first entry is today's value to
  4 decimals; ``ATOT`` is its sum;
* water off: ``PESW`` comes from the ``DUL`` profile (the soil water does not matter) with the
  reference's ``TDL``, which grows by ``sum DUL DLAYR`` every day;
* gradients with respect to the soil, the site and the weather are finite in both precisions and,
  with the rounding traced as the identity (:func:`agrijax.core.grad.unrounded`), equal central
  finite differences;
* the process binds under the reserved namespace ``soil_heat`` without a ``BindingError`` and its
  record is the DSSAT-layer one (P14's ``SoilTemperature`` declares the RZWQM2 nodes, so an overlay
  of P14 on the DSSAT layers is refused by the record check).
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agrijax.core.grad import unrounded
from agrijax.core.ports import bind, compose
from agrijax.core.state import get_path
from agrijax.iface.contract import record_problems
from agrijax.iface.contract.spec import PortSpec, _f
from agrijax.iface.surface import DssatSoilTemperature, SoilAlbedo, SoilTemperature
from agrijax.processes.soil_heat import (
    SoilTempParams,
    SoilTempState,
    SoilTempWeather,
    stemp_dssat486,
    stemp_initial,
)

pytestmark = pytest.mark.allow_skip(
    reason="the float64 cases need jax_enable_x64 (skipped in the float32 tier)"
)

X64 = pytest.mark.skipif(not jax.config.jax_enable_x64, reason="float64 needs x64")
DTYPES = [jnp.float32, pytest.param(jnp.float64, marks=X64)]
N_DAYS = 40
DLAYR = np.array([5.0, 10.0, 15.0, 30.0, 30.0, 0.0])
DS = np.where(DLAYR > 0, np.cumsum(DLAYR), 0.0)  # a padded layer has no depth


def _soil(seed: int = 0):
    rng = np.random.default_rng(seed)
    nl, real = DLAYR.shape[0], DLAYR > 0
    ll = np.where(real, rng.uniform(0.05, 0.12, nl), 0.0)
    dul = np.where(real, ll + rng.uniform(0.1, 0.2, nl), 0.0)
    bd = np.where(real, rng.uniform(1.2, 1.6, nl), 0.0)
    return ll, dul, bd


def _weather(n: int = N_DAYS, seed: int = 1, start: int = 100):
    rng = np.random.default_rng(seed)
    tmax = 18.0 + 8.0 * np.sin(np.arange(n) / 9.0) + rng.uniform(-2, 2, n)
    tavg = tmax - rng.uniform(5.0, 9.0, n)
    srad = rng.uniform(5.0, 26.0, n)
    return {"doy": start + np.arange(n), "srad": srad, "tmax": tmax, "tavg": tavg}


def _sw_series(ll, dul, n: int = N_DAYS, seed: int = 2):
    rng = np.random.default_rng(seed)
    f = np.clip(0.6 + 0.3 * np.sin(np.arange(n)[:, None] / 6.0 + rng.uniform(0, 3, ll.shape[0])), 0.05, 1.0)
    return np.where(DLAYR > 0, ll + f * (dul - ll), 0.0)


def _nint(x: float) -> float:
    return float(math.trunc(x) + (math.copysign(1.0, x) if abs(x - math.trunc(x)) >= 0.5 else 0.0))


def _reference(ll, dul, bd, sw0, sws, wx, msalb, *, xlat, tav, tamp, water, method):
    """``STEMP`` as the Fortran reads, in Python floats: SEASINIT on day 0 (the simulation start),
    then RATE on every later day."""
    nl = int(np.sum(DLAYR > 0))
    ds = [float(v) for v in DS[:nl]]
    hday = 20.0 if xlat < 0 else 200.0
    dli = [ds[0]] + [ds[i] - ds[i - 1] for i in range(1, nl)]
    dsmid, cum = [], 0.0
    tbd = tll = tsw = tdl = 0.0
    for i in range(nl):
        dsmid.append(cum + dli[i] * 5.0)
        cum += dli[i] * 10.0
        tbd += bd[i] * dli[i]
        tll += ll[i] * dli[i]
        tsw += sw0[i] * dli[i]
        tdl += dul[i] * dli[i]
    cumdpt = cum

    def terms(tbd_):
        abd = tbd_ / ds[nl - 1]
        fx = abd / (abd + 686.0 * math.exp(-5.63 * abd))
        dp = 1000.0 + 2500.0 * fx
        return dp, 0.356 - 0.144 * abd, math.log(500.0 / dp)

    def soilt(tma, atot, pesw, dp, ww, b, d):
        alx = (float(wx["doy"][d]) - hday) * 0.0174
        atot -= tma[4]
        tma = [tma[0], *tma[:4]]
        if method == "D":
            t1 = float(wx["tavg"][d])
        else:
            tv, tx, sr = float(wx["tavg"][d]), float(wx["tmax"][d]), float(wx["srad"][d])
            t1 = (1.0 - msalb) * (tv + (tx - tv) * math.sqrt(sr * 0.03)) + msalb * tma[0]
        tma[0] = _nint(t1 * 10000.0) / 10000.0
        atot += tma[0]
        wc = max(0.01, pesw) / (ww * cumdpt) * 10.0
        dd = math.exp(b * ((1.0 - wc) / (1.0 + wc)) ** 2) * dp
        ta = tav + tamp * math.cos(alx) / 2.0
        dt = atot / 5.0 - ta
        st = []
        for i in range(nl):
            zd = -dsmid[i] / dd
            st.append(_nint((tav + (tamp / 2.0 * math.cos(alx + zd) + dt) * math.exp(zd)) * 1000.0) / 1000.0)
        return tma, atot, st, tav + (tamp / 2.0 * math.cos(alx) + dt), pesw

    dp, ww, b = terms(tbd)
    pesw = max(0.0, (tsw if water else tdl) - tll)
    tma = [_nint(float(wx["tavg"][0]) * 10000.0) / 10000.0] * 5
    atot = tma[0] * 5.0
    for _ in range(8):
        tma, atot, st, srf, _ = soilt(tma, atot, pesw, dp, ww, b, 0)
    out = {
        "init_st": st,
        "init_srf": srf,
        "init_tma": tma,
        "st": [],
        "srf": [],
        "tma": [],
        "atot": [],
        "tdl": [],
    }
    out["pesw"] = []
    for d in range(1, len(wx["doy"])):
        tbd = tll = tsw = 0.0
        for i in range(nl):
            tbd += bd[i] * DLAYR[i]
            tdl += dul[i] * DLAYR[i]
            tll += ll[i] * DLAYR[i]
            tsw += sws[d][i] * DLAYR[i]
        dp, ww, b = terms(tbd)
        pesw = max(0.0, (tsw if water else tdl) - tll)
        tma, atot, st, srf, _ = soilt(tma, atot, pesw, dp, ww, b, d)
        for k, v in (
            ("st", st),
            ("srf", srf),
            ("tma", list(tma)),
            ("atot", atot),
            ("tdl", tdl),
            ("pesw", pesw),
        ):
            out[k].append(v)
    return out


def _setup(dtype, *, water=True, method="D", xlat=42.0, seed=0):
    ll, dul, bd = _soil(seed)
    wx = _weather()
    sws = _sw_series(ll, dul)
    a = lambda x: jnp.asarray(np.asarray(x, dtype=float), dtype)  # noqa: E731
    params = SoilTempParams(
        ds=a(DS), dlayr=a(DLAYR), bd=a(bd), ll=a(ll), dul=a(dul), xlat=a(xlat), tav=a(11.0),
        tamp=a(22.0), water=water, method=method,
    )  # fmt: skip
    forcing = SoilTempWeather(doy=a(wx["doy"]), srad=a(wx["srad"]), tmax=a(wx["tmax"]), tavg=a(wx["tavg"]))
    return ll, dul, bd, wx, sws, params, forcing, a


def _day(f: SoilTempWeather, t: int) -> SoilTempWeather:
    return jax.tree.map(lambda x: x[t], f)


def _season(params, forcing, sws, msalb, a):
    """The initialisation on day 0 (the simulation start), then the process on every later day (SW
    from the series)."""
    own, rec = stemp_initial(params, a(sws[0]), a(msalb), _day(forcing, 0))
    alb = SoilAlbedo(msalb=a(msalb), swalb=a(msalb))
    s = SoilTempState(
        tma=own.tma,
        atot=own.atot,
        tdl=own.tdl,
        dsmid=own.dsmid,
        cumdpt=own.cumdpt,
        sw=a(sws[0]),
        albedo=alb,
        soil_temp=rec,
    )
    step = jax.jit(stemp_dssat486)
    out = []
    for t in range(1, forcing.doy.shape[0]):
        s = step(s.replace(sw=a(sws[t])), params, _day(forcing, t))
        out.append(s)
    return own, rec, out


CONFIGS = [
    {"water": True, "method": "D"},
    {"water": True, "method": "R"},
    {"water": False, "method": "D"},
    {"water": True, "method": "D", "xlat": -33.9},
]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda c: "-".join(f"{k}={v}" for k, v in c.items()))
def test_season_equals_the_transcription(dtype, cfg) -> None:
    ll, dul, bd, wx, sws, params, forcing, a = _setup(dtype, **cfg)
    msalb = 0.16
    _, rec, out = _season(params, forcing, sws, msalb, a)
    nl = int(np.sum(DLAYR > 0))
    ref = _reference(
        ll, dul, bd, sws[0], sws, wx, msalb, xlat=cfg.get("xlat", 42.0), tav=11.0, tamp=22.0,
        water=cfg["water"], method=cfg["method"],
    )  # fmt: skip
    f64 = dtype == jnp.float64
    step = 1.0e-3  # one print step of ST (NINT(x 1000) / 1000)
    st_rtol, st_atol = (1e-12, step + 1e-9) if f64 else (1e-5, step + 1e-4)
    np.testing.assert_allclose(np.asarray(rec.st)[:nl], ref["init_st"], rtol=st_rtol, atol=st_atol)
    st = np.stack([np.asarray(s.soil_temp.st) for s in out])
    np.testing.assert_allclose(st[:, :nl], np.asarray(ref["st"]), rtol=st_rtol, atol=st_atol)
    # off a rounding boundary the float64 values agree exactly; count the boundary days
    if f64:
        assert np.mean(np.abs(st[:, :nl] - np.asarray(ref["st"])) < 1e-9) > 0.99
    assert np.all(st[:, nl:] == 0.0)  # padded layer
    rtol, atol = (1e-12, 1e-9) if f64 else (1e-5, 2e-4)
    np.testing.assert_allclose([float(s.soil_temp.srftemp) for s in out], ref["srf"], rtol=rtol, atol=atol)
    np.testing.assert_allclose(
        np.stack([np.asarray(s.tma) for s in out]), np.asarray(ref["tma"]), rtol=rtol, atol=atol
    )
    np.testing.assert_allclose([float(s.atot) for s in out], ref["atot"], rtol=rtol, atol=atol)
    np.testing.assert_allclose([float(s.tdl) for s in out], ref["tdl"], rtol=1e-12 if f64 else 1e-5)


@pytest.mark.parametrize("dtype", DTYPES)
def test_tma_rolls(dtype) -> None:
    *_, sws, params, forcing, a = _setup(dtype)
    own, _, out = _season(params, forcing, sws, 0.16, a)
    prev = own.tma
    for t, s in enumerate(out, start=1):
        tma = np.asarray(s.tma)
        assert np.array_equal(tma[1:], np.asarray(prev)[:-1]), t
        want = np.round(np.asarray(forcing.tavg[t], dtype=np.float64) * 1e4) / 1e4
        assert tma[0] == pytest.approx(want, abs=1e-4 if dtype == jnp.float32 else 1e-12)
        assert float(s.atot) == pytest.approx(float(np.sum(tma.astype(np.float64))), rel=1e-6)
        prev = s.tma
    # the initial buffer: five copies of the start day's TAVG to 4 decimals, rolled 8 times
    assert np.unique(np.asarray(own.tma)).size == 1


@pytest.mark.parametrize("dtype", DTYPES)
def test_water_off_reads_the_dul_profile(dtype) -> None:
    _, dul, _, _, sws, params, forcing, a = _setup(dtype, water=False)
    _, _, out = _season(params, forcing, sws, 0.16, a)
    wet = np.where(DLAYR > 0, dul, 0.0)[None, :].repeat(N_DAYS, axis=0)
    _, _, out_wet = _season(params, forcing, wet, 0.16, a)
    for s, w in zip(out, out_wet, strict=True):
        assert np.array_equal(np.asarray(s.soil_temp.st), np.asarray(w.soil_temp.st))
    tdl0 = float(np.sum(dul * DLAYR))
    np.testing.assert_allclose(
        [float(s.tdl) for s in out],
        tdl0 * (np.arange(N_DAYS - 1) + 2.0),
        rtol=1e-5 if dtype == jnp.float32 else 1e-12,
    )
    # with water on the soil water matters
    *_, params_on, _, _ = _setup(dtype, water=True)
    _, _, on = _season(params_on, forcing, sws, 0.16, a)
    _, _, on_wet = _season(params_on, forcing, wet, 0.16, a)
    assert any(
        not np.array_equal(np.asarray(s.soil_temp.st), np.asarray(w.soil_temp.st))
        for s, w in zip(on, on_wet, strict=True)
    )


def _loss(params, forcing, sw, msalb):
    own, rec = stemp_initial(params, sw, msalb, _day(forcing, 0))
    alb = SoilAlbedo(msalb=msalb, swalb=msalb)
    s = SoilTempState(
        tma=own.tma,
        atot=own.atot,
        tdl=own.tdl,
        dsmid=own.dsmid,
        cumdpt=own.cumdpt,
        sw=sw,
        albedo=alb,
        soil_temp=rec,
    )

    def body(s, ft):
        s = stemp_dssat486(s, params, ft)
        return s, jnp.sum(s.soil_temp.st) + s.soil_temp.srftemp

    _, ys = jax.lax.scan(body, s, jax.tree.map(lambda x: x[1:], forcing))
    return jnp.sum(ys)


WRT = ("bd", "dul", "ll", "tav", "tamp")


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("method", ["D", "R"])
def test_gradients_finite(dtype, method) -> None:
    for water in (True, False):
        *_, sws, params, forcing, a = _setup(dtype, water=water, method=method)
        sw = a(sws[0])
        g = jax.grad(_loss, argnums=(0, 1, 2, 3))(params, forcing, sw, a(0.16))
        gp, gf, gsw, galb = g
        for k in WRT:
            v = np.asarray(getattr(gp, k))
            assert np.all(np.isfinite(v)), (k, water)
        for k in ("srad", "tmax", "tavg"):
            assert np.all(np.isfinite(np.asarray(getattr(gf, k)))), k
        assert np.all(np.isfinite(np.asarray(gsw))) and np.isfinite(float(galb))
        assert float(jnp.max(jnp.abs(gf.tavg))) > 0.0
        if water:
            assert float(jnp.max(jnp.abs(gsw))) > 0.0


@X64
@pytest.mark.parametrize("name", (*WRT, "tavg", "sw"))
def test_unrounded_gradients_equal_central_differences(name) -> None:
    *_, sws, params, forcing, a = _setup(jnp.float64, method="R")
    sw, msalb = a(sws[0]), a(0.16)

    def f(x):
        if name == "tavg":
            return _loss(params, forcing.replace(tavg=x), sw, msalb)
        if name == "sw":
            return _loss(params, forcing, x, msalb)
        return _loss(params.replace(**{name: x}), forcing, sw, msalb)

    x0 = {"tavg": forcing.tavg, "sw": sw}[name] if name in ("tavg", "sw") else getattr(params, name)
    with unrounded():
        g = jax.grad(f)(x0)
        rng = np.random.default_rng(5)
        mask = np.asarray(x0) != 0.0 if name in ("bd", "dul", "ll", "sw") else np.ones(np.shape(x0), bool)
        v = jnp.asarray(rng.normal(size=np.shape(x0)) * mask)
        h = 1e-6 * max(float(jnp.max(jnp.abs(x0))), 1.0)
        fd = (f(x0 + h * v) - f(x0 - h * v)) / (2 * h)
    assert float(jnp.vdot(g, v)) == pytest.approx(float(fd), rel=1e-6, abs=1e-8)


def test_binds_under_soil_heat() -> None:
    *_, sws, params, forcing, a = _setup(jnp.float32)
    own, rec = stemp_initial(params, a(sws[0]), a(0.16), _day(forcing, 0))
    entry = bind(
        stemp_dssat486,
        own="soil_heat",
        ports={"sw": "soil_water.theta", "albedo": "iface.soil_albedo", "soil_temp": "iface.soil_temp_dssat"},
        params="stemp",
        forcing="stemp",
        name="soil_heat.stemp",
    )
    assert entry.name == "soil_heat.stemp"
    state = compose(
        {
            "soil_heat": own,
            "soil_water.theta": a(sws[0]),
            "iface.soil_albedo": SoilAlbedo.constant(0.16, jnp.float32),
            "iface.soil_temp_dssat": rec,
        }
    )
    # the first day after the start (day 0 again would be the spin-up's fixed point)
    new = jax.jit(entry)(state, {"stemp": params}, {"stemp": _day(forcing, 1)})
    out = get_path(new, "iface.soil_temp_dssat")
    assert isinstance(out, DssatSoilTemperature) and out.st.shape == (DLAYR.shape[0],)
    assert not np.array_equal(np.asarray(out.st), np.asarray(rec.st))
    assert np.array_equal(np.asarray(get_path(new, "soil_water.theta")), np.asarray(sws[0], np.float32))


def test_dssat_layer_record_and_the_p14_overlay() -> None:
    fields = (("st", _f("degC", "n_layer", grid="dssat_layers")), ("srftemp", _f("degC")))
    spec = lambda rec, names: PortSpec(  # noqa: E731
        id="PC3", path="iface.soil_temp_dssat", record=rec, fields=names, producers=("soil_heat.stemp",),
        consumers=("crops.{slot}.phenology",), time="same_day", default="DssatSoilTemperature.constant",
    )  # fmt: skip
    assert record_problems(spec(DssatSoilTemperature, fields)) == []
    overlay = (("t", _f("degC", "n_layer", grid="dssat_layers")), ("t_surface", _f("degC")))
    problems = record_problems(spec(SoilTemperature, overlay))
    assert any("grid 'rzwqm2_nodes'" in p for p in problems) and any("dims" in p for p in problems)


@pytest.mark.parametrize("dtype", DTYPES)
def test_the_days_soil_replaces_the_static_soil(dtype) -> None:
    """The day's ``SOILPROP``: with a soil forcing ``STEMP`` RATE reads it, without one the static
    soil of the parameters. A forcing soil equal to the static one gives the same season bit for bit;
    a changed soil gives the season of parameters built from that soil (the initialisation, on the
    initial soil, is the same in both)."""
    from agrijax.processes.soil_heat.stemp import SoilTempDaySoil

    ll, dul, bd, _wx, sws, params, forcing, a = _setup(dtype)
    n = forcing.doy.shape[0]
    tile = lambda x: jnp.broadcast_to(jnp.asarray(x, dtype), (n, DLAYR.size))  # noqa: E731
    same = SoilTempDaySoil(ds=tile(DS), dlayr=tile(DLAYR), bd=tile(bd), ll=tile(ll), dul=tile(dul))
    _, _, static = _season(params, forcing, sws, 0.16, a)
    _, _, forced = _season(params, forcing.replace(soil=same), sws, 0.16, a)
    for x, y in zip(static, forced, strict=True):
        assert np.array_equal(np.asarray(x.soil_temp.st), np.asarray(y.soil_temp.st))
        assert np.array_equal(np.asarray(x.tdl), np.asarray(y.tdl))
    # a denser, wetter-limit soil on every day after the initialisation
    bd2, ll2, dul2 = bd * 1.1, ll * 0.9, dul * 1.05
    other = SoilTempDaySoil(ds=tile(DS), dlayr=tile(DLAYR), bd=tile(bd2), ll=tile(ll2), dul=tile(dul2))
    _, _, changed = _season(params, forcing.replace(soil=other), sws, 0.16, a)
    own, rec = stemp_initial(params, a(sws[0]), a(0.16), _day(forcing, 0))
    p2 = params.replace(bd=a(bd2), ll=a(ll2), dul=a(dul2))
    s = SoilTempState(
        tma=own.tma, atot=own.atot, tdl=own.tdl, dsmid=own.dsmid, cumdpt=own.cumdpt, sw=a(sws[0]),
        albedo=SoilAlbedo(msalb=a(0.16), swalb=a(0.16)), soil_temp=rec,
    )  # fmt: skip
    step = jax.jit(stemp_dssat486)
    for t in range(1, n):
        s = step(s.replace(sw=a(sws[t])), p2, _day(forcing, t))
        assert np.array_equal(np.asarray(s.soil_temp.st), np.asarray(changed[t - 1].soil_temp.st)), t
    assert not np.array_equal(np.asarray(changed[-1].soil_temp.st), np.asarray(static[-1].soil_temp.st))


def test_tdl_accumulates_layer_by_layer_in_float32() -> None:
    """The carried ``TDL`` adds ``DUL(L) * DLAYR(L)`` one layer at a time onto the ``SAVE``d sum,
    in the reference's REAL*4 order (``STEMP.for:164, 217``): bit for bit a sequential float32 loop,
    including a padded layer, on carried sums as large as a season's; adding the day's sum at once
    rounds differently on some of them, so the check tells the two orders apart."""
    from agrijax.processes.soil_heat.stemp import _accumulate

    rng = np.random.default_rng(7)
    n = 512
    start = rng.uniform(0.0, 5.0e4, n).astype(np.float32)
    terms = (rng.uniform(0.1, 0.5, (n, DLAYR.shape[0])) * DLAYR).astype(np.float32)
    want = start.copy()
    for k in range(terms.shape[1]):
        want = (want + terms[:, k]).astype(np.float32)
    got = np.asarray(_accumulate(jnp.asarray(start), jnp.asarray(terms)))
    assert got.dtype == np.float32
    np.testing.assert_array_equal(got, want)
    at_once = (start + terms.sum(axis=-1, dtype=np.float32)).astype(np.float32)
    assert np.any(at_once != want)
