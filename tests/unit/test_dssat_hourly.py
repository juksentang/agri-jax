"""The hourly weather of DSSAT ``HMET`` (``agrijax.forcing.dssat_hourly``), no data.

Checked against a plain scalar transcription of ``Weather/HMET.for`` (``HMET``, ``HANG``, ``HTEMP``,
``HRAD``, ``FRACD``, ``HPAR``, ``HWIND``, ``VPSAT``, ``CALC_TDEW``) and ``Weather/SOLAR.for``
(``SOLAR``), written hour by hour as the Fortran reads, on synthetic days at both hemispheres:

* the host part (:func:`hourly_geometry`, float32) equals the transcription's weather-independent
  values bit for bit;
* the JAX part (:func:`dssat_hourly_weather`) equals the transcription to 1e-12 in float64 (the same
  float32 geometry) and to REAL*4 rounding in float32;
* its gradients with respect to the daily ``TMAX``, ``TMIN``, ``SRAD``, ``PAR``, ``TDEW`` and
  ``WINDSP`` equal central finite differences (1e-6 relative, float64) and are finite in float32;
* ``TGROAV`` equals the ``TAVG`` of :func:`agrijax.forcing.dssat_weather.hourly_mean_temperature`
  (the maize forcing, unchanged) bit for bit in float32 on CPU.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agrijax.forcing.dssat_hourly import (
    DEW_FROM_RHUM,
    DEW_FROM_TDEW,
    DEW_FROM_TMIN,
    dew_point_source,
    dssat_hourly_weather,
    hourly_geometry,
    tav_tamp_defaults,
)
from agrijax.forcing.dssat_weather import DSSAT486_WEATHER as W
from agrijax.forcing.dssat_weather import daylength486, hourly_mean_temperature
from agrijax.iface.surface import DssatHourlyWeather

pytestmark = pytest.mark.allow_skip(
    reason="the float64 cases need jax_enable_x64 (skipped in the float32 tier)"
)

F32 = np.float32
F32_REL = 2e-6
HOURLY = (
    "tairhr", "tgro", "radhr", "parhr", "frdifp", "frdifr", "azzon", "beta", "rhumhr", "windhr",
)  # fmt: skip
DAILY = ("tgroav", "tgrody", "par")
X64 = pytest.mark.skipif(not jax.config.jax_enable_x64, reason="float64 needs x64")


def _sin(x):
    return F32(math.sin(float(F32(x))))


def _cos(x):
    return F32(math.cos(float(F32(x))))


def _exp(x):
    return F32(math.exp(float(F32(x))))


def _asin(x):
    return F32(math.asin(float(F32(x))))


def _days(n: int = 24, seed: int = 0):
    rng = np.random.default_rng(seed)
    doy = rng.integers(1, 366, n)
    tmax = rng.uniform(4.0, 36.0, n).astype(F32)
    tmin = (tmax - rng.uniform(3.0, 16.0, n)).astype(F32)
    srad = rng.uniform(2.0, 29.0, n).astype(F32)
    par = np.where(rng.uniform(size=n) < 0.5, (srad * rng.uniform(1.8, 2.2, n)).astype(F32), np.nan)
    tdew = (tmin - rng.uniform(1.0, 5.0, n)).astype(F32)
    wind = rng.uniform(40.0, 400.0, n).astype(F32)
    return doy, tmax, tmin, srad, par.astype(F32), tdew, wind


def _geometry_ref(doy: int, xlat: float, refht: float, windht: float) -> dict:
    """``DAYLEN``, ``SOLAR`` and the weather-independent statements of ``HMET``'s hour loop, one
    day, float32, statement by statement."""
    pi = F32(3.14159)
    rad = F32(pi / F32(180.0))
    lat = F32(xlat)
    dec = F32(F32(-23.45) * _cos(F32(2.0) * pi * (F32(doy) + F32(10.0)) / F32(365.0)))
    soc = min(max(F32(math.tan(float(rad * dec)) * F32(math.tan(float(rad * lat)))), F32(-1.0)), F32(1.0))
    dayl = F32(F32(12.0) + F32(24.0) * _asin(soc) / pi)
    dayl = min(max(dayl, F32(0.0)), F32(24.0))
    snup = F32(F32(12.0) - dayl / F32(2.0))
    sndn = F32(F32(12.0) + dayl / F32(2.0))
    # SOLAR
    ssin = F32(_sin(rad * dec) * _sin(rad * lat))
    ccos = F32(_cos(rad * dec) * _cos(rad * lat))
    socs = min(max(F32(ssin / ccos), F32(-1.0)), F32(1.0))
    sq = F32(math.sqrt(float(F32(F32(1.0) - socs * socs))))
    dsinb = F32(F32(3600.0) * (dayl * ssin + F32(24.0) / pi * ccos * sq))
    s0d = F32(F32(1368.0) * dsinb)
    sclear = F32(F32(0.77) * s0d * F32(1.0e-6))
    isinb = F32(
        F32(3600.0)
        * (
            dayl * (ssin + F32(0.4) * (ssin * ssin + F32(0.5) * (ccos * ccos)))
            + F32(24.0) / pi * ccos * (F32(1.0) + F32(1.5) * F32(0.4) * ssin) * sq
        )
    )
    # HTEMP day terms
    a, b, c = F32(2.0), F32(2.2), F32(1.0)
    tmn = F32(snup + c)
    tmx = F32(tmn + dayl / F32(2.0) + a)
    sin_sunset = _sin(F32(F32(0.5) * pi) * (sndn - tmn) / (tmx - tmn))
    hdecay = F32(F32(24.0) + c - dayl)
    wratio = F32(math.pow(float(F32(F32(refht) / F32(windht))), float(F32(0.2))))
    wden = F32(F32(0.3) + (F32(1.0) - F32(0.3)) * dayl / F32(48.0))
    hours = []
    for h in range(1, 25):
        hs = F32(F32(h) * F32(F32(24.0) / F32(24)))
        hangl = F32((hs - F32(12.0)) * pi / F32(12.0))
        betas = min(max(F32(ssin + ccos * _cos(hangl)), F32(-1.0)), F32(1.0))
        beta = _asin(betas)
        sinas = min(max(F32(_cos(rad * dec) * _sin(hangl) / _cos(beta)), F32(-1.0)), F32(1.0))
        azzon = F32(_asin(sinas) / rad)
        beta = F32(beta / rad)
        if beta > F32(1.0e-4):
            beta = max(beta, F32(1.0))
        sun = hs > snup and hs < sndn
        sinb = _sin(rad * beta)
        warm = hs >= snup + c and hs <= sndn
        if warm:
            sin_day, decay = _sin(F32(F32(0.5) * pi) * (hs - tmn) / (tmx - tmn)), None
        else:
            t = F32(F32(24.0) + hs - sndn) if hs < snup + c else F32(hs - sndn)
            sin_day, decay = None, _exp(F32(-b * t / hdecay))
        sin_wind = _sin(F32(F32(2.0) * pi * (hs - snup) / (sndn - snup) + F32(1.5) * pi)) if sun else F32(0.0)
        hours.append(
            {
                "azzon": azzon, "beta": beta, "sun": sun, "warm": warm,
                "daytime": F32(h) >= snup and F32(h) <= sndn, "sin_day": sin_day, "night_decay": decay,
                "rad_shape": F32(sinb * (F32(1.0) + F32(0.4) * sinb)), "s0": F32(F32(1368.0) * sinb),
                "cos90b": _cos(rad * (F32(90.0) - beta)), "cosb": _cos(rad * beta), "sin_wind": sin_wind,
            }
        )  # fmt: skip
    return {
        "dayl": dayl, "snup": snup, "sndn": sndn, "isinb": isinb, "sclear": sclear,
        "sin_sunset": sin_sunset, "exp_b": _exp(-b), "wind_ratio": wratio, "wind_den": wden, "hours": hours,
    }  # fmt: skip


def _hmet_ref(g: dict, tmax, tmin, srad, par, tdew, windsp, dt) -> dict:
    """``HMET``'s weather-dependent statements, one day, in precision ``dt`` (the float32 geometry
    ``g`` read into it)."""
    x = lambda v: dt(v)  # noqa: E731
    tmax, tmin, srad, tdew, windsp = x(tmax), x(tmin), x(srad), x(tdew), x(windsp)
    par = x(-1.0) if not np.isfinite(par) else x(par)
    one = x(1.0)
    eb = x(g["exp_b"])
    tsndn = tmin + (tmax - tmin) * x(g["sin_sunset"])
    tmini = (tmin - tsndn * eb) / (one - eb)
    sclear = x(g["sclear"])
    clouds = min(max(one - srad / sclear, x(0.0)), one) if sclear > 0 else x(0.0)
    windav = windsp / x(86.4) * x(g["wind_ratio"])
    wmax = windav / x(g["wind_den"])

    def vpsat(t):
        return x(610.78) * dt(math.exp(float(x(17.269) * t / (t + x(237.30)))))

    out = {k: [] for k in HOURLY}
    tavg, tday, nday = x(0.0), x(0.0), 0
    for hr in g["hours"]:
        if hr["warm"]:
            tair = tmin + (tmax - tmin) * x(hr["sin_day"])
        else:
            tair = tmini + (tsndn - tmini) * x(hr["night_decay"])
        rhum = min(vpsat(tdew) / vpsat(tair) * x(100.0), x(100.0))
        if hr["sun"]:
            radhr = x(hr["rad_shape"]) * srad * x(1.0e6) / x(g["isinb"])
            amtrh = radhr / x(hr["s0"])
            frdfh = (
                min(x(0.156) + x(0.86) / (one + dt(math.exp(float(x(11.1) * (amtrh - x(0.53)))))), one)
                if amtrh < 5.0
                else x(0.156)
            )
            sdf = radhr * frdfh
            # the squared and cubed cosines are host-side float32 values (weather independent)
            c90, cb = hr["cos90b"], hr["cosb"]
            corr = (one - clouds) * x(F32(c90 * c90)) * x(F32(cb * cb * cb))
            sdf = sdf / (one + corr)
            frdifr = sdf / radhr if radhr > 0 else x(0.0)
            frdifp = (one + x(0.3) * (one - clouds)) * frdifr
            frdifr, frdifp = min(max(frdifr, x(0.0)), one), min(max(frdifp, x(0.0)), one)
            if par > 1.0e-4:
                parhr = radhr * par / srad
            else:
                parhr = radhr * ((x(0.43) + x(0.12) * dt(math.exp(float(-srad / x(2.8))))) * x(4.6))
            windhr = wmax * x(0.3) + (one - x(0.3)) * wmax / x(2.0) * (one + x(hr["sin_wind"]))
        else:
            radhr, frdifr, frdifp, parhr, windhr = x(0.0), one, one, x(0.0), wmax * x(0.3)
        tavg = tavg + tair
        if hr["daytime"]:
            tday, nday = tday + tair, nday + 1
        for k, v in (
            ("tairhr", tair), ("tgro", tair), ("radhr", radhr), ("parhr", parhr), ("frdifp", frdifp),
            ("frdifr", frdifr), ("azzon", x(hr["azzon"])), ("beta", x(hr["beta"])), ("rhumhr", rhum),
            ("windhr", windhr),
        ):  # fmt: skip
            out[k].append(v)
    res = {k: np.asarray(v, dtype=dt) for k, v in out.items()}
    res["tgroav"] = tavg / x(24.0)
    res["tgrody"] = tday / x(nday)
    res["par"] = x(2.0) * srad if par <= 0 else par
    return res


SITES = [(42.03, 1.5, 3.0), (-33.93, None, None)]


@pytest.mark.parametrize("xlat,refht,windht", SITES)
def test_host_part_is_the_reference_arithmetic(xlat, refht, windht) -> None:
    doy, *_ = _days()
    geo = hourly_geometry(doy, xlat, refht, windht)
    sun = daylength486(doy, np.float32(xlat), W)
    assert np.array_equal(geo.dayl, sun.dayl)
    for i, d in enumerate(doy):
        r = _geometry_ref(int(d), xlat, refht or 1.5, windht or 2.0)
        for k in ("dayl", "snup", "sndn", "isinb", "sclear", "sin_sunset", "wind_den"):
            assert np.asarray(getattr(geo, k))[i] == r[k], (k, d)
        assert geo.exp_b == r["exp_b"] and geo.wind_ratio == r["wind_ratio"]
        for h, hr in enumerate(r["hours"]):
            for k in ("azzon", "beta", "rad_shape", "s0", "sin_wind"):
                assert geo.__getattribute__(k)[i, h] == hr[k], (k, d, h + 1)
            assert geo.cos90b_sq[i, h] == F32(hr["cos90b"] * hr["cos90b"])
            assert geo.cosb_cube[i, h] == F32(hr["cosb"] * hr["cosb"] * hr["cosb"])
            for k in ("sun", "warm", "daytime"):
                assert bool(getattr(geo, k)[i, h]) == hr[k], (k, d, h + 1)
            if hr["warm"]:
                assert geo.sin_day[i, h] == hr["sin_day"]
            else:
                assert geo.night_decay[i, h] == hr["night_decay"]
        assert geo.nday[i] == sum(hr["daytime"] for hr in r["hours"])


def _run(dtype, xlat=42.03, refht=1.5, windht=3.0, n=24):
    doy, tx, tn, sr, par, td, wd = _days(n)
    geo = hourly_geometry(doy, xlat, refht, windht)
    a = lambda v: jnp.asarray(v, dtype)  # noqa: E731
    out = dssat_hourly_weather(geo, a(tx), a(tn), a(sr), a(par), a(td), a(wd))
    refs = []
    for i, d in enumerate(doy):
        g = _geometry_ref(int(d), xlat, refht, windht)
        refs.append(_hmet_ref(g, tx[i], tn[i], sr[i], par[i], td[i], wd[i], np.dtype(dtype).type))
    return out, refs


def test_shapes_and_record() -> None:
    out, _ = _run(jnp.float32, n=5)
    assert isinstance(out, DssatHourlyWeather)
    for k in HOURLY:
        assert getattr(out, k).shape == (5, 24) and getattr(out, k).dtype == jnp.float32, k
    for k in DAILY:
        assert getattr(out, k).shape == (5,), k
    assert np.all(np.asarray(out.frdifr) <= 1.0) and np.all(np.asarray(out.rhumhr) <= 100.0)


@X64
@pytest.mark.parametrize("xlat,refht,windht", [(42.03, 1.5, 3.0), (-33.93, 1.5, 2.0)])
def test_jax_part_float64(xlat, refht, windht) -> None:
    out, refs = _run(jnp.float64, xlat, refht, windht)
    for k in HOURLY + DAILY:
        got = np.asarray(getattr(out, k))
        want = np.stack([np.asarray(r[k]) for r in refs])
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-10, err_msg=k)


def test_jax_part_float32() -> None:
    out, refs = _run(jnp.float32)
    for k in HOURLY + DAILY:
        got = np.asarray(getattr(out, k), dtype=np.float64)
        want = np.stack([np.asarray(r[k], dtype=np.float64) for r in refs])
        scale = np.max(np.abs(want)) or 1.0
        ulp = float(np.spacing(F32(scale)))
        # a few REAL*4 roundings: XLA's float32 exp is not the correctly rounded one
        np.testing.assert_allclose(got, want, rtol=4 * F32_REL, atol=4 * ulp, err_msg=k)


def test_tgroav_is_the_maize_tavg() -> None:
    doy, tx, tn, *_ = _days(200, seed=3)
    for xlat in (42.03, -33.93, 0.0):
        geo = hourly_geometry(doy, xlat)
        out = dssat_hourly_weather(geo, tx, tn, tx, tx, tn, tx)  # only TMAX / TMIN reach TGROAV
        tavg = hourly_mean_temperature(tx, tn, daylength486(doy, np.float32(xlat), W), W)
        got = np.asarray(out.tgroav)
        if jax.default_backend() == "cpu":
            assert np.array_equal(got, tavg), np.max(np.abs(got - tavg))
        else:  # GPU float32 division is not correctly rounded (core/grad.py _divide)
            np.testing.assert_allclose(got, tavg, rtol=2 * F32_REL)


def test_dew_point_sources() -> None:
    src = dew_point_source([12.0, np.nan, -99.0, np.nan], [np.nan, 60.0, 0.0, np.nan])
    assert src.tolist() == [DEW_FROM_TDEW, DEW_FROM_RHUM, DEW_FROM_TMIN, DEW_FROM_TMIN]
    geo = hourly_geometry([180, 180, 180, 180], 42.0)
    tx, tn = np.full(4, 30.0, F32), np.full(4, 15.0, F32)
    out = dssat_hourly_weather(
        geo, tx, tn, np.full(4, 20.0, F32), np.full(4, np.nan, F32), np.asarray([12.0, 0, 0, 0], F32),
        np.full(4, 150.0, F32), rhum=np.asarray([np.nan, 60.0, 0, 0], F32), dew_source=src,
    )  # fmt: skip
    rh = np.asarray(out.rhumhr)
    # TDEW = TMIN: saturated at the daily minimum; CALC_TDEW(TMIN, 60 %): 60 % at TMIN
    assert np.all(rh[2] <= 100.0) and np.isclose(rh[2].max(), 100.0 * _vp(15.0) / _vp(_coldest(out, 2)))
    assert np.isclose(rh[1].max(), 0.6 * 100.0 * _vp(15.0) / _vp(_coldest(out, 1)), rtol=1e-4)


def _vp(t):
    return 610.78 * math.exp(17.269 * t / (t + 237.30))


def _coldest(out, i):
    return float(np.min(np.asarray(out.tairhr)[i]))


# ------------------------------------------------------------------------ gradients
INPUTS = ("tmax", "tmin", "srad", "par", "tdew", "windsp")


def _loss_fn(geo, n):
    w = jnp.linspace(0.5, 1.5, n * 24).reshape(n, 24)

    def loss(x):
        out = dssat_hourly_weather(geo, *(x[k] for k in INPUTS))
        s = 0.0
        for k in HOURLY:
            if k in ("azzon", "beta"):
                continue
            s = s + jnp.sum(w * getattr(out, k)) / jnp.size(w)
        return s + jnp.sum(out.tgroav + out.tgrody + out.par)

    return loss


def _inputs(dtype, n=6):
    doy, tx, tn, sr, par, td, wd = _days(n, seed=7)
    par = (sr * 2.05).astype(F32)  # a PAR on every day: the PAR path is differentiable in PAR
    x = {k: jnp.asarray(v, dtype) for k, v in zip(INPUTS, (tx, tn, sr, par, td, wd), strict=True)}
    return hourly_geometry(doy, 40.0, 1.5, 2.5), x


@X64
@pytest.mark.parametrize("name", INPUTS)
def test_gradients_equal_central_differences(name) -> None:
    geo, x = _inputs(jnp.float64)
    loss = _loss_fn(geo, x["tmax"].shape[0])
    g = jax.grad(loss)(x)[name]
    rng = np.random.default_rng(11)
    v = jnp.asarray(rng.normal(size=x[name].shape))
    h = 1e-6 * float(jnp.max(jnp.abs(x[name])))
    up = {**x, name: x[name] + h * v}
    dn = {**x, name: x[name] - h * v}
    fd = (loss(up) - loss(dn)) / (2 * h)
    ad = float(jnp.vdot(g, v))
    assert ad == pytest.approx(float(fd), rel=1e-6, abs=1e-9), (name, ad, float(fd))


def test_gradients_finite_float32() -> None:
    geo, x = _inputs(jnp.float32)
    g = jax.grad(_loss_fn(geo, x["tmax"].shape[0]))(x)
    for k in INPUTS:
        assert bool(jnp.all(jnp.isfinite(g[k]))), k
        assert float(jnp.max(jnp.abs(g[k]))) > 0.0, k


def test_polar_days_stay_finite() -> None:
    doy = np.asarray([172, 355])
    geo = hourly_geometry(doy, 78.0)
    a = lambda v: jnp.asarray(v, jnp.float32)  # noqa: E731

    def f(tx):
        return dssat_hourly_weather(
            geo, tx, a([0.0, -20.0]), a([20.0, 0.5]), a([-99.0, -99.0]), a([-5.0, -30.0]), a([100.0, 100.0])
        )

    out = f(a([8.0, -10.0]))
    for k in HOURLY + DAILY:
        assert bool(jnp.all(jnp.isfinite(getattr(out, k)))), k
    g = jax.grad(lambda tx: jnp.sum(f(tx).tairhr) + jnp.sum(f(tx).rhumhr))(a([8.0, -10.0]))
    assert bool(jnp.all(jnp.isfinite(g)))


def test_tav_tamp_defaults_as_ipwth() -> None:
    """IPWTH_alt.for:460-475: a header TAV / TAMP that is missing or <= 0 becomes 20 / 5 degC."""
    assert tav_tamp_defaults(None, None) == (20.0, 5.0)
    assert tav_tamp_defaults(0.0, -99.0) == (20.0, 5.0)
    assert tav_tamp_defaults(12.5, 8.25) == (12.5, 8.25)
