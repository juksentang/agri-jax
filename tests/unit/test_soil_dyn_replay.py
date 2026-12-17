"""The soil-dynamics slot's INTEGR row on the maize day and the record PS1 it writes, no data.

* A synthetic three-day season with a different soil record each day (the slot's daily series):
  the bucket's RATE reads the record of the day before (its own ``dlayr_yest`` after day *t* is the
  thickness of day *t - 1*), PS1 after day *t* is the row of day *t*, the ledger's storage is the
  water over today's thickness; the slot's ``bd``, ``dlayr`` and ``sat`` equal the record.
* A constant soil leaves the record as it was, bit for bit, in both forms: a day without a series
  (the record handed on) and a builder-made static run, whose entry writes the tiled row every day
  (PS1 after day 1, day 2 and the last day equals the initial record in every field, the formed
  ``KG2PPM`` and ``POROS`` included).
* A group that stacks a static and a replayed builder-made run compiles as one day and gives each
  run its own record.
* Calibration: ``with_soil`` writes the record and the series; a calibrated ``DUL``, ``SAT`` and
  ``CN`` reach the record of day 3 and of the last day with their gradient, and the bucket's soil
  water through it. The simulator, the record form, a kept replayed run beside a calibrated static
  one and the copies one at a time: ``tests/unit/test_soil_prop_calib.py``.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agrijax.core import run
from agrijax.core.runtime import run_sites
from agrijax.core.state import get_path
from agrijax.core.units import MM_PER_CM
from agrijax.models.day_dssat486 import SLOT, day_dssat486, day_processes
from agrijax.processes.soil_dyn import REPLAY_FORCING, SoilPropSeries
from agrijax.sites.dssat_free_run import FreeRunInputs, stack_trees

from . import test_calib_day_soil as synth
from . import test_day_dssat486 as td

pytestmark = [
    pytest.mark.skipif(not jax.config.jax_enable_x64, reason="the records are compared in float64"),
    pytest.mark.allow_skip(reason="float64 comparison, skipped in the float32 tier"),
]

FIELDS = ("dlayr", "ds", "ll", "dul", "sat", "swcn", "bd", "kg2ppm", "oc", "poros", "cn", "swcon")
SERIES = ("dlayr", "ds", "ll", "dul", "sat", "swcn", "bd", "oc", "cn", "swcon")


def _outputs(state, params, forcing_t):
    rec = get_path(state, "iface.soil_prop")
    out = {f"ps1_{k}": getattr(rec, k) for k in FIELDS}
    b = get_path(state, "soil_water")
    own = get_path(state, "soil_dyn")
    out.update(
        dlayr_yest=b.dlayr_yest,
        sw=b.sw,
        snow=b.snow,
        mulch_wat=b.mulch_wat,
        storage=get_path(state, "ledger.water").storage,
        sd_bd=own.bd,
        sd_dlayr=own.dlayr,
        sd_sat=own.sat,
    )
    return out


_MODEL = None


def _model():
    global _MODEL
    if _MODEL is None:
        day = day_dssat486(SLOT)
        _MODEL = day.compile(day_processes(SLOT), outputs=_outputs, check=True, exact_lags=True)
    return _MODEL


def _run(params, forcing, state):
    return jax.jit(lambda p, f, s: run(_model(), p, f, s, return_final=True))(params, forcing, state)


def _assert_record(out, t: int, rec, what: str) -> None:
    for k in FIELDS:
        got = np.asarray(out[f"ps1_{k}"])[t]
        np.testing.assert_array_equal(got, np.asarray(getattr(rec, k)), err_msg=f"{what}: {k} on day {t}")


# ----------------------------------------------------------------- a three-day synthetic season
N3 = 3


def _three_day_series(rec0) -> SoilPropSeries:
    """Three rows, each different from the initial record and from each other: a thinner top layer
    (so ``DS`` moves), a wetter layer 2, a denser top layer, another ``CN``."""
    rows = []
    for t in range(N3):
        f = 1.0 + 0.01 * (t + 1)
        dl = np.asarray(rec0.dlayr).copy()
        dl[0] = dl[0] / f
        dul = np.asarray(rec0.dul).copy()
        dul[1] = dul[1] * f
        bd = np.asarray(rec0.bd).copy()
        bd[0] = 1.3 * f
        rows.append(
            {
                "dlayr": dl,
                "ds": np.cumsum(dl),
                "ll": np.asarray(rec0.ll),
                "dul": dul,
                "sat": np.asarray(rec0.sat),
                "swcn": np.asarray(rec0.swcn),
                "bd": bd,
                "oc": np.asarray(rec0.oc),
                "cn": np.asarray(float(rec0.cn) - t - 1),
                "swcon": np.asarray(rec0.swcon),
            }
        )
    return SoilPropSeries(**{k: jnp.asarray(np.stack([r[k] for r in rows])) for k in SERIES})


def _sliced(tree, n: int):
    return jax.tree.map(lambda x: x[:n], tree)


def test_the_bucket_reads_yesterdays_record_and_todays_thickness() -> None:
    params, forcing, state = td._free_inputs()
    rec0 = get_path(state, "iface.soil_prop")
    series = _three_day_series(rec0)
    f = {**_sliced(forcing, N3), REPLAY_FORCING: series}
    final, out = _run(params, f, state)
    for t in range(N3):
        row = {k: np.asarray(getattr(series, k))[t] for k in SERIES}
        for k in SERIES:
            np.testing.assert_array_equal(np.asarray(out[f"ps1_{k}"])[t], row[k], err_msg=f"{k} {t}")
        # the bucket's RATE of day t read the record of day t - 1 (the initial one on day 0)
        yest = np.asarray(rec0.dlayr) if t == 0 else np.asarray(series.dlayr)[t - 1]
        np.testing.assert_array_equal(np.asarray(out["dlayr_yest"])[t], yest, err_msg=f"day {t}")
        # INTEGR and the ledger: today's thickness (the ledger's storage: profile, snow and mulch water)
        surface = (np.asarray(out["snow"])[t] + np.asarray(out["mulch_wat"])[t]) / MM_PER_CM
        np.testing.assert_allclose(
            np.asarray(out["storage"])[t],
            np.sum(np.asarray(out["sw"])[t] * row["dlayr"]) + surface,
            rtol=1e-14,
        )
        # the slot's own fields are the record it wrote
        for k in ("bd", "dlayr", "sat"):
            np.testing.assert_array_equal(np.asarray(out[f"sd_{k}"])[t], row[k], err_msg=f"slot {k} {t}")
    # the records differ from day to day, so the checks above are not vacuous
    assert not np.array_equal(np.asarray(series.dlayr)[0], np.asarray(rec0.dlayr))
    assert not np.array_equal(np.asarray(series.dlayr)[1], np.asarray(series.dlayr)[0])
    led = final["ledger"]["water"]
    assert np.isfinite(float(led.max_abs_residual))


def test_without_a_series_the_record_is_handed_on_bit_for_bit() -> None:
    params, forcing, state = td._free_inputs()
    rec0 = get_path(state, "iface.soil_prop")
    assert REPLAY_FORCING not in forcing
    _, out = _run(params, _sliced(forcing, N3), state)
    for t in range(N3):
        _assert_record(out, t, rec0, "no series")


# ----------------------------------------------------------------- builder-made runs
def _static() -> FreeRunInputs:
    x = synth._inputs(synth._profile())
    n = x.site.dlayr.shape[0]
    bd = np.linspace(1.35, 1.6, n)
    oc = np.linspace(1.2, 0.1, n)
    return dataclasses.replace(x, site=dataclasses.replace(x.site, bd=bd, oc=oc))


def _replayed(x: FreeRunInputs) -> FreeRunInputs:
    """``x`` with a SOILDYN replay: RATE rows and INTEGR rows of a soil whose top layer thins and
    whose DUL rises day by day (the INTEGR row of day t is the RATE row of day t + 1)."""
    st = x.site
    n_days = len(x.series["rain"])
    days = np.arange(n_days + 1, dtype=float)
    shrink = 1.0 / (1.0 + 0.002 * days)
    base = {"dlayr": st.dlayr, "ds": st.ds, "ll": st.ll, "dul": st.dul, "sat": st.sat, "swcn": st.swcn}
    rows = {
        k: np.broadcast_to(np.asarray(v, float), (n_days + 1, len(st.dlayr))).copy() for k, v in base.items()
    }
    rows["dlayr"][:, 0] = np.asarray(st.dlayr, float)[0] * shrink
    rows["ds"] = np.cumsum(rows["dlayr"], axis=1)
    rows["dul"][:, 0] = np.minimum(np.asarray(st.dul, float)[0] * (1.0 + 0.001 * days), np.asarray(st.sat)[0])
    rows["cn"] = np.full(n_days + 1, float(st.cn))
    rows["swcon"] = np.full(n_days + 1, float(st.swcon))
    r4 = lambda v: np.asarray(v, dtype=np.float32)  # noqa: E731
    series = dict(x.series)
    for k, v in rows.items():
        series[f"soil_{k}"] = r4(v[:-1])
        series[f"sd_{k}"] = r4(v[1:])
    return dataclasses.replace(x, soildyn=True, series=series)


def _trees(x: FreeRunInputs):
    p = x.params()
    return p, x.forcing(), x.state(p)


def _run_group(trees_list):
    out = run_sites(_model(), *(stack_trees(list(t)) for t in zip(*trees_list, strict=True)))
    return {k: np.asarray(v) for k, v in out.items()}


def test_a_builder_made_static_run_keeps_its_initial_record_bit_for_bit() -> None:
    x = _static()
    p, f, s = _trees(x)
    rec0 = get_path(s, "iface.soil_prop")
    assert float(np.max(np.asarray(rec0.kg2ppm))) > 0.0 and float(np.max(np.asarray(rec0.oc))) > 0.0
    out = _run_group([(p, f, s)])
    one = {k: v[0] for k, v in out.items()}
    last = one["ps1_dlayr"].shape[0] - 1
    for t in (0, 1, last):
        _assert_record(one, t, rec0, "static run")


def test_a_static_and_a_replayed_run_compile_as_one_group() -> None:
    xs = _static()
    xr = _replayed(xs)
    ts, tr = _trees(xs), _trees(xr)
    rec_s = get_path(ts[2], "iface.soil_prop")
    # the replayed run starts from its first RATE row (the static soil on its first day)
    np.testing.assert_array_equal(
        np.asarray(get_path(tr[2], "iface.soil_prop").dlayr), np.asarray(tr[1]["soil"].soil.dlayr)[0]
    )
    out = _run_group([ts, tr])
    last = out["ps1_dlayr"].shape[1] - 1
    for t in (0, 1, last):
        _assert_record({k: v[0] for k, v in out.items()}, t, rec_s, "static run in the group")
    series = tr[1][REPLAY_FORCING]
    for k in SERIES:
        np.testing.assert_array_equal(out[f"ps1_{k}"][1], np.asarray(getattr(series, k)), err_msg=k)
    for k in ("bd", "dlayr", "sat"):
        np.testing.assert_array_equal(out[f"sd_{k}"][1], out[f"ps1_{k}"][1], err_msg=k)
    assert not np.array_equal(out["ps1_dlayr"][1][-1], np.asarray(rec_s.dlayr))


# ----------------------------------------------------------------- calibration
def test_with_soil_writes_the_record_and_the_series() -> None:
    from agrijax.calib.day_soil import with_soil

    layers, surface = synth.PERTURBED[0]
    m = synth._layer_map()
    p, f, s = with_soil(
        *synth._trees(synth._inputs(synth._profile())), synth._soil_of(layers, surface), layers=m
    )
    bs = p["soil"].soil
    rec = get_path(s, "iface.soil_prop")
    series = f[REPLAY_FORCING]
    for k in ("dlayr", "ds", "ll", "dul", "sat", "swcn", "cn", "swcon"):
        np.testing.assert_array_equal(np.asarray(getattr(rec, k)), np.asarray(getattr(bs, k)), err_msg=k)
        day = np.asarray(getattr(series, k))
        assert np.all(day == np.asarray(getattr(bs, k))), k
    for k in ("bd", "dlayr", "sat"):
        np.testing.assert_array_equal(
            np.asarray(getattr(s["soil_dyn"], k)), np.asarray(getattr(rec, k)), err_msg=k
        )
    # the season runs on the written soil: the record of every day is the written one
    out = _run_group([(p, f, s)])
    one = {k: v[0] for k, v in out.items()}
    for t in (0, 1, one["ps1_dlayr"].shape[0] - 1):
        _assert_record(one, t, rec, "calibrated static run")


def test_calibrated_values_reach_the_record_and_the_bucket_with_their_gradient() -> None:
    from agrijax.calib.day_soil import with_soil

    x = synth._inputs(synth._profile())
    trees = synth._trees(x)
    m = synth._layer_map()
    base = synth._soil_of({k: synth.BASE[k] for k in ("SDUL", "SSAT")}, {"SLRO": synth.SURFACE["SLRO"]})
    model = _model()

    def season(soil):
        p, f, s = with_soil(*trees, soil, layers=m)
        return run(model, p, f, s)

    out = jax.jit(season)(base)
    last = np.asarray(out["ps1_dul"]).shape[0] - 1
    for t in (2, last):

        def rec_sum(soil, t=t):
            o = season(soil)
            return o["ps1_dul"][t].sum() + o["ps1_sat"][t].sum() + o["ps1_cn"][t]

        def sw(soil, t=t):
            return season(soil)["sw"][t].sum()

        g = jax.grad(rec_sum)(base)
        for k in ("dul", "sat", "cn"):
            v = np.asarray(g[k])
            assert np.all(np.isfinite(v)) and np.any(v != 0.0), (k, t)
        gs = jax.grad(sw)(base)
        assert np.any(np.asarray(gs["dul"]) != 0.0) and np.all(np.isfinite(np.asarray(gs["sat"]))), t


def test_the_replayed_poros_is_the_labelled_deviation_on_a_protection_day() -> None:
    """``POROS`` of the replayed record is formed from the record's ``SAT`` (after the reference's
    protection, ``SOILDYN.for:1383-1389``); the reference forms it from the ``SAT`` before
    (``:1379-1380``). Layer 1: ``1 - BD / 2.65 < DUL`` and the protection raised ``SAT`` from 0.41 to
    ``DUL + 0.01``: the two differ, as :data:`POROS_DEVIATION` states. Layer 2: ``1 - BD / 2.65 >=
    DUL``: equal."""
    from agrijax.core.process import Deviation
    from agrijax.processes.soil_dyn.kernels import porosity
    from agrijax.processes.soil_dyn.replay import POROS_DEVIATION, soil_record

    bd, dul = np.array([1.6, 1.3]), np.array([0.42, 0.30])
    sat_before, sat_after = np.array([0.41, 0.45]), np.array([0.43, 0.45])
    rec = soil_record(
        dlayr=np.array([10.0, 20.0]),
        ds=np.array([10.0, 30.0]),
        ll=np.array([0.2, 0.15]),
        dul=dul,
        sat=sat_after,
        swcn=np.array([1.0, 1.0]),
        bd=bd,
        oc=np.array([1.0, 0.5]),
        cn=70.0,
        swcon=0.5,
    )
    reference = np.asarray(porosity(jnp.asarray(bd), dul, sat_before, np.array([True, True])))
    got = np.asarray(rec.poros)
    assert got[0] == sat_after[0] and reference[0] == sat_before[0]
    assert got[1] == reference[1] == 1.0 - bd[1] / 2.65
    assert isinstance(POROS_DEVIATION, Deviation) and "1383-1389" in POROS_DEVIATION.what
