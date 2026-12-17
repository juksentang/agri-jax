"""The calibration reaches the soil record PS1 in every copy and in both forms, no data.

The copies of the day's soil after the bucket moved onto PS1: the parameters and the morning state,
the season's first record (``iface.soil_prop`` of the state), the soil-dynamics slot's daily series
of a builder-made run (``forcing["soil_dyn"]``, the record the slot writes at its INTEGR row), and
the bucket forcing's RATE-phase row (``forcing["soil"].soil``, read by the readers that have not
moved yet).

* **Record form** (a day without a series, the record handed on): a changed ``DUL``, ``SAT`` and
  ``CN`` in the first record change the bucket's drainage, runoff and storage, with a finite,
  non-zero gradient.
* **Series form** (a builder-made run of 45 days, soil tiled): after ``with_soil`` PS1 holds the six
  written quantities and the formed ``POROS`` at the end of day 1, day 3 and the last day; the
  bucket's outputs of day 3 and of the last day differ from the uncalibrated run's, and the last
  day's have a finite, non-zero gradient with respect to each calibrated value.
* **The simulator** (``DaySimulator``, its ``set_soil`` and ``patch_forcing``): every day's series
  row and forcing row hold the written values; the quantities the space does not write stay the
  run's own, bit for bit.
* **A mixed group**: a replayed run (a series that changes over the days) kept by the identity map
  beside a calibrated static run, in one group and one program: the kept run's series in the
  program's forcing is its own on every day, bit for bit, and its outputs are those of the run alone;
  the calibrated run's series holds the written values on day 3 and its outputs are those of the run
  calibrated alone. PS1 is checked by a **reconstruction**, not read from the program: the
  simulator's program exposes its forcing (the ``forcing_hook``) but not its state, so each sample's
  forcing is captured as the program patched it and the day is run again on it, outside the
  program, from the run's own morning state (the kept run) or the host-calibrated one
  (``with_soil``, the calibrated run); that run's PS1 (every field, ``kg2ppm`` and ``poros``
  included) is compared. It shows the PS1 the program's forcing produces, not the record held in the
  program's own state.
* **One copy alone** (the interim of the readers' move): the first record alone acts on the first
  day's RATE and is replaced by the series row at the first INTEGR; the series alone leaves the
  first day's RATE as it was and acts from the second day on; the bucket forcing's row alone moves
  the soil evaporation (a reader not moved yet) and neither PS1 nor the first day's RATE.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agrijax.core import run
from agrijax.core.state import get_path, set_path
from agrijax.models.day_dssat486 import SLOT, day_dssat486, day_outputs, day_processes
from agrijax.processes.soil_dyn import REPLAY_FORCING, porosity, soil_record

from . import test_calib_blocks as cb
from . import test_calib_day_soil as synth
from . import test_day_dssat486 as td
from . import test_soil_dyn_replay as rp

pytestmark = [
    pytest.mark.skipif(not jax.config.jax_enable_x64, reason="the copies are compared in float64"),
    pytest.mark.allow_skip(reason="float64 comparison, skipped in the float32 tier"),
]

WRITTEN = ("ll", "dul", "sat", "swcn", "cn", "swcon")
BUCKET = ("drain", "runoff", "storage")


_DAY_OUTPUTS = day_outputs(SLOT)


def _outputs(state, params, forcing_t):
    base = _DAY_OUTPUTS(state, params, forcing_t)
    rec = get_path(state, "iface.soil_prop")
    flux = get_path(state, "soil_water").flux
    out = {f"ps1_{k}": getattr(rec, k) for k in (*WRITTEN, "poros", "bd", "dlayr")}
    out.update(
        drain=flux.drain,
        runoff=flux.runoff,
        swdelts=flux.swdelts,
        storage=get_path(state, "ledger.water").storage,
        es=base["es"],
    )
    return out


_MODEL = None


def _model():
    global _MODEL
    if _MODEL is None:
        _MODEL = day_dssat486(SLOT).compile(
            day_processes(SLOT), outputs=_outputs, check=True, exact_lags=True
        )
    return _MODEL


def _cum(out):
    """The bucket's outputs as season totals up to each day (drainage and runoff summed)."""
    return {
        "drain": jnp.cumsum(out["drain"]),
        "runoff": jnp.cumsum(out["runoff"]),
        "storage": out["storage"],
    }


# ----------------------------------------------------------------- record form
def _with_record(state, dul_f, sat_f, cn):
    rec = get_path(state, "iface.soil_prop")
    new = soil_record(
        dlayr=rec.dlayr,
        ds=rec.ds,
        ll=rec.ll,
        dul=rec.dul * dul_f,
        sat=rec.sat * sat_f,
        swcn=rec.swcn,
        bd=rec.bd,
        oc=rec.oc,
        cn=cn,
        swcon=rec.swcon,
    )
    return set_path(state, "iface.soil_prop", new)


def test_record_form_the_bucket_reads_the_calibrated_record_with_its_gradient() -> None:
    params, forcing, state = td._free_inputs()
    assert REPLAY_FORCING not in forcing and forcing["soil"].soil is None
    cn0 = get_path(state, "iface.soil_prop").cn
    model = _model()

    def season(v):
        out = run(model, params, forcing, _with_record(state, v[0], v[1], v[2]))
        return _cum(out)

    v0 = jnp.asarray([1.0, 1.0, float(cn0)])
    v1 = jnp.asarray([0.9, 1.05, float(cn0) + 8.0])
    a, b = jax.jit(season)(v0), jax.jit(season)(v1)
    for k in BUCKET:
        assert not np.array_equal(np.asarray(a[k]), np.asarray(b[k])), k
    # the record was handed on: PS1 after the last day is the calibrated first record
    out = jax.jit(lambda: run(model, params, forcing, _with_record(state, 0.9, 1.05, float(cn0) + 8.0)))()
    np.testing.assert_allclose(np.asarray(out["ps1_cn"])[-1], float(cn0) + 8.0, rtol=0, atol=0)
    for k in BUCKET:
        g = np.asarray(jax.jit(jax.grad(lambda v, k=k: season(v)[k][-1]))(v1))
        assert np.all(np.isfinite(g)), (k, g)
        assert np.all(g != 0.0), (k, g)


# ----------------------------------------------------------------- series form
def test_series_form_ps1_holds_the_written_soil_and_the_bucket_follows_it() -> None:
    from agrijax.calib.day_soil import with_soil

    x = synth._inputs(synth._profile())
    trees = synth._trees(x)
    m = synth._layer_map()
    base = synth._soil_of({k: synth.BASE[k] for k in ("SDUL", "SSAT")}, {"SLRO": synth.SURFACE["SLRO"]})
    moved = synth._soil_of(
        {
            "SDUL": [v * 0.85 for v in synth.BASE["SDUL"]],
            "SSAT": [v * 1.1 for v in synth.BASE["SSAT"]],
        },
        {"SLRO": synth.SURFACE["SLRO"] + 15.0},
    )
    model = _model()

    def season(soil):
        p, f, s = with_soil(*trees, soil, layers=m)
        return run(model, p, f, s)

    out0 = jax.jit(lambda: run(model, *trees))()
    out1 = jax.jit(season)(moved)
    p1, _, s1 = with_soil(*trees, moved, layers=m)
    bs = p1["soil"].soil
    rec = get_path(s1, "iface.soil_prop")
    last = np.asarray(out1["ps1_dul"]).shape[0] - 1
    assert last + 1 == synth.N_DAYS
    for t in (0, 2, last):
        for k in WRITTEN:
            np.testing.assert_array_equal(
                np.asarray(out1[f"ps1_{k}"])[t], np.asarray(getattr(bs, k)), err_msg=f"{k} day {t + 1}"
            )
        np.testing.assert_array_equal(
            np.asarray(out1["ps1_poros"])[t],
            np.asarray(porosity(rec.bd, bs.dul, bs.sat, rec.dlayr > 0.0)),
            err_msg=f"poros day {t + 1}",
        )
    c0, c1 = _cum(out0), _cum(out1)
    for k in BUCKET:
        a0, a1 = np.asarray(c0[k]), np.asarray(c1[k])
        wet = np.flatnonzero((a0 != 0.0) | (a1 != 0.0))  # the flux can be zero in the season's first days
        assert wet.size, k
        for t in (wet[0], last):
            assert a0[t] != a1[t], (k, t)
        g = jax.jit(jax.grad(lambda soil, k=k: _cum(season(soil))[k][-1]))(base)
        for q in ("dul", "sat", "cn"):
            v = np.asarray(g[q])
            assert np.all(np.isfinite(v)) and np.any(v != 0.0), (k, q)


# ----------------------------------------------------------------- the simulator
def _site_a():
    from agrijax.calib.day_soil import sol_layer_map

    prof = synth._profile()
    run_a = dataclasses.replace(synth._inputs(prof, synth.IC), key="SYNTH_t01")
    return run_a, sol_layer_map(prof, "2", synth.IC, soildyn=False)


def _recorded_days(sim, g, theta, tid):
    """Every day's forcing of the group's program after ``patch_forcing``: ``{t: (series, row)}``."""
    seen: dict[int, tuple] = {}

    def keep(t, sd, row):
        seen[int(t)] = (jax.tree.map(np.asarray, sd), jax.tree.map(np.asarray, row))

    def hook(f_t, t, tid_):
        jax.debug.callback(keep, t, f_t[REPLAY_FORCING], f_t["soil"].soil)
        return f_t

    fn = sim._sim_fn(g, forcing_hook=hook)
    jax.block_until_ready(fn(sim.inputs[g], sim.tables[g], jnp.asarray(theta), jnp.asarray(tid, jnp.int32)))
    jax.effects_barrier()
    assert sorted(seen) == list(range(sim.n_days[g]))
    return seen


def _captured_forcing(sim, g, theta, tid):
    """Each sample's whole forcing as the group's program runs it (after ``patch_forcing``):
    ``[forcing tree [T, ...] of sample s]``."""
    seen: dict[int, object] = {}

    def keep(t, f):
        seen[int(t)] = jax.tree.map(np.asarray, f)

    def hook(f_t, t, tid_):
        jax.debug.callback(keep, t, f_t)
        return f_t

    fn = sim._sim_fn(g, forcing_hook=hook)
    jax.block_until_ready(fn(sim.inputs[g], sim.tables[g], jnp.asarray(theta), jnp.asarray(tid, jnp.int32)))
    jax.effects_barrier()
    days = [seen[t] for t in range(sim.n_days[g])]
    return [
        jax.tree.map(lambda *xs, s=s: jnp.asarray(np.stack([x[s] for x in xs])), *days)
        for s in range(len(tid))
    ]


_PS1_MODELS: dict = {}


def _ps1_days(mesev, params, forcing, state):
    """PS1 (``iface.soil_prop``, every field, the derived ``kg2ppm`` and ``poros`` included) at the
    end of every day of a run of the day with the group's configuration."""
    if mesev not in _PS1_MODELS:
        _PS1_MODELS[mesev] = day_dssat486(SLOT).compile(
            day_processes(SLOT, mesev=mesev), outputs=rp._outputs, check=True, exact_lags=True
        )
    model = _PS1_MODELS[mesev]
    out = jax.jit(lambda p, f, s: run(model, p, f, s))(params, forcing, state)
    return {k: np.asarray(out[f"ps1_{k}"]) for k in rp.FIELDS}


def _written_forcing(run_x, m, sp, soil_th, n):
    """The forcing of ``with_soil`` on the host for the space ``sp`` at ``soil_th``."""
    from agrijax.calib.day_soil import with_soil

    soil = {k: jnp.asarray(v) for k, v in m.values().items()}
    paths = {s.path for s in sp.specs}
    written = {k: v for k, v in sp.apply(soil, jnp.asarray(soil_th)).items() if k in paths}
    p = run_x.params()
    return with_soil(p, run_x.forcing(n), run_x.state(p), written, layers=m)[1]


def test_the_simulator_writes_the_series_and_the_row_of_every_day() -> None:
    from agrijax.calib.ceres import ceres_space
    from agrijax.calib.dssat_day import CUL_ORDER, DaySimulator
    from agrijax.calib.space import ParamBlocks

    run_a, m = _site_a()
    sp = cb._site_space("A", m)
    blocks = ParamBlocks(ceres_space(CUL_ORDER), {"A": sp})
    sim = DaySimulator(
        [run_a],
        [cb._entries(run_a)],
        space=blocks,
        sites=["A"],
        soil=[m],
        pad_days=cb.PAD,
        readout=cb.READOUT,
    )
    (g,) = sim.groups
    plan = sim.plans[g]
    written = [k for k in WRITTEN if k in plan.soil]
    kept = [k for k in WRITTEN if k not in plan.soil]
    assert written and kept, (written, kept)
    soil_th = cb._site_theta(sp, m, 1.3)
    th = np.concatenate([cb._cultivar(run_a), soil_th])[None]
    seen = _recorded_days(sim, g, th, [0])
    n = sim.n_days[g]
    want = _written_forcing(run_a, m, sp, soil_th, n)
    orig = run_a.forcing(n)
    for t, (sd, row) in seen.items():
        for k in written:
            for name, got, ref in (
                ("series", sd, want[REPLAY_FORCING]),
                ("row", row, want["soil"].soil),
            ):
                np.testing.assert_allclose(
                    np.asarray(getattr(got, k))[0],
                    np.asarray(getattr(ref, k))[t],
                    rtol=1e-12,
                    atol=1e-12,
                    err_msg=f"{name} {k} day {t}",
                )
            assert not np.array_equal(
                np.asarray(getattr(sd, k))[0], np.asarray(getattr(orig[REPLAY_FORCING], k))[t]
            ), (k, t)
        for k in (*kept, "dlayr", "ds"):
            np.testing.assert_array_equal(
                np.asarray(getattr(sd, k))[0], np.asarray(getattr(orig[REPLAY_FORCING], k))[t], err_msg=k
            )


def test_a_kept_replayed_run_beside_a_calibrated_static_run_in_one_program() -> None:
    from agrijax.calib.ceres import ceres_space
    from agrijax.calib.dssat_day import CUL_ORDER, DaySimulator
    from agrijax.calib.space import ParamBlocks, ParamSpace

    run_a, m = _site_a()
    run_r = dataclasses.replace(rp._replayed(run_a), key="SYNTH_t09")
    sp = cb._site_space("A", m)
    blocks = ParamBlocks(ceres_space(CUL_ORDER), {"A": sp, "R": ParamSpace([])})
    ents = [cb._entries(run_a), cb._entries(run_r)]
    sim = DaySimulator(
        [run_a, run_r],
        ents,
        space=blocks,
        sites=["A", "R"],
        soil=[m, None],
        pad_days=cb.PAD,
        readout=cb.READOUT,
    )
    assert len(sim.groups) == 1
    (g,) = sim.groups
    pub = cb._cultivar(run_a)
    th_a = cb._site_theta(sp, m, 1.3)
    th = np.asarray(blocks.join(pub, {"A": th_a, "R": np.zeros(0)}))
    y = sim(np.stack([th, th]), np.asarray([0, 1]))
    # the kept run: its series is its own on every day, bit for bit (the record PS1 the slot writes)
    seen = _recorded_days(sim, g, np.stack([th, th]), [0, 1])
    n = sim.n_days[g]
    own = run_r.forcing(n)[REPLAY_FORCING]
    assert not np.array_equal(np.asarray(own.dlayr)[0], np.asarray(own.dlayr)[-1])  # the series changes
    for t, (sd, _) in seen.items():
        for k in (*WRITTEN, "dlayr", "ds", "bd", "oc"):
            np.testing.assert_array_equal(
                np.asarray(getattr(sd, k))[1], np.asarray(getattr(own, k))[t], err_msg=f"kept {k} {t}"
            )
    # the calibrated run: the written values on day 3
    want = _written_forcing(run_a, m, sp, th_a, n)[REPLAY_FORCING]
    for k in WRITTEN:
        np.testing.assert_allclose(
            np.asarray(getattr(seen[2][0], k))[0], np.asarray(getattr(want, k))[2], rtol=1e-12, atol=1e-12
        )
    # PS1, reconstructed (the program exposes its forcing, not its state): the day run again outside
    # the program on each sample's forcing as the program patched it. The kept run's record is its
    # own on every day, bit for bit (every field, kg2ppm and poros included); the calibrated run's,
    # started from the host-calibrated state, holds the written values on day 3 and equals the
    # record of the run calibrated on the host
    f_a, f_r = _captured_forcing(sim, g, np.stack([th, th]), [0, 1])
    pr = run_r.params()
    ps1_r = _ps1_days(g[1], pr, f_r, run_r.state(pr))
    alone_r = _ps1_days(g[1], pr, run_r.forcing(n), run_r.state(pr))
    for k in rp.FIELDS:
        np.testing.assert_array_equal(ps1_r[k], alone_r[k], err_msg=f"kept PS1 {k}")
    for k in rp.SERIES:
        np.testing.assert_array_equal(ps1_r[k], np.asarray(getattr(own, k)), err_msg=f"kept PS1 {k} row")
    from agrijax.calib.day_soil import with_soil

    soil = {k: jnp.asarray(v) for k, v in m.values().items()}
    paths = {s.path for s in sp.specs}
    written = {k: v for k, v in sp.apply(soil, jnp.asarray(th_a)).items() if k in paths}
    pa = run_a.params()
    p_w, f_w, s_w = with_soil(pa, run_a.forcing(n), run_a.state(pa), written, layers=m)
    ps1_a = _ps1_days(g[1], p_w, f_a, s_w)
    host_a = _ps1_days(g[1], p_w, f_w, s_w)
    for k in rp.FIELDS:
        np.testing.assert_allclose(
            ps1_a[k][2], host_a[k][2], rtol=1e-12, atol=1e-12, err_msg=f"calibrated PS1 {k}"
        )
    for k in WRITTEN:
        np.testing.assert_allclose(
            ps1_a[k][2],
            np.asarray(getattr(want, k))[2],
            rtol=1e-12,
            atol=1e-12,
            err_msg=f"calibrated PS1 {k} row",
        )
    # the outputs of each run are those of the run alone (two programs: the last bits may differ)
    y_r = DaySimulator([run_r], [ents[1]], pad_days=cb.PAD, readout=cb.READOUT)(
        pub[None], np.zeros(1, np.int64)
    )
    np.testing.assert_allclose(y[1, : len(ents[1])], y_r[0, : len(ents[1])], rtol=1e-12, atol=1e-12)
    sim_a = DaySimulator(
        [run_a],
        [ents[0]],
        space=ParamBlocks(ceres_space(CUL_ORDER), {"A": sp}),
        sites=["A"],
        soil=[m],
        pad_days=cb.PAD,
        readout=cb.READOUT,
    )
    y_a = sim_a(np.concatenate([pub, th_a])[None], np.zeros(1, np.int64))
    np.testing.assert_allclose(y[0, : len(ents[0])], y_a[0, : len(ents[0])], rtol=1e-12, atol=1e-12)


# ----------------------------------------------------------------- one copy alone
def test_one_copy_alone_acts_where_the_interim_reads_it() -> None:
    x = synth._inputs(synth._profile())
    p, f, s = synth._trees(x)
    model = _model()
    go = jax.jit(lambda pp, ff, ss: run(model, pp, ff, ss))
    base = go(p, f, s)
    rec = get_path(s, "iface.soil_prop")
    lower = 0.8
    # (1) the first record alone: the first day's RATE moves; the first INTEGR writes the series row
    s1 = set_path(s, "iface.soil_prop", rec.replace(dul=rec.dul * lower))
    o1 = go(p, f, s1)
    assert not np.array_equal(np.asarray(o1["swdelts"])[0], np.asarray(base["swdelts"])[0])
    for k in WRITTEN:
        np.testing.assert_array_equal(
            np.asarray(o1[f"ps1_{k}"])[0], np.asarray(base[f"ps1_{k}"])[0], err_msg=k
        )
    # (2) the series alone: the first day's RATE as it was, PS1 the new row, the second day on moves
    sd = f[REPLAY_FORCING]
    f2 = {**f, REPLAY_FORCING: sd.replace(dul=sd.dul * lower)}
    o2 = go(p, f2, s)
    for k in ("swdelts", "drain", "runoff"):
        np.testing.assert_array_equal(np.asarray(o2[k])[0], np.asarray(base[k])[0], err_msg=k)
    np.testing.assert_array_equal(np.asarray(o2["ps1_dul"])[0], np.asarray(sd.dul)[0] * lower)
    assert not np.array_equal(np.asarray(o2["swdelts"])[1:], np.asarray(base["swdelts"])[1:])
    # (3) the bucket forcing's row alone: the soil evaporation moves, PS1 and the first RATE do not
    row = f["soil"].soil
    f3 = {**f, "soil": f["soil"].replace(soil=row.replace(dul=row.dul * lower, ll=row.ll * lower))}
    o3 = go(p, f3, s)
    for k in WRITTEN:
        np.testing.assert_array_equal(np.asarray(o3[f"ps1_{k}"]), np.asarray(base[f"ps1_{k}"]), err_msg=k)
    np.testing.assert_array_equal(np.asarray(o3["swdelts"])[0], np.asarray(base["swdelts"])[0])
    assert not np.array_equal(np.asarray(o3["es"]), np.asarray(base["es"]))
