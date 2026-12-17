"""The kernels and processes of the soil-dynamics slot (DSSAT-CSM v4.8.6.0 ``SOILDYN`` without tillage),
data-free, in float32 and (with x64) float64.

* A NumPy mirror of the reference, written statement by statement from
  ``Soil/SoilUtilities/SOILDYN.for`` (first call :1026-1049, the organic-matter block :1073-1157,
  INTEGR :1200-1409 without tillage) with a loop over the layers, in the precision of the inputs:
  the processes, run op by op over a few chained days of a synthetic soil, equal it bit for bit in
  float32 (``REAL*4``) and in float64.
* Every branch on its own: the ``dSOM < 0.01`` reset (the threshold itself in the update branch), a
  coarse and a fine layer, the four ``BD`` limits, the ``MEINF`` switch off, the two protections of
  INTEGR (``SAT = DUL + 0.01``, ``LL = DUL - 0.01``) with ``POROS`` on the ``SAT`` of before them,
  padded layers (0 in every field).
* Gradients: finite on both sides of every select (each branch above), at the limits and at the
  padded layers, with respect to the inputs and to every coefficient; ``real4`` (the ``REAL*4``
  store of the record) a no-op in float32 and a rounding to binary32 values in float64.
* ``AGRI_JAX_CHECK=1``: the two processes change only their declared writes, eagerly and under
  ``jax.jit``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agrijax.processes.soil_dyn import (
    SOILDYN_COEFFICIENTS,
    SoilDynParams,
    SomMass,
    SomPending,
    bd_mixture,
    first_call,
    initial,
    layer_depths,
    soil_update,
    soildyn_integr,
    soildyn_som_rate,
    som_block,
    som_percent,
    som_rate_pending,
)
from agrijax.processes.soil_dyn.process import INTEGR_WRITES, SOM_RATE_WRITES

C = SOILDYN_COEFFICIENTS
DLAYR = np.array([5.0, 10.0, 15.0, 15.0, 30.0, 30.0, 45.0, 0.0, 0.0])
N = DLAYR.size
ACT = DLAYR > 0.0
NL = int(ACT.sum())
COARSE = np.array([True, False, True, False, False, True, False, False, False])


def _dtypes() -> list:
    return [jnp.float32, jnp.float64] if jax.config.read("jax_enable_x64") else [jnp.float32]


def _np_t(dtype) -> type:
    return np.float32 if dtype == jnp.float32 else np.float64


def _baseline(rng: np.random.Generator) -> dict[str, np.ndarray]:
    L = lambda x: np.where(ACT, x, 0.0)  # noqa: E731
    bd = L(rng.uniform(1.15, 1.6, N))
    ll = L(rng.uniform(0.06, 0.14, N))
    dul = L(ll + rng.uniform(0.1, 0.2, N))
    sat = L(dul + rng.uniform(0.06, 0.15, N))
    return dict(
        dlayr_init=DLAYR.copy(), ds_init=L(np.cumsum(DLAYR)), ll_init=ll, dul_init=dul, sat_init=sat,
        swcn_init=L(rng.uniform(0.2, 3.0, N)), bd_init=bd, oc_init=L(np.linspace(1.5, 0.1, N)),
    )  # fmt: skip


def _params(base: dict[str, np.ndarray], dtype, meinf: str = "R", real4: bool = False) -> SoilDynParams:
    a = lambda x: jnp.asarray(x, dtype)  # noqa: E731
    return SoilDynParams(
        **{k: a(v) for k, v in base.items()}, cn_init=a(75.0), swcon=a(0.5), coarse=jnp.asarray(COARSE),
        meinf=meinf, real4=real4, coefficients=SOILDYN_COEFFICIENTS.as_arrays(dtype),
    )  # fmt: skip


# ------------------------------------------------------------------ the NumPy mirror of the reference
def _ref_first(t, somlit, bd, dlayr):
    """SOILDYN.for:1029-1045 (FIRST), the layers 1..NLAYR."""
    f = t
    pct = np.zeros(N, t)
    bdc = np.zeros(N, t)
    for i in range(NL):
        pct[i] = somlit[i] * f(1.0e-5) / (bd[i] * dlayr[i]) * f(100.0)
        bdc[i] = f(100.0) / (pct[i] / f(0.224) + (f(100.0) - pct[i]) / f(2.65))
    return pct, bdc


def _ref_rate(t, s, b):
    """SOILDYN.for:1073-1157: ``s`` the SAVEd locals (dict, updated), ``b`` the baseline."""
    f = t
    for i in range(NL):
        dsom = s["somlit"][i] - s["somlit_init"][i]
        if dsom < f(0.01):
            s["bd_som"][i], s["dlayr_som"][i] = b["bd_init"][i], b["dlayr_init"][i]
            s["dul_som"][i], s["ll_som"][i] = b["dul_init"][i], b["ll_init"][i]
            continue
        ddl = dsom * f(4.46e-5)
        dl = b["dlayr_init"][i] + ddl
        pct = s["somlit"][i] * f(1.0e-5) / (s["bd_som"][i] * dl) * f(100.0)
        bdc = f(100.0) / (pct / f(0.224) + (f(100.0) - pct) / f(2.65))
        bds = bdc / s["bd_calc_init"][i] * b["bd_init"][i]
        bds = min(bds, b["bd_init"][i] * f(1.2), f(1.80))
        bds = max(bds, b["bd_init"][i] * f(0.8), f(0.95))
        dbd = bds - b["bd_init"][i]
        pct = s["somlit"][i] * f(1.0e-5) / (bds * dl) * f(100.0)
        doc = pct - s["som_pct_init"][i]
        if COARSE[i]:
            ddul = f(0.004966) * doc - f(0.2423) * dbd
        else:
            ddul = f(0.002208) * doc - f(0.1434) * dbd
        dll = f(0.002228) * doc + f(0.02671) * dbd
        s["bd_som"][i], s["dlayr_som"][i] = bds, dl
        s["dul_som"][i], s["ll_som"][i] = b["dul_init"][i] + ddul, b["ll_init"][i] + dll


def _ref_integr(t, s, somlitc):
    """SOILDYN.for:1200-1203, 1355-1396: ``s`` holds the routine's BD, DLAYR, SAT and the pending
    values; returns the record."""
    f = t
    rec = {k: np.zeros(N, t) for k in ("dlayr", "ds", "ll", "dul", "sat", "bd", "kg2ppm", "oc", "poros")}
    for i in range(NL):
        rec["oc"][i] = somlitc[i + 1] * f(1.0e-5) / (s["bd"][i] * s["dlayr"][i]) * f(100.0)
    for i in range(NL):
        s["bd"][i], s["dlayr"][i] = s["bd_som"][i], s["dlayr_som"][i]
        dul, ll = s["dul_som"][i], s["ll_som"][i]
        rec["kg2ppm"][i] = f(10.0) / (s["bd"][i] * s["dlayr"][i])
        rec["ds"][i] = s["dlayr"][i] if i == 0 else rec["ds"][i - 1] + s["dlayr"][i]
        poros = f(1.0) - s["bd"][i] / f(2.65)
        if poros < dul:
            poros = s["sat"][i]
        if (dul - s["sat"][i]) > f(0.0):
            s["sat"][i] = dul + f(0.01)
        if (ll - dul) > f(0.0):
            ll = dul - f(0.01)
        rec["poros"][i] = poros
        rec["bd"][i], rec["dlayr"][i], rec["dul"][i], rec["ll"][i] = s["bd"][i], s["dlayr"][i], dul, ll
        rec["sat"][i] = s["sat"][i]
    return rec


def _season(rng: np.random.Generator, n_days: int = 6):
    """A season start and ``n_days`` of organic matter and carbon: every layer gaining but layer 3,
    which loses (the reset to the baseline); no gain on the first day (``dSOM = 0``)."""
    base = _baseline(rng)
    somlit0 = np.where(ACT, rng.uniform(1.5e4, 6.0e4, N), 0.0)
    steps = rng.uniform(20.0, 300.0, (n_days, N))
    steps[:, 2] = -rng.uniform(5.0, 40.0, n_days)
    somlit = somlit0 + np.cumsum(steps, axis=0)
    somlit[0] = somlit0  # the first day: dSOM = 0 everywhere
    somlitc = np.concatenate([rng.uniform(50.0, 300.0, (n_days, 1)), 0.5 * somlit], axis=1)
    return base, somlit0, np.where(ACT, somlit, 0.0), np.where(np.r_[True, ACT], somlitc, 0.0)


@pytest.mark.allow_skip(reason="the float64 case needs jax_enable_x64 (skipped in the float32 pass)")
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
def test_processes_equal_the_reference_mirror_bit_for_bit(dtype) -> None:
    if dtype not in _dtypes():
        pytest.skip("float64 needs jax_enable_x64")
    t = _np_t(dtype)
    rng = np.random.default_rng(11)
    base, somlit0, somlit, somlitc = _season(rng)
    b = {k: v.astype(t) for k, v in base.items()}
    p = _params(base, dtype)
    s = initial(p, jnp.asarray(somlit0, dtype))
    pct, bdc = _ref_first(t, somlit0.astype(t), b["bd_init"], b["dlayr_init"])
    np.testing.assert_array_equal(np.asarray(s.som_pct_init), pct)
    np.testing.assert_array_equal(np.asarray(s.bd_calc_init), bdc)
    ref = dict(
        somlit_init=somlit0.astype(t), som_pct_init=pct, bd_calc_init=bdc, bd_som=b["bd_init"].copy(),
        dlayr_som=b["dlayr_init"].copy(), dul_som=b["dul_init"].copy(), ll_som=b["ll_init"].copy(),
        bd=b["bd_init"].copy(), dlayr=b["dlayr_init"].copy(), sat=b["sat_init"].copy(),
    )  # fmt: skip
    changed = 0
    for day in range(somlit.shape[0]):
        s = s.replace(som_mass=SomMass(somlit=jnp.asarray(somlit[day], dtype)))
        s = s.replace(som_flux=s.som_flux.replace(somlitc=jnp.asarray(somlitc[day], dtype)))
        s = soildyn_som_rate(s, p, None)
        ref["somlit"] = somlit[day].astype(t)
        _ref_rate(t, ref, b)
        for k in ("bd_som", "dlayr_som", "dul_som", "ll_som"):
            np.testing.assert_array_equal(np.asarray(getattr(s, k)), ref[k], err_msg=f"day {day} {k}")
        s = soildyn_integr(s, p, None)
        rec = _ref_integr(t, ref, somlitc[day].astype(t))
        for k, v in rec.items():
            np.testing.assert_array_equal(np.asarray(getattr(s.soil_prop, k)), v, err_msg=f"day {day} {k}")
        changed += int(np.sum(ACT & (somlit[day] - somlit0 >= 0.01)))
    assert changed > 20
    # the baseline came back where the organic matter fell (layer 3 every day)
    assert float(s.soil_prop.dul[2]) == float(b["dul_init"][2])


# ------------------------------------------------------------------------------ the branches one by one
def _block(dtype, **over):
    rng = np.random.default_rng(5)
    base = _baseline(rng)
    a = lambda x: jnp.asarray(x, dtype)  # noqa: E731
    somlit0 = np.where(ACT, 3.0e4, 0.0)
    pct, bdc = (np.asarray(x) for x in first_call(a(somlit0), a(base["bd_init"]), a(DLAYR), ACT))
    kw = dict(
        somlit=a(somlit0 + np.where(ACT, 500.0, 0.0)), somlit_init=a(somlit0), bd_som=a(base["bd_init"]),
        som_pct_init=a(pct), bd_calc_init=a(bdc), bd_init=a(base["bd_init"]), dlayr_init=a(DLAYR),
        dul_init=a(base["dul_init"]), ll_init=a(base["ll_init"]), coarse=jnp.asarray(COARSE),
    )  # fmt: skip
    kw.update({k: a(v) if not isinstance(v, jax.Array) else v for k, v in over.items()})
    return kw, base


@pytest.mark.parametrize("dtype", [jnp.float32], ids=["f32"])
def test_threshold_reset_and_the_two_dul_equations(dtype) -> None:
    kw, base = _block(dtype)
    f = np.float32
    gain = np.where(ACT, [500.0, 500.0, 0.005, -3.0, 500.0, 0.0, 500.0, 0, 0], 0.0)
    somlit = (np.asarray(kw["somlit_init"]) + gain).astype(f)
    init = np.asarray(kw["somlit_init"]).copy()
    # layer 6 at the threshold: SomLit_init 0, SomLit = 0.01, so dSOM = 0.01 exactly (the update branch);
    # layer 3 one REAL*4 step below it (the reset)
    init[5], somlit[5] = f(0.0), f(0.01)
    init[2], somlit[2] = f(0.0), np.nextafter(f(0.01), f(0.0))
    kw["somlit"], kw["somlit_init"] = jnp.asarray(somlit, dtype), jnp.asarray(init, dtype)
    out = som_block(**kw)
    changed = np.asarray(out.changed)
    np.testing.assert_array_equal(changed, ACT & (np.arange(N) != 2) & (np.arange(N) != 3))
    for i in (2, 3):  # reset: the baseline
        assert float(out.dul_som[i]) == float(np.float32(base["dul_init"][i]))
        assert float(out.bd_som[i]) == float(np.float32(base["bd_init"][i]))
        assert float(out.dlayr_som[i]) == float(np.float32(DLAYR[i]))
    # a gain thickens the layer, lowers BD, raises DUL and LL; the coarse equation moves DUL more
    d_dul = np.asarray(out.dul_som) - np.asarray(kw["dul_init"])
    d_bd = np.asarray(out.bd_som) - np.asarray(kw["bd_init"])
    big = changed & (gain > 1.0)
    assert np.all(np.asarray(out.dlayr_som)[big] > DLAYR[big])  # at the threshold: 4.46e-7 cm, below an ulp
    assert np.all(d_bd[big] < 0.0) and np.all(d_dul[big] > 0.0)
    fine = som_block(**{**kw, "coarse": jnp.zeros(N, bool)})
    assert float(out.dul_som[0] - kw["dul_init"][0]) > float(fine.dul_som[0] - kw["dul_init"][0])
    np.testing.assert_array_equal(np.asarray(out.dul_som)[~COARSE], np.asarray(fine.dul_som)[~COARSE])
    np.testing.assert_array_equal(np.asarray(out.ll_som), np.asarray(fine.ll_som))
    # padded layers: 0
    for x in out[:4]:
        assert not np.any(np.asarray(x)[~ACT])


_F = np.float32


@pytest.mark.parametrize(
    ("bd0", "factor", "limit"),
    [
        (1.40, 2.0, _F(1.40) * _F(0.8)),  # BD_INIT * 0.8 (above 0.95)
        (1.05, 2.0, _F(0.95)),  # 0.95 (above BD_INIT * 0.8 = 0.84)
        (1.30, 0.5, _F(1.30) * _F(1.2)),  # BD_INIT * 1.2 (below 1.80)
        (1.65, 0.5, _F(1.80)),  # 1.80 (below BD_INIT * 1.2 = 1.98)
    ],
    ids=["min_rel", "min_abs", "max_rel", "max_abs"],
)
def test_the_four_bd_limits(bd0: float, factor: float, limit: np.float32) -> None:
    """``BD_calc / BD_calc_init`` scaled far outside the limits (a synthetic ``BD_calc_init``): the
    bulk density is held at the binding limit, computed in ``REAL*4`` as the reference's ``MIN``/``MAX``."""
    dt = jnp.float32
    bd_init = np.where(ACT, bd0, 0.0)
    kw, _ = _block(dt, bd_init=bd_init, bd_som=bd_init)
    a = lambda x: jnp.asarray(x, dt)  # noqa: E731
    # the day's BD_calc (statements 3-5 before the scaling); BD_calc_init = factor BD_calc makes
    # BD_calc / BD_calc_init = 1 / factor
    dsom = np.asarray(kw["somlit"]) - np.asarray(kw["somlit_init"])
    dl = np.asarray(kw["dlayr_init"]) + dsom * _F(4.46e-5)
    pct = som_percent(kw["somlit"], kw["bd_som"], a(dl))
    calc = np.asarray(bd_mixture(pct))
    out = som_block(**{**kw, "bd_calc_init": a(np.where(ACT, calc * factor, 0.0))})
    got = np.asarray(out.bd_som)[ACT]
    np.testing.assert_array_equal(got, np.full(NL, limit, np.float32))
    assert np.all(np.asarray(out.limited)[ACT]) and not np.any(np.asarray(out.limited)[~ACT])


def test_meinf_off_keeps_the_pending_values() -> None:
    dt = jnp.float32
    rng = np.random.default_rng(3)
    base, somlit0, somlit, _ = _season(rng, 3)
    for meinf in ("N", " ", ""):
        p = _params(base, dt, meinf=meinf)
        assert not p.som_on
        s0 = initial(p, jnp.asarray(somlit0, dt))
        s = s0.replace(som_mass=SomMass(somlit=jnp.asarray(somlit[2], dt)))
        s1 = soildyn_som_rate(s, p, None)
        for k in ("bd_som", "dlayr_som", "dul_som", "ll_som"):
            np.testing.assert_array_equal(np.asarray(getattr(s1, k)), np.asarray(getattr(s0, k)), err_msg=k)
    cur = SomPending(*(jnp.ones(N, dt) * k for k in range(1, 5)), jnp.ones(N, bool), jnp.ones(N, bool))
    off = som_rate_pending(False, cur, somlit=None)
    assert all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(off[:4], cur[:4], strict=True))
    assert not np.any(np.asarray(off.changed)) and not np.any(np.asarray(off.limited))


def test_the_two_protections_and_porosity_before_them() -> None:
    dt = jnp.float32
    f = np.float32
    bd = np.where(ACT, 1.4, 0.0).astype(f)
    dul = np.where(ACT, 0.30, 0.0).astype(f)
    ll = np.where(ACT, 0.12, 0.0).astype(f)
    sat = np.where(ACT, 0.42, 0.0).astype(f)
    dul[1] = f(0.45)  # DUL above SAT: SAT = DUL + 0.01
    ll[3] = f(0.33)  # LL above DUL: LL = DUL - 0.01
    bd[1] = f(1.6)  # 1 - 1.6 / 2.65 = 0.396 < DUL 0.45: POROS = SAT, the SAT before the protection
    a = lambda x: jnp.asarray(x, dt)  # noqa: E731
    u = soil_update(
        pending=(a(bd), a(DLAYR), a(dul), a(ll)), bd=a(bd), dlayr=a(DLAYR), sat=a(sat),
        somlitc=a(np.zeros(N)), active=jnp.asarray(ACT),
    )  # fmt: skip
    assert float(u.sat[1]) == float(f(0.45) + f(0.01))
    assert float(u.ll[3]) == float(f(0.30) - f(0.01))
    assert float(u.poros[1]) == float(f(0.42))  # SAT of before the protection
    assert float(u.poros[0]) == float(f(1.0) - f(1.4) / f(2.65))
    others = np.ones(N, bool)
    others[[1]] = False
    np.testing.assert_array_equal(np.asarray(u.sat)[others & ACT], sat[others & ACT])
    for x in u:
        assert not np.any(np.asarray(x)[~ACT])


@pytest.mark.allow_skip(reason="the float64 case needs jax_enable_x64 (skipped in the float32 pass)")
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
def test_ds_is_the_running_sum_in_the_reference_order(dtype) -> None:
    if dtype not in _dtypes():
        pytest.skip("float64 needs jax_enable_x64")
    t = _np_t(dtype)
    rng = np.random.default_rng(2)
    dl = np.where(ACT, rng.uniform(0.1, 40.0, N), 0.0).astype(t)
    want = np.zeros(N, t)
    acc = t(0.0)
    for i in range(NL):
        acc = dl[i] if i == 0 else t(acc + dl[i])
        want[i] = acc
    got = np.asarray(layer_depths(jnp.asarray(dl, dtype), jnp.asarray(ACT)))
    np.testing.assert_array_equal(got, want)
    batched = np.asarray(layer_depths(jnp.asarray(np.stack([dl, dl]), dtype), jnp.asarray(ACT)))
    np.testing.assert_array_equal(batched, np.stack([want, want]))


# ------------------------------------------------------------------------------------- gradients
def _grad_inputs(dtype, case: str):
    kw, base = _block(dtype)
    a = lambda x: jnp.asarray(x, dtype)  # noqa: E731
    if case == "limits_low":
        kw["bd_calc_init"] = kw["bd_calc_init"] * 5.0
    elif case == "limits_high":
        kw["bd_calc_init"] = kw["bd_calc_init"] * 0.2
    elif case == "reset":
        kw["somlit"] = kw["somlit_init"] - a(np.where(ACT, 1.0, 0.0))
    elif case == "large_loss":  # a loss larger than DLAYR_INIT / 4.46e-5: the reset side stays finite
        kw["somlit_init"] = a(np.where(ACT, 1.0e7, 0.0))
        kw["somlit"] = a(np.zeros(N))
    sat = a(np.where(ACT, base["sat_init"], 0.0))
    if case == "clamp":
        sat = a(np.where(ACT, base["dul_init"] - 0.01, 0.0))  # DUL above SAT everywhere
    return kw, sat


@pytest.mark.allow_skip(reason="the float64 case needs jax_enable_x64 (skipped in the float32 pass)")
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
@pytest.mark.parametrize("case", ["nominal", "reset", "large_loss", "limits_low", "limits_high", "clamp"])
def test_gradients_are_finite_on_every_side(dtype, case: str) -> None:
    if dtype not in _dtypes():
        pytest.skip("float64 needs jax_enable_x64")
    kw, sat = _grad_inputs(dtype, case)
    names = ("somlit", "somlit_init", "bd_som", "som_pct_init", "bd_calc_init", "bd_init", "dlayr_init",
             "dul_init", "ll_init")  # fmt: skip
    coef = SOILDYN_COEFFICIENTS.as_arrays(dtype)
    somlitc = jnp.asarray(np.r_[100.0, np.where(ACT, 2.0e4, 0.0)], dtype)

    def loss(xs, c, sat_, somlitc_):
        p = som_block(**{**kw, **dict(zip(names, xs, strict=True)), "c": c})
        u = soil_update(
            pending=p, bd=xs[5], dlayr=xs[6], sat=sat_, somlitc=somlitc_[1:], active=jnp.asarray(ACT), c=c
        )
        return sum(jnp.sum(x) for x in (*p[:4], *u))

    xs = tuple(kw[n] for n in names)
    g = jax.grad(loss, argnums=(0, 1, 2, 3))(xs, coef, sat, somlitc)
    for leaf in jax.tree_util.tree_leaves(g):
        assert np.all(np.isfinite(np.asarray(leaf))), case
    # every coefficient reaches the loss through a finite derivative; the calibratable ones of the block
    # have a nonzero one where the update branch is taken and no limit holds
    gc = g[1]
    if case == "nominal":
        for name in ("dlayr_per_som", "om_density", "mineral_density", "dul_doc_coarse", "dul_doc_fine",
                     "dul_dbd_coarse", "dul_dbd_fine", "ll_doc", "ll_dbd", "oc_conv", "kg2ppm_num",
                     "particle_density"):  # fmt: skip
            assert float(getattr(gc, name)) != 0.0, name
    if case == "clamp":
        assert float(gc.clamp_margin) == float(NL)
    if case in ("limits_low", "limits_high"):
        rel, absl = ("bd_min_rel", "bd_min") if case == "limits_low" else ("bd_max_rel", "bd_max")
        assert float(getattr(gc, rel)) != 0.0 or float(getattr(gc, absl)) != 0.0
    # padded layers: no dependence there
    for i, n in enumerate(names):
        assert not np.any(np.asarray(g[0][i])[~ACT]), n


@pytest.mark.allow_skip(reason="the float64 case needs jax_enable_x64 (skipped in the float32 pass)")
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
def test_gradient_of_the_thickness_and_padded_first_call(dtype) -> None:
    if dtype not in _dtypes():
        pytest.skip("float64 needs jax_enable_x64")
    kw, _ = _block(dtype)
    g = jax.grad(lambda s: jnp.sum(som_block(**{**kw, "somlit": s}).dlayr_som))(kw["somlit"])
    np.testing.assert_allclose(np.asarray(g)[ACT], 4.46e-5, rtol=1e-6)
    a = lambda x: jnp.asarray(x, dtype)  # noqa: E731

    def first(bd, dl):
        fc = first_call(a(np.where(ACT, 3e4, 0.0)), bd, dl, jnp.asarray(ACT))
        return jnp.sum(fc.som_pct_init) + jnp.sum(fc.bd_calc_init)

    gb, gd = jax.grad(first, argnums=(0, 1))(kw["bd_init"], kw["dlayr_init"])
    for x in (gb, gd):
        assert np.all(np.isfinite(np.asarray(x))) and not np.any(np.asarray(x)[~ACT])


@pytest.mark.allow_skip(reason="the float64 case needs jax_enable_x64 (skipped in the float32 pass)")
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
def test_real4_store_of_the_record(dtype) -> None:
    if dtype not in _dtypes():
        pytest.skip("float64 needs jax_enable_x64")
    rng = np.random.default_rng(9)
    base, somlit0, somlit, somlitc = _season(rng, 3)
    outs = {}
    for real4 in (False, True):
        p = _params(base, dtype, real4=real4)
        s = initial(p, jnp.asarray(somlit0, dtype))
        for day in range(3):
            s = s.replace(som_mass=SomMass(somlit=jnp.asarray(somlit[day], dtype)))
            s = s.replace(som_flux=s.som_flux.replace(somlitc=jnp.asarray(somlitc[day], dtype)))
            s = soildyn_integr(soildyn_som_rate(s, p, None), p, None)
        outs[real4] = s.soil_prop
    for k in ("dlayr", "ds", "ll", "dul", "sat", "bd", "kg2ppm", "oc", "poros"):
        x, y = np.asarray(getattr(outs[False], k)), np.asarray(getattr(outs[True], k))
        if dtype == jnp.float32:
            np.testing.assert_array_equal(x, y, err_msg=k)
        else:
            np.testing.assert_array_equal(y, y.astype(np.float32).astype(np.float64), err_msg=k)
            np.testing.assert_allclose(y, x, rtol=1e-6, err_msg=k)
    # the derivative of the store is that of the cast: finite, close to the identity
    p = _params(base, dtype, real4=True)

    def tot(bd_som):
        s = initial(p, jnp.asarray(somlit0, dtype)).replace(bd_som=bd_som)
        return jnp.sum(soildyn_integr(s, p, None).soil_prop.kg2ppm)

    g = np.asarray(jax.grad(tot)(jnp.asarray(base["bd_init"], dtype)))
    assert np.all(np.isfinite(g)) and np.all(g[ACT] < 0.0) and not np.any(g[~ACT])


def test_declared_writes_are_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    """``AGRI_JAX_CHECK=1``: each process changes only its declared writes, eagerly and under jit."""
    monkeypatch.setenv("AGRI_JAX_CHECK", "1")
    assert set(SOM_RATE_WRITES) == {"bd_som", "dlayr_som", "dul_som", "ll_som"}
    assert set(INTEGR_WRITES) == {"bd", "dlayr", "sat", "soil_prop"}
    dt = _dtypes()[-1]
    rng = np.random.default_rng(4)
    base, somlit0, somlit, somlitc = _season(rng, 3)
    p = _params(base, dt)
    s = initial(p, jnp.asarray(somlit0, dt))
    rate = jax.jit(lambda s_: soildyn_som_rate(s_, p, None))
    integr = jax.jit(lambda s_: soildyn_integr(s_, p, None))
    for day in range(3):
        s = s.replace(som_mass=SomMass(somlit=jnp.asarray(somlit[day], dt)))
        s = s.replace(som_flux=s.som_flux.replace(somlitc=jnp.asarray(somlitc[day], dt)))
        s = soildyn_integr(soildyn_som_rate(s, p, None), p, None)
        s = integr(rate(s))
    jax.block_until_ready(s)
