"""The season start of the soil-dynamics slot and its replay adapter, data-free.

* :func:`agrijax.processes.soil_dyn.initial` on a synthetic baseline: the record is the baseline
  with ``KG2PPM = 10 / (BD DLAYR)`` and ``POROS = 1 - BD / 2.65`` (``SAT`` where that is below
  ``DUL``) of ``SOILDYN`` SEASINIT (S/SoilUtilities/SOILDYN.for:995-1014), ``DS`` the baseline's;
  the pending values are the baseline (:988-992), ``SomLit_init`` the season-start ``SomLit``; in
  float32 the two formed fields equal the NumPy ``REAL*4`` evaluation bit for bit; padded layers
  hold 0 with finite gradients;
* :func:`agrijax.processes.soil_dyn.soil_dyn_replay`, the producer of PS1 in a replayed or constant
  day, writes the day's row of the slot's series into PS1 and into the slot's own ``bd``,
  ``dlayr``, ``sat`` (``KG2PPM`` and ``POROS`` formed), hands the record on where the forcing has no
  series, and is a plain function: no ``@process``, no registry key.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import agrijax.processes.soil_dyn.replay as replay_mod
from agrijax.core.dims import check_tree_dims
from agrijax.core.ports import detach
from agrijax.core.process import Process, registry
from agrijax.processes.soil_dyn import (
    REPLAY_WRITES,
    SOILDYN_COEFFICIENTS,
    SoilDynParams,
    SoilDynState,
    SoilProperties,
    SoilPropSeries,
    initial,
    kg2ppm_of,
    porosity,
    replay_state,
    soil_dyn_replay,
    soil_dyn_replay_entry,
)

DLAYR = np.array([5.0, 10.0, 15.0, 30.0, 30.0, 0.0, 0.0])
ACTIVE = DLAYR > 0.0
N = DLAYR.shape[0]
# layer 4 has BD 1.9: 1 - 1.9 / 2.65 = 0.283 is below its DUL 0.30, so POROS = SAT there
BD = np.array([1.30, 1.35, 1.42, 1.9, 1.55, 0.0, 0.0])
LL = np.array([0.08, 0.09, 0.10, 0.14, 0.12, 0.0, 0.0])
DUL = np.array([0.22, 0.23, 0.24, 0.30, 0.26, 0.0, 0.0])
SAT = np.array([0.38, 0.37, 0.36, 0.33, 0.35, 0.0, 0.0])
SOMLIT0 = np.array([25056.1, 25395.5, 39942.3, 8285.8, 3313.8, 0.0, 0.0])


def _params(dtype, bd=BD, dlayr=DLAYR, meinf: str = "R") -> SoilDynParams:
    a = lambda x: jnp.asarray(x, dtype)  # noqa: E731
    return SoilDynParams(
        dlayr_init=a(dlayr),
        ds_init=a(np.where(ACTIVE, np.cumsum(DLAYR), 0.0)),
        ll_init=a(LL),
        dul_init=a(DUL),
        sat_init=a(SAT),
        swcn_init=a(np.where(ACTIVE, 0.5, 0.0)),
        bd_init=a(bd),
        oc_init=a(np.where(ACTIVE, 1.1, 0.0)),
        cn_init=a(72.0),
        swcon=a(0.5),
        coarse=jnp.asarray([True, False, False, True, False, False, False]),
        meinf=meinf,
        coefficients=SOILDYN_COEFFICIENTS.as_arrays(dtype),
    )


def _dtypes() -> list:
    return [jnp.float32, jnp.float64] if jax.config.read("jax_enable_x64") else [jnp.float32]


@pytest.mark.allow_skip(reason="the float64 case needs jax_enable_x64 (skipped in the float32 pass)")
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
def test_initial_is_the_seasinit_record(dtype) -> None:
    if dtype not in _dtypes():
        pytest.skip("float64 needs jax_enable_x64")
    p = _params(dtype)
    s = initial(p, jnp.asarray(SOMLIT0, dtype))
    assert isinstance(s, SoilDynState) and isinstance(s.soil_prop, SoilProperties)
    r = s.soil_prop
    for name in ("dlayr", "ds", "ll", "dul", "sat", "swcn", "bd", "oc"):
        got = np.asarray(getattr(r, name))
        want = np.asarray(getattr(p, f"{name}_init"))
        assert got.dtype == np.dtype(dtype), name
        np.testing.assert_array_equal(got, np.where(ACTIVE, want, 0.0), err_msg=name)
    assert float(r.cn) == pytest.approx(72.0) and float(r.swcon) == pytest.approx(0.5)
    np.testing.assert_array_equal(np.asarray(r.ds)[:5], np.cumsum(DLAYR)[:5])
    # KG2PPM and POROS: the reference's REAL*4 arithmetic in float32, the same expressions in float64
    np_t = np.float32 if dtype == jnp.float32 else np.float64
    bd, dl, dul, sat = (np.asarray(x, np_t) for x in (BD, DLAYR, DUL, SAT))
    with np.errstate(divide="ignore"):
        kg = np.where(ACTIVE, np_t(10.0) / (bd * dl), 0.0).astype(np_t)
    poros = (np_t(1.0) - bd / np_t(2.65)).astype(np_t)
    poros = np.where(ACTIVE, np.where(poros < dul, sat, poros), 0.0).astype(np_t)
    np.testing.assert_array_equal(np.asarray(r.kg2ppm), kg)
    np.testing.assert_array_equal(np.asarray(r.poros), poros)
    assert float(r.poros[3]) == pytest.approx(SAT[3])  # the POROS < DUL rule
    assert float(r.poros[0]) == pytest.approx(1.0 - 1.30 / 2.65)
    # the pending values are the baseline, SomLit_init the season-start SomLit
    for name, rec in (("bd_som", r.bd), ("dlayr_som", r.dlayr), ("dul_som", r.dul), ("ll_som", r.ll)):
        np.testing.assert_array_equal(np.asarray(getattr(s, name)), np.asarray(rec), err_msg=name)
    np.testing.assert_array_equal(np.asarray(s.somlit_init), np.asarray(SOMLIT0, np_t))
    np.testing.assert_array_equal(np.asarray(s.som_mass.somlit), np.asarray(SOMLIT0, np_t))
    assert s.som_flux.somlitc.shape == (N + 1,) and not np.any(np.asarray(s.som_flux.somlitc))
    assert check_tree_dims(s) == {"n_layer": N}


def test_initial_carries_the_given_carbon() -> None:
    c = np.linspace(0.0, 6.0, N + 1)
    s = initial(_params(jnp.float32), jnp.asarray(SOMLIT0, jnp.float32), jnp.asarray(c, jnp.float32))
    np.testing.assert_array_equal(np.asarray(s.som_flux.somlitc), c.astype(np.float32))


def test_padded_layers_are_zero_with_finite_gradients() -> None:
    dt = _dtypes()[-1]
    s = initial(_params(dt), jnp.asarray(SOMLIT0, dt))
    r = s.soil_prop
    for name in ("dlayr", "ds", "ll", "dul", "sat", "swcn", "bd", "kg2ppm", "oc", "poros"):
        assert not np.any(np.asarray(getattr(r, name))[~ACTIVE]), name
    for name in ("bd_som", "dlayr_som", "dul_som", "ll_som", "somlit_init"):
        assert not np.any(np.asarray(getattr(s, name))[~ACTIVE]), name

    def total(bd: jax.Array, dlayr: jax.Array) -> jax.Array:
        r = initial(_params(dt, bd=bd, dlayr=dlayr), jnp.asarray(SOMLIT0, dt)).soil_prop
        return jnp.sum(r.kg2ppm) + jnp.sum(r.poros) + jnp.sum(r.bd) + jnp.sum(r.dlayr)

    g_bd, g_dl = jax.grad(total, argnums=(0, 1))(jnp.asarray(BD, dt), jnp.asarray(DLAYR, dt))
    for g in (g_bd, g_dl):
        assert np.all(np.isfinite(np.asarray(g)))
    # active layers: d KG2PPM / d BD = -10 / (BD^2 DLAYR); d POROS / d BD = -1 / 2.65 unless POROS = SAT
    want = -10.0 / (BD[0] ** 2 * DLAYR[0]) - 1.0 / 2.65 + 1.0
    assert float(g_bd[0]) == pytest.approx(want, rel=1e-5)
    assert float(g_bd[3]) == pytest.approx(-10.0 / (BD[3] ** 2 * DLAYR[3]) + 1.0, rel=1e-5)
    # padded layers: no dependence on the baseline there
    assert not np.any(np.asarray(g_bd)[~ACTIVE])


def test_meinf_switch() -> None:
    for m, on in (("R", True), ("S", True), ("M", True), ("N", False), (" ", False), ("", False)):
        assert _params(jnp.float32, meinf=m).som_on is on, m


# ------------------------------------------------------------------------------ replay adapter
def _day_row(dt) -> SoilPropSeries:
    """One day's row of the slot's series: the baseline with a thinner, denser top layer and a
    wetter layer 2 (no ``KG2PPM``: formed)."""
    a = lambda x: jnp.asarray(x, dt)  # noqa: E731
    dl = np.where(ACTIVE, DLAYR - np.array([0.2, 0, 0, 0, 0, 0, 0]), 0.0)
    return SoilPropSeries(
        dlayr=a(dl),
        ds=a(np.where(ACTIVE, np.cumsum(dl), 0.0)),
        ll=a(LL),
        dul=a(DUL + np.array([0, 0.01, 0, 0, 0, 0, 0])),
        sat=a(SAT),
        swcn=a(np.where(ACTIVE, 0.5, 0.0)),
        bd=a(BD + np.array([0.02, 0, 0, 0, 0, 0, 0])),
        oc=a(np.where(ACTIVE, 1.0, 0.0)),
        cn=a(70.0),
        swcon=a(0.4),
    )


def _global(dt) -> dict:
    rec = initial(_params(dt), jnp.asarray(SOMLIT0, dt)).soil_prop
    return {"soil_dyn": detach(replay_state(rec)), "iface": {"soil_prop": rec}}


@pytest.mark.allow_skip(reason="the float64 case needs jax_enable_x64 (skipped in the float32 pass)")
@pytest.mark.parametrize("dt", [jnp.float32, jnp.float64])
def test_replay_writes_the_days_row_into_ps1_and_the_slots_own_fields(dt) -> None:
    if dt == jnp.float64 and not jax.config.jax_enable_x64:
        pytest.skip("float64 needs jax_enable_x64")
    row = _day_row(dt)
    out = soil_dyn_replay(_global(dt), {}, {"soil_dyn": row, "soil": None})
    rec = out["iface"]["soil_prop"]
    for name in ("dlayr", "ds", "ll", "dul", "sat", "swcn", "bd", "oc", "cn", "swcon"):
        np.testing.assert_array_equal(np.asarray(getattr(rec, name)), np.asarray(getattr(row, name)), name)
    np.testing.assert_array_equal(np.asarray(rec.kg2ppm), np.asarray(kg2ppm_of(row.bd, row.dlayr)))
    want_poros = porosity(row.bd, row.dul, row.sat, np.asarray(row.dlayr) > 0.0)
    np.testing.assert_array_equal(np.asarray(rec.poros), np.asarray(want_poros))
    own = out["soil_dyn"]
    for name in ("bd", "dlayr", "sat"):
        np.testing.assert_array_equal(np.asarray(getattr(own, name)), np.asarray(getattr(rec, name)), name)
    # a series that holds KG2PPM (the nitrogen-on tables) gives it unchanged
    given = jnp.full_like(row.bd, 3.25)
    out2 = soil_dyn_replay(_global(dt), {}, {"soil_dyn": row.replace(kg2ppm=given)})
    np.testing.assert_array_equal(np.asarray(out2["iface"]["soil_prop"].kg2ppm), np.asarray(given))


def test_replay_hands_the_record_on_without_a_series() -> None:
    g = _global(jnp.float32)
    for forcing in ({"soil": None}, {"soil_dyn": None}, None):
        out = soil_dyn_replay(g, {}, forcing)
        assert out is g


def test_replay_state_is_the_record_bit_for_bit() -> None:
    rec = initial(_params(jnp.float32), jnp.asarray(SOMLIT0, jnp.float32)).soil_prop
    s = replay_state(rec)
    assert s.soil_prop is rec
    for name in ("bd", "dlayr", "sat"):
        assert getattr(s, name) is getattr(rec, name), name


def test_replay_entry_declares_its_writes_and_no_reads() -> None:
    e = soil_dyn_replay_entry()
    assert e.name == "soil_dyn.integr" and e.fn is soil_dyn_replay
    assert tuple(e.reads) == () and tuple(e.writes) == REPLAY_WRITES
    assert REPLAY_WRITES == ("iface.soil_prop", "soil_dyn.bd", "soil_dyn.dlayr", "soil_dyn.sat")


def test_replay_is_a_plain_function() -> None:
    assert inspect.isfunction(soil_dyn_replay) and not isinstance(soil_dyn_replay, Process)
    assert all(p.fn is not soil_dyn_replay for p in registry.values())
    assert not [k for k in registry.keyed() if k.startswith("soil_dyn/replay")]
    tree = ast.parse(Path(replay_mod.__file__).read_text(encoding="utf-8"))
    decorated = [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.decorator_list]
    assert decorated == []
