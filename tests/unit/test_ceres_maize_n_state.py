"""The CERES-Maize crop state with plant nitrogen, :class:`CeresMaizeNState`, data-free.

(a) with nitrogen off every field of ``CeresMaizeState.initial`` is in ``CeresMaizeNState.initial``
    bit for bit (same tree paths, dtypes, values), and ``n`` and the new ports are ``None``;
(b) the faithful maize processes run unchanged on the subclass: one synthetic season, every leaf of
    the maize path equal bit for bit;
(c) the binding of the crop with its nitrogen ports passes the overlap checks of
    :mod:`agrijax.core.ports`, the port names do not collide with ``CeresMaizeState``'s, and the
    assembled global state composes; with nitrogen on the state carries the seasonal-initialisation
    tissue nitrogen (the 12 scalars of the leaf, ``WTNUP`` among them, MZ_GROSUB.for:802).
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agrijax.core import Model, compose, run
from agrijax.core.ports import Binding, BindingError, port_names
from agrijax.core.state import leaf_paths
from agrijax.processes.crop.ceres_maize import CROP_PROCESSES, REPLAY_PROCESSES, CeresMaizeState
from agrijax.processes.crop.ceres_maize.n_coefficients import DSSAT_N_COEFFICIENTS
from agrijax.processes.crop.ceres_maize.n_model import CROP_PORTS, n_crop_state
from agrijax.processes.crop.ceres_maize.n_state import N_PORTS, CeresMaizeNParams, CeresMaizeNState
from agrijax.testing.conformance._builtin import crop as cb


def needs_x64(fn):
    """Tolerances at float64 rounding (the CI float32 pass skips these)."""
    fn = pytest.mark.skipif(not jax.config.jax_enable_x64, reason="tolerances at float64 rounding")(fn)
    return pytest.mark.allow_skip(reason="float64 rounding (CI float32 pass)")(fn)


NEW_FIELDS = ("n", *N_PORTS)
#: the per-crop scalars of the tissue nitrogen leaf (CeresNState)
N_SCALARS = 12


def _params(dtype=jnp.float64):
    f = cb.weather(7, dtype)
    return cb.params(dtype, int(np.asarray(f.yrdoy)[2])), f


def _leaves(tree) -> list[tuple[str, np.ndarray]]:
    return [
        (p, np.asarray(x)) for p, x in zip(leaf_paths(tree), jax.tree_util.tree_leaves(tree), strict=True)
    ]


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_a_nitrogen_off_initial_is_the_maize_initial(dtype) -> None:
    p, _ = _params(dtype)
    for params in (p, CeresMaizeNParams.of(p)):
        a = CeresMaizeState.initial(params, 2, dtype)
        b = CeresMaizeNState.initial(params, 2, dtype)
        assert type(b) is CeresMaizeNState
        la, lb = _leaves(a), _leaves(b)
        assert [k for k, _ in la] == [k for k, _ in lb]
        for (k, x), (_, y) in zip(la, lb, strict=True):
            assert x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes(), k
        for name in NEW_FIELDS:
            assert getattr(b, name) is None, name


def test_field_order_is_the_maize_order_then_the_nitrogen_fields() -> None:
    base = [f.name for f in dataclasses.fields(CeresMaizeState)]
    sub = [f.name for f in dataclasses.fields(CeresMaizeNState)]
    assert sub[: len(base)] == base
    assert tuple(sub[len(base) :]) == NEW_FIELDS


def test_b_faithful_processes_unchanged_on_the_subclass() -> None:
    p, f = _params()
    model = Model(CeresMaizeState, [*REPLAY_PROCESSES, *CROP_PROCESSES], outputs=lambda s, pp, ff: s)
    go = jax.jit(lambda pp, ff, s: run(model, pp, ff, s))
    a = go(p, f, CeresMaizeState.initial(p, 1))
    b = go(p, f, CeresMaizeNState.initial(p, 1))
    assert type(b) is CeresMaizeNState
    assert float(np.max(np.asarray(a.growth.biomas))) > 0.0
    la, lb = _leaves(a), _leaves(b)
    assert [k for k, _ in la] == [k for k, _ in lb]
    diff = [k for (k, x), (_, y) in zip(la, lb, strict=True) if x.tobytes() != y.tobytes()]
    assert diff == []


def test_c_binding_passes_the_overlap_checks() -> None:
    ports = {k: v.format(slot="maize") for k, v in CROP_PORTS.items()}
    b = Binding("crops.maize", tuple(ports.items()))
    assert set(N_PORTS) <= set(port_names(CeresMaizeNState))
    inherited = set(port_names(CeresMaizeState))
    assert not set(N_PORTS) & {f.name for f in dataclasses.fields(CeresMaizeState)}
    assert inherited <= set(port_names(CeresMaizeNState))
    p, _ = _params()
    g = compose(n_crop_state(CeresMaizeNParams.of(p), "maize"))
    view = b.gather(g)
    assert type(view) is CeresMaizeNState and view.n is not None
    for name in N_PORTS:
        assert getattr(view, name) is not None, name
    with pytest.raises(BindingError):
        Binding("crops.maize", (("soil_n_conc_in", "crops.maize.x"),))
    with pytest.raises(BindingError):
        Binding(
            "crops.maize", (("nfac_in", "iface.crop_nfac.maize"), ("tissue_n_out", "iface.crop_nfac.maize.x"))
        )


@needs_x64
def test_nitrogen_on_initial_values() -> None:
    p, _ = _params()
    s = CeresMaizeNState.initial(CeresMaizeNParams.of(p), 2, nitrogen=True)
    assert s.n is not None
    sp = DSSAT_N_COEFFICIENTS.species
    np.testing.assert_array_equal(np.asarray(s.n.tanc), sp.tance)
    np.testing.assert_array_equal(np.asarray(s.n.tmnc), sp.tmnc)
    assert len(dataclasses.fields(s.n)) == N_SCALARS
    for name in ("stovn", "rootn", "grainn", "ranc", "vanc", "vmnc", "tcnp", "pcarb", "ptf", "wtnup"):
        np.testing.assert_array_equal(np.asarray(getattr(s.n, name)), 0.0)
    with pytest.raises(NotImplementedError):
        CeresMaizeNState.initial(CeresMaizeNParams.of(p), 1, nitrogen=True, events=True)


def test_nitrogen_on_refuses_pest_damage() -> None:
    """The pest-damage nitrogen terms (MZ_GROSUB.for:1712-1741) are not ported: with nitrogen on a
    run with pest damage is refused, in the state and in the module's assembly helper; with
    nitrogen off the state is the maize state (the faithful maize port has no pest damage either)."""
    p, _ = _params()
    pn = CeresMaizeNParams.of(p)
    with pytest.raises(NotImplementedError, match="pest damage"):
        CeresMaizeNState.initial(pn, 1, nitrogen=True, pest_damage=True)
    with pytest.raises(NotImplementedError, match="pest damage"):
        n_crop_state(pn, pest_damage=True)
    off = CeresMaizeNState.initial(pn, 1, nitrogen=False, pest_damage=True)
    assert off.n is None
    assert CeresMaizeNState.initial(pn, 1, nitrogen=True).n is not None
