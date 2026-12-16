"""``NCHECK_organic`` (``agrijax.processes.soil_om.integrate.ncheck_organic``), data-free: a litter pool,
litter nitrogen, humus carbon or nitrogen below 1e-5 is set to 0 (negative values included, the
reference's warning is not written), larger values are untouched, the nitrogen the floors add is
reported; both precisions; finite gradients across the floor."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agrijax.processes.soil_om.integrate import ncheck_organic


@pytest.mark.allow_skip(reason="the float64 case needs jax_enable_x64 (skipped in the float32 pass)")
@pytest.mark.parametrize("dt", [jnp.float32, jnp.float64])
def test_floors(dt) -> None:
    if dt is jnp.float64 and not jax.config.read("jax_enable_x64"):
        pytest.skip("needs float64")
    v = jnp.asarray([-0.5, -1e-6, 0.0, 9e-6, 1e-5, 2.0], dt)
    fpool = jnp.stack([v, v * 2, v * 3], axis=-1)
    c = ncheck_organic(fpool, v, v * 10, v)
    want = np.where(np.asarray(v) < 1e-5, 0.0, np.asarray(v))
    np.testing.assert_array_equal(np.asarray(c.fon), want)
    np.testing.assert_array_equal(np.asarray(c.ssome), want)
    np.testing.assert_array_equal(
        np.asarray(c.ssomc), np.where(np.asarray(v) * 10 < 1e-5, 0.0, np.asarray(v) * 10)
    )
    np.testing.assert_array_equal(np.asarray(c.fpool)[:, 0], want)
    gain = 2 * float(np.sum(want - np.asarray(v)))
    np.testing.assert_allclose(float(c.n_gain), gain, rtol=1e-6)
    assert c.fon.dtype == dt


def test_gradient_finite() -> None:
    g = jax.grad(
        lambda x: (
            jnp.sum(ncheck_organic(jnp.zeros((3, 3)), x, x, x).fon)
            + ncheck_organic(jnp.zeros((3, 3)), x, x, x).n_gain
        )
    )(jnp.asarray([1e-5, 0.0, 3.0]))
    assert np.all(np.isfinite(np.asarray(g)))
