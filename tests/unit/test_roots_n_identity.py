"""The nitrogen-on root growth ``crop/ceres_maize.roots@dssat-4.8.6.0:port_soil_n`` (``roots_n.py``),
data-free.

* at ``RNFAC = 1`` (soil mineral nitrogen so high that ``1 - 1.17 exp(-0.15 x)`` rounds to 1) it is
  the faithful ``ceres_roots`` on every leaf, bit for bit, on the CERES-Maize unit fixtures of every
  stage the synthetic season goes through, in float32 and float64; and so are the derivatives with
  respect to the root coefficients;
* with little soil nitrogen ``RNFAC < SWDF`` redistributes the new root length (the variant differs);
* the soil nitrogen is read as the amounts of P20 with ``KG2PPM`` of PN7, not as PN7's
  concentrations.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agrijax.processes.crop.ceres_maize import CeresMaizeState, ceres_roots
from agrijax.processes.crop.ceres_maize.n_uptake import soil_n_ppm
from agrijax.processes.crop.ceres_maize.roots_n import ceres_roots_soil_n, root_n_factor
from agrijax.testing.conformance._builtin import ceres_maize_n as cn

#: soil mineral nitrogen [ppm] at which RNFAC is exactly 1 in float32 and float64
RICH = 1000.0
DAYS = (5, 12, 20, 35, 50, 70, 85, 100)


def _as_maize(s) -> CeresMaizeState:
    """The nitrogen state's maize fields as a ``CeresMaizeState`` (the faithful process's input)."""
    names = [f for f in CeresMaizeState.__dataclass_fields__]
    return CeresMaizeState(**{k: getattr(s, k) for k in names})


def _with_ppm(s, no3_ppm, nh4_ppm):
    """``s`` with the P20 amounts of the given concentrations (``SNO3 = NO3 / KG2PPM``)."""
    k = s.soil_n_conc_in.kg2ppm
    return s.replace(soil_n_in=s.soil_n_in.replace(no3=no3_ppm / k, nh4=nh4_ppm / k))


def _ppm(s):
    return soil_n_ppm(s.soil_n_in, s.soil_n_conc_in.kg2ppm)


def _pre(day: int, dtype):
    g, p, f = cn.state_before(day, jnp.dtype(dtype).name, day, "crops.maize.roots")
    return cn.crop_view(g), p["crop"], jax.tree_util.tree_map(lambda x: x[0], f["crop"])


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("day", DAYS)
def test_rnfac_one_is_the_faithful_root_growth(day: int, dtype) -> None:
    s, p, ft = _pre(day, dtype)
    k = s.soil_n_conc_in.kg2ppm
    s = _with_ppm(s, jnp.full_like(k, RICH), jnp.zeros_like(k))
    rich = _ppm(s)
    assert np.all(np.asarray(root_n_factor(rich.no3_ppm, rich.nh4_ppm, p.n_coef().roots)) == 1.0)
    a = ceres_roots(_as_maize(s), p, ft).roots
    b = ceres_roots_soil_n(s, p, ft).roots
    for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b), strict=True):
        assert np.asarray(x).tobytes() == np.asarray(y).tobytes()

    def f_faith(coef):
        return jnp.sum(ceres_roots(_as_maize(s), p.replace(coefficients=coef), ft).roots.rlv)

    def f_var(coef):
        return jnp.sum(ceres_roots_soil_n(s, p.replace(coefficients=coef), ft).roots.rlv)

    ga, gb = jax.grad(f_faith)(p.coef()), jax.grad(f_var)(p.coef())
    for x, y in zip(jax.tree_util.tree_leaves(ga), jax.tree_util.tree_leaves(gb), strict=True):
        assert np.asarray(x).tobytes() == np.asarray(y).tobytes()


def test_low_soil_nitrogen_changes_the_root_distribution() -> None:
    s, p, ft = _pre(35, jnp.float64)
    k = s.soil_n_conc_in.kg2ppm
    assert float(s.growth.grort[0]) > 1e-4
    a = ceres_roots_soil_n(_with_ppm(s, jnp.full_like(k, RICH), jnp.zeros_like(k)), p, ft).roots.rlv
    poor = jnp.full_like(k, 0.2).at[0].set(RICH)
    b = ceres_roots_soil_n(_with_ppm(s, poor, jnp.zeros_like(k)), p, ft).roots.rlv
    assert np.asarray(a).tobytes() != np.asarray(b).tobytes()


def test_roots_read_p20_and_only_kg2ppm_of_pn7() -> None:
    s, p, ft = _pre(35, jnp.float64)
    k = s.soil_n_conc_in.kg2ppm
    s = _with_ppm(s, jnp.full_like(k, 0.2).at[0].set(RICH), jnp.zeros_like(k))
    a = ceres_roots_soil_n(s, p, ft).roots.rlv
    c = s.soil_n_conc_in
    b = ceres_roots_soil_n(s.replace(soil_n_conc_in=c.replace(no3_ppm=c.no3_ppm + RICH)), p, ft).roots.rlv
    assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
    d = ceres_roots_soil_n(s.replace(soil_n_in=s.soil_n_in.replace(no3=s.soil_n_in.no3 + RICH)), p, ft)
    assert np.asarray(a).tobytes() != np.asarray(d.roots.rlv).tobytes()
