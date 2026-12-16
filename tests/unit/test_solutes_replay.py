"""The soil mineral nitrogen replay ``solutes/forcing_replay@none:replay`` (ports P19, PN7), data-free.

It writes the forcing's values to P19 (``SNO3``, ``SNH4``) and PN7 (``NO3``, ``NH4``, ``KG2PPM``) bit
for bit, with the records' shapes and dtypes, on padded layers (``NL = 20``), and bound in an
assembly it writes ``iface.soil_n`` and ``iface.soil_n_conc``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agrijax.core import bind, compose
from agrijax.core.state import get_path
from agrijax.processes.solutes.replay import SoilNReplayForcing, SoilNReplayState, soil_n_replay

NL = 20


def _forcing(rng: np.random.Generator, n_days: int, dtype, real: int = 9) -> SoilNReplayForcing:
    def layers(lo, hi):
        x = rng.uniform(lo, hi, (n_days, NL))
        x[:, real:] = 0.0  # padded layers
        return jnp.asarray(x, dtype)

    return SoilNReplayForcing(
        sno3=layers(0.0, 30.0), snh4=layers(0.0, 5.0), no3_ppm=layers(0.0, 10.0), nh4_ppm=layers(0.0, 2.0),
        kg2ppm=layers(0.05, 2.0),
    )  # fmt: skip


@pytest.mark.allow_skip(reason="the float64 case needs jax_enable_x64 (skipped in the float32 pass)")
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_writes_the_table_bit_for_bit(dtype) -> None:
    if dtype is jnp.float64 and not jax.config.read("jax_enable_x64"):
        pytest.skip("needs float64")
    f = _forcing(np.random.default_rng(0), 4, dtype)
    s = SoilNReplayState.initial(NL, dtype)
    for t in range(4):
        ft = jax.tree_util.tree_map(lambda x, t=t: x[t], f)
        s = soil_n_replay(s, None, ft)
        pairs = (
            (s.soil_n_out.no3, ft.sno3),
            (s.soil_n_out.nh4, ft.snh4),
            (s.soil_n_conc_out.no3_ppm, ft.no3_ppm),
            (s.soil_n_conc_out.nh4_ppm, ft.nh4_ppm),
            (s.soil_n_conc_out.kg2ppm, ft.kg2ppm),
        )
        for got, want in pairs:
            assert got.shape == (NL,) and got.dtype == jnp.dtype(dtype)
            assert np.asarray(got).tobytes() == np.asarray(want).tobytes()
        assert np.all(np.asarray(s.soil_n_conc_out.kg2ppm)[9:] == 0.0)


def test_casts_to_the_record_dtype() -> None:
    f = _forcing(np.random.default_rng(1), 1, jnp.float64)
    s = SoilNReplayState.initial(NL, jnp.float32)
    out = soil_n_replay(s, None, jax.tree_util.tree_map(lambda x: x[0], f))
    assert out.soil_n_out.no3.dtype == jnp.float32 and out.soil_n_conc_out.kg2ppm.dtype == jnp.float32


def test_bound_writes_the_ports() -> None:
    proc = bind(
        soil_n_replay,
        own="solutes",
        ports={"soil_n_out": "iface.soil_n", "soil_n_conc_out": "iface.soil_n_conc"},
        name="solutes.forcing_replay",
    )
    assert set(proc.writes) == {"iface.soil_n", "iface.soil_n_conc"}
    s0 = SoilNReplayState.initial(NL)
    g = compose(
        {
            "solutes": SoilNReplayState(),
            "iface.soil_n": s0.soil_n_out,
            "iface.soil_n_conc": s0.soil_n_conc_out,
        }
    )
    f = _forcing(np.random.default_rng(2), 1, jnp.float64)
    out = proc(g, None, jax.tree_util.tree_map(lambda x: x[0], f))
    np.testing.assert_array_equal(
        np.asarray(get_path(out, "iface.soil_n_conc.no3_ppm")), np.asarray(f.no3_ppm[0])
    )
