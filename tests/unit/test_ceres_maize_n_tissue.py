"""CERES-Maize tissue nitrogen entries ``n_conc``, ``n_tissue``, ``n_floor`` and the module order, data-free.

* the entries run in DSSAT's order (MZ_CERES / MZ_GROSUB): phenology, stress, ``n_conc``, the P10
  producer, growth, ``n_tissue``, ``n_uptake``, ``n_floor``, roots, publish;
* on the emergence day PN4 carries the growth entry's emergence values bit for bit (the same
  ``emergence_init`` call), and the emergence nitrogen ``STOVN = STOVWT TANCE``, ``ROOTN = RTWT RANCE``;
* ``PCARB`` of ``n_conc`` is the potential assimilation of the growth's ``assimilation`` (pinned bit
  for bit through ``CARBO``);
* the grain nitrogen block conserves stover + root + grain nitrogen, runs only on stage-5 days, and
  ``n_floor`` keeps ``STOVN >= 0``;
* readouts ``WTNCAN``, ``WTNSD``, ``GNUP``, ``XGNP`` are consistent with the state; the readouts of
  ``MZ_GROSUB.for:1897-1951`` (``WTNLF``, ``WTNST``, ``WTNVEG``, ``PCNL``, ``PCNGRN``, ``PCNVEG``,
  ``PCNST``, ``PCNRT``) are 0 behind their gates (zero ``LFWT``, ``STMWT``, ``RTWT``, ``GRNWT``,
  ``PLTPOP``), finite with finite gradients there, in float32 and float64;
* ``WTNUP`` grows by ``TRNU PLTPOP`` on the days the pass reaches the state update and is kept on
  the maturity day (the return of MZ_GROSUB.for:1014-1016) and in stage 6.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agrijax.core.units import KG_HA_PER_G_M2
from agrijax.processes.crop.ceres_maize import ceres_growth_nstress_replay
from agrijax.processes.crop.ceres_maize.grosub_day import grosub_blocks
from agrijax.processes.crop.ceres_maize.grosub_stages import assimilation
from agrijax.processes.crop.ceres_maize.n_coefficients import DSSAT_N_COEFFICIENTS
from agrijax.processes.crop.ceres_maize.n_model import N_CROP_ENTRIES
from agrijax.processes.crop.ceres_maize.n_state import CeresNState
from agrijax.processes.crop.ceres_maize.n_tissue import (
    ceres_n_conc,
    ceres_n_floor,
    ceres_n_tissue,
    grosub_stage,
    n_readouts,
    potential_assimilation,
    readout_values,
)
from agrijax.processes.crop.ceres_maize.n_uptake import ceres_n_uptake
from agrijax.testing.conformance._builtin import ceres_maize_n as cn


def needs_x64(fn):
    """Tolerances at float64 rounding (the CI float32 pass skips these)."""
    fn = pytest.mark.skipif(not jax.config.jax_enable_x64, reason="tolerances at float64 rounding")(fn)
    return pytest.mark.allow_skip(reason="float64 rounding (CI float32 pass)")(fn)


ORDER = (
    "crops.{slot}.phenology",
    "crops.{slot}.stress",
    "crops.{slot}.n_conc",
    "n_supply.{slot}.ceres_maize_nfacto",
    "crops.{slot}.growth",
    "crops.{slot}.n_tissue",
    "crops.{slot}.n_uptake",
    "crops.{slot}.n_floor",
    "crops.{slot}.roots",
    "crops.{slot}.publish",
)


def test_entry_order() -> None:
    assert tuple(e.name for e in N_CROP_ENTRIES) == ORDER
    assert cn.CROP_N_STEPS == ORDER
    model = cn.n_assembly()
    names = [p.name for p in model.processes]
    pos = {n: i for i, n in enumerate(names)}
    order = [o.format(slot="maize") for o in ORDER]
    assert [pos[o] for o in order] == sorted(pos[o] for o in order)
    flows = set(model.dataflow())
    for writer, reader, path in (
        ("crops.maize.n_conc", "n_supply.maize.ceres_maize_nfacto", "iface.crop_tissue_n.maize"),
        ("n_supply.maize.ceres_maize_nfacto", "crops.maize.growth", "iface.crop_n.maize"),
        ("n_supply.maize.ceres_maize_nfacto", "crops.maize.n_tissue", "iface.crop_nfac.maize"),
        ("solutes.forcing_replay", "crops.maize.n_uptake", "iface.soil_n_conc.kg2ppm"),
        ("solutes.forcing_replay", "crops.maize.roots", "iface.soil_n_conc.kg2ppm"),
        ("crops.maize.soil_n_identity", "crops.maize.n_uptake", "iface.crop_soil_n.maize"),
        ("crops.maize.soil_n_identity", "crops.maize.roots", "iface.crop_soil_n.maize"),
    ):
        assert (writer, reader, path) in flows, (writer, reader, path)
    assert cn.n_day().lag_report(model).used == ()


def _emergence_pre():
    traj, f, p = cn.n_season(17, "float64")
    gs = np.asarray(traj["iface"]["crop_tissue_n"]["maize"].grosub_stage)[:, 0]
    d = int(np.argmax(gs == 1))  # first day MZ_GROSUB runs: the emergence day
    st = np.asarray(traj["crops"]["maize"].phen.stgdoy)[d, 0, 8]
    assert st == int(np.asarray(f["crop"].yrdoy)[d])
    g = jax.tree_util.tree_map(lambda x: x[d - 1], traj)
    ft = jax.tree_util.tree_map(lambda x: x[d], f)
    procs = cn.n_entries()
    for name in (
        "solutes.forcing_replay",
        "crops.maize.soil_n_identity",
        "crops.maize.water_replay",
        "crops.maize.snow_replay",
        "crops.maize.phenology",
        "crops.maize.stress",
    ):
        g = procs[name](g, p, ft)
    return cn.crop_view(g), p["crop"], ft["crop"]


def test_emergence_day_pn4_is_the_growth_entrys_emergence() -> None:
    s, p, ft = _emergence_pre()
    out = ceres_n_conc(s, p, ft)
    t = out.tissue_n_out
    d = grosub_blocks(s, p, ft, p.coef().grosub, s.stress.swfac)
    em = d.em
    assert np.asarray(t.stovwt).tobytes() == np.asarray(em.lfwt + em.stmwt).tobytes()
    assert np.asarray(t.rtwt).tobytes() == np.asarray(em.rtwt).tobytes()
    sp = p.n_coef().species
    np.testing.assert_array_equal(np.asarray(t.tanc), np.asarray(sp.tance))
    assert out.n is not None
    np.testing.assert_array_equal(np.asarray(out.n.stovn), np.asarray((em.lfwt + em.stmwt) * sp.tance))
    np.testing.assert_array_equal(np.asarray(out.n.rootn), np.asarray(sp.rance * em.rtwt))
    assert float(t.stovwt[0]) > 0.0 and int(t.grosub_stage[0]) == 1
    # the growth entry of the same day starts from the same emergence weights
    grown = ceres_growth_nstress_replay(out, p, ft)
    assert float(grown.growth.rtwt[0]) != float(t.rtwt[0])


def test_pcarb_is_the_growths_potential_assimilation() -> None:
    for variant in ("vegetative", "grain_fill"):
        s, p, f = cn.crop_maker("crops.maize.n_conc")(np.random.default_rng(1), jnp.float64, variant)
        ft = jax.tree_util.tree_map(lambda x: x[0], f)
        g, spe = s.growth, p.species
        pc = potential_assimilation(ft.srad, ft.co2, g.lai, g.pltpop, p.rowspc, p.cultivar.rue, spe, p)
        carbo = assimilation(
            ft.srad, ft.tmax, ft.tmin, ft.co2, g.lai, g.pltpop, p.rowspc, s.stress.swfac,
            p.soil.slpf, p.cultivar.rue, spe, p.coef().grosub,
        )  # fmt: skip
        c = p.coef().grosub
        tavgd = c.tavgd_tmin_w * ft.tmin + c.tavgd_tmax_w * ft.tmax
        from agrijax.core.grad import curv_lin

        pr = spe.prftc
        prft = jnp.clip(curv_lin(pr[..., 0], pr[..., 1], pr[..., 2], pr[..., 3], tavgd), 0.0, 1.0)
        again = jnp.maximum(pc * jnp.minimum(prft, s.stress.swfac) * p.soil.slpf, 0.0)
        assert np.asarray(again).tobytes() == np.asarray(carbo).tobytes()


@needs_x64
def test_grain_n_block_conserves_and_runs_in_stage_5_only() -> None:
    for variant, stage5 in (("vegetative", False), ("grain_fill", True)):
        s, p, f = cn.crop_maker("crops.maize.n_tissue")(np.random.default_rng(2), jnp.float64, variant)
        ft = jax.tree_util.tree_map(lambda x: x[0], f)
        out = ceres_n_tissue(s, p, ft)
        assert s.n is not None and out.n is not None
        assert (int(s.tissue_n_out.grosub_stage[0]) == 5) == stage5
        if not stage5:
            for a, b in zip(jax.tree_util.tree_leaves(s.n), jax.tree_util.tree_leaves(out.n), strict=True):
                assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
            continue
        assert float(out.n.grainn[0]) > float(s.n.grainn[0])
        tot0 = np.asarray(s.n.stovn + s.n.rootn + s.n.grainn)
        tot1 = np.asarray(out.n.stovn + out.n.rootn + out.n.grainn)
        np.testing.assert_allclose(tot1, tot0, rtol=1e-13)


@needs_x64
def test_n_floor() -> None:
    s, p, f = cn.crop_maker("crops.maize.n_floor")(np.random.default_rng(4), jnp.float64, "vegetative")
    ft = jax.tree_util.tree_map(lambda x: x[0], f)
    assert s.n is not None
    neg = s.replace(n=s.n.replace(stovn=s.n.stovn * 0 - 0.1))
    out = ceres_n_floor(neg, p, ft)
    assert out.n is not None
    np.testing.assert_array_equal(np.asarray(out.n.stovn), 0.0)
    off = neg.replace(
        tissue_n_out=neg.tissue_n_out.replace(grosub_stage=neg.tissue_n_out.grosub_stage * 0 + 6)
    )
    out6 = ceres_n_floor(off, p, ft)
    assert out6.n is not None
    np.testing.assert_array_equal(np.asarray(out6.n.stovn), -0.1)


def test_readouts() -> None:
    traj, _, _ = cn.n_season(19, "float64")
    s = jax.tree_util.tree_map(lambda x: x[-1], traj["crops"]["maize"])
    r = n_readouts(s)
    assert s.n is not None
    np.testing.assert_allclose(np.asarray(r["wtnsd"]), np.asarray(s.n.grainn * s.growth.pltpop))
    assert float(r["gnup"][0]) > 0.0 and 0.5 < float(r["xgnp"][0]) < 3.0
    for k, v in r.items():
        assert np.all(np.isfinite(np.asarray(v))), k
    np.testing.assert_allclose(np.asarray(r["wtnveg"]), np.asarray(r["wtnlf"] + r["wtnst"]), rtol=1e-15)
    pct = DSSAT_N_COEFFICIENTS.grosub.xgnp_percent
    lfwt, stmwt = np.asarray(s.growth.leaf.mass[..., 0]), np.asarray(s.growth.stmwt)
    np.testing.assert_allclose(
        np.asarray(r["pcnveg"]),
        np.asarray(s.n.stovn) / (lfwt + stmwt) * pct,
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        np.asarray(r["pcnrt"]), np.asarray(s.n.rootn / s.growth.rtwt) * pct, rtol=1e-12
    )
    up = traj["iface"]["n_uptake"]["maize"]
    total = np.asarray(up.no3 + up.nh4).sum(axis=(0, -1))
    np.testing.assert_allclose(np.asarray(r["wtnup"]) * KG_HA_PER_G_M2, total, rtol=1e-10)


#: the readouts of MZ_GROSUB.for:1897-1951 behind a weight or population gate
GATED = ("wtnlf", "wtnst", "wtnveg", "pcnl", "pcngrn", "pcnveg", "pcnst", "pcnrt")
#: (zeroed input, readouts that must be 0)
GATES = {
    "lfwt": ("pcnl",),
    "stmwt": ("pcnst",),
    "rtwt": ("pcnrt",),
    "grnwt": ("pcngrn",),
    "pltpop": ("wtnlf", "wtnst", "wtnveg", "pcnl", "pcngrn", "pcnveg", "pcnst"),
    "veg": ("wtnlf", "wtnst", "wtnveg", "pcnl", "pcnveg", "pcnst"),
}


def _readout_inputs(dtype) -> dict[str, jax.Array]:
    one = lambda v: jnp.asarray([v], dtype)  # noqa: E731
    return {
        "lfwt": one(40.0), "stmwt": one(60.0), "grnwt": one(80.0), "rtwt": one(20.0), "pltpop": one(7.0),
        "ears": one(7.0), "stovn": one(1.2), "grainn": one(1.1), "rootn": one(0.2), "wtnup": one(18.0),
    }  # fmt: skip


def _readouts(x: dict[str, jax.Array]) -> dict[str, jax.Array]:
    z = jnp.zeros_like(x["stovn"])
    n = CeresNState(
        stovn=x["stovn"], rootn=x["rootn"], grainn=x["grainn"], tanc=z, ranc=z, vanc=z, vmnc=z, tcnp=z,
        tmnc=z, pcarb=z, ptf=z, wtnup=x["wtnup"],
    )  # fmt: skip
    gc = DSSAT_N_COEFFICIENTS.as_arrays(x["stovn"].dtype).grosub
    return readout_values(n, x["lfwt"], x["stmwt"], x["grnwt"], x["rtwt"], x["pltpop"], x["ears"], gc)


@pytest.mark.allow_skip(reason="the float64 case needs jax_enable_x64 (skipped in the float32 pass)")
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("gate", sorted(GATES))
def test_readout_gates_are_zero_and_finite(gate: str, dtype) -> None:
    if dtype is jnp.float64 and not jax.config.jax_enable_x64:
        pytest.skip("needs float64")
    x = _readout_inputs(dtype)
    zeroed = ("lfwt", "stmwt") if gate == "veg" else (gate,)
    for k in zeroed:
        x[k] = jnp.zeros_like(x[k])
    r = _readouts(x)
    for k in GATED:
        v = np.asarray(r[k])
        assert v.dtype == np.dtype(dtype) and np.all(np.isfinite(v)), k
    for k in GATES[gate]:
        assert float(r[k][0]) == 0.0, (gate, k)
    open_ = _readouts(_readout_inputs(dtype))
    for k in GATED:
        assert float(open_[k][0]) > 0.0, k

    def loss(y: dict[str, jax.Array]) -> jax.Array:
        out = _readouts(y)
        return sum((jnp.sum(out[k]) for k in GATED), jnp.zeros((), dtype))

    for k, g in jax.grad(loss)(x).items():
        assert np.all(np.isfinite(np.asarray(g))), (gate, k)


@needs_x64
def test_wtnup_grows_on_update_days_and_is_kept_on_the_maturity_day() -> None:
    s, p, f = cn.crop_maker("crops.maize.n_uptake")(np.random.default_rng(3), jnp.float64, "vegetative")
    ft = jax.tree_util.tree_map(lambda x: x[0], f)
    assert s.n is not None
    s = s.replace(n=s.n.replace(wtnup=s.n.wtnup + 5.0))
    t = s.tissue_n_out
    out = ceres_n_uptake(s, p, ft)
    assert out.n is not None
    gain = np.asarray(out.n.wtnup - s.n.wtnup)
    up = np.asarray(jnp.sum(out.n_uptake_out.no3 + out.n_uptake_out.nh4, axis=-1))
    assert float(gain[0]) > 0.0
    np.testing.assert_allclose(gain * KG_HA_PER_G_M2, up, rtol=1e-12)
    # the maturity day: MZ_GROSUB returns at :1014-1016, PN4 carries grosub_stage 0
    yrdoy = jnp.asarray(ft.yrdoy)
    gs = grosub_stage(s.phen.istage, yrdoy + jnp.zeros_like(s.phen.mdate), yrdoy)
    assert int(gs[0]) == 0
    for stage in (gs, t.grosub_stage * 0 + 6):
        kept = ceres_n_uptake(s.replace(tissue_n_out=t.replace(grosub_stage=stage)), p, ft)
        assert kept.n is not None
        assert np.asarray(kept.n.wtnup).tobytes() == np.asarray(s.n.wtnup).tobytes()
