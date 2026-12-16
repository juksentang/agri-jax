"""CERES-Maize nitrogen uptake ``MZ_NUPTAK`` (``n_uptake``), data-free.

* the plant nitrogen balance closes on every call: ``TRNU = dSTOVN + dROOTN + TRNLOS / PLTPOP`` [g N
  plant-1], and the uptake written to P21 is ``TRNU PLTPOP 10`` [kg ha-1];
* zero supply (no soil nitrogen: Fortran's early ``RETURN``) gives no uptake, no senescence, the
  tissue nitrogen unchanged, and finite gradients in float32 and float64;
* P21 is zero in stage 6 and outside the calls and kept on the stage-5 low-population return; P18 is
  zero wherever ``MZ_NUPTAK`` does not set it (``SENESCE`` is reset every day);
* the uptake reads yesterday's root length density, the pre-growth weights of PN4 and today's soil
  nitrogen as the amounts of P20 with ``KG2PPM`` of PN7 (not PN7's concentrations); the
  concentrations it forms, ``NO3 = SNO3 KG2PPM`` (SOILNI.for:926-927), are the REAL*4 products bit
  for bit in float32 (random profiles, padded layers included).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agrijax.core.units import KG_HA_PER_G_M2
from agrijax.iface.crop import CropSoilNIn
from agrijax.processes.crop.ceres_maize.n_uptake import (
    ceres_n_uptake,
    growth_demand,
    n_uptake_kernel,
    soil_n_ppm,
)
from agrijax.testing.conformance._builtin import ceres_maize_n as cn


def needs_x64(fn):
    """Tolerances at float64 rounding (the CI float32 pass skips these)."""
    fn = pytest.mark.skipif(not jax.config.jax_enable_x64, reason="tolerances at float64 rounding")(fn)
    return pytest.mark.allow_skip(reason="float64 rounding (CI float32 pass)")(fn)


MAKE = cn.crop_maker("crops.maize.n_uptake")


def _inputs(variant: str = "vegetative", seed: int = 5, dtype=jnp.float64):
    s, p, f = MAKE(np.random.default_rng(seed), dtype, variant)
    return s, p, jax.tree_util.tree_map(lambda x: x[0], f)


def _kernel(s, p, conc=None):
    c = p.n_coef()
    g = s.growth
    pdwi, pgrort = growth_demand(s.n.pcarb, g.grort, g.carbo)
    return n_uptake_kernel(
        s.n,
        s.tissue_n_out,
        soil_n_ppm(s.soil_n_in, s.soil_n_conc_in.kg2ppm) if conc is None else conc,
        s.roots.rlv,
        jnp.asarray(s.water_in.sw),
        p.soil,
        s.phen.xstage,
        g.pltpop,
        pdwi,
        pgrort,
        s.n.ptf,
        c,
    )


@needs_x64
@pytest.mark.parametrize("variant", ["vegetative", "grain_fill"])
def test_plant_n_balance(variant: str) -> None:
    s, p, _ = _inputs(variant)
    k = _kernel(s, p)
    n = s.n
    pltpop = np.asarray(s.growth.pltpop)
    gain = np.asarray(k.stovn - n.stovn + k.rootn - n.rootn) + np.asarray(k.trnlos) / pltpop
    np.testing.assert_allclose(gain, np.asarray(k.trnu), rtol=1e-12, atol=1e-15)
    up = np.asarray(jnp.sum(k.uno3 + k.unh4, axis=-1))
    np.testing.assert_allclose(up, np.asarray(k.trnu) * pltpop * KG_HA_PER_G_M2, rtol=1e-12)
    # senesced root nitrogen of P18 is the loss of the balance [kg ha-1]
    np.testing.assert_allclose(
        np.asarray(jnp.sum(k.res_n, -1)), np.asarray(k.trnlos) * KG_HA_PER_G_M2, rtol=1e-12
    )


@needs_x64
def test_balance_over_a_season() -> None:
    traj, _, _ = cn.n_season(13, "float64", 0.2)
    c = traj["crops"]["maize"]
    up = np.asarray(traj["iface"]["n_uptake"]["maize"].no3 + traj["iface"]["n_uptake"]["maize"].nh4).sum(-1)[
        :, 0
    ]
    sen = np.asarray(traj["iface"]["crop_residue"]["maize"].root_n).sum(-1)[:, 0]
    tot = np.asarray((c.n.stovn + c.n.rootn + c.n.grainn) * c.growth.pltpop)[:, 0] * KG_HA_PER_G_M2
    gs = np.asarray(traj["iface"]["crop_tissue_n"]["maize"].grosub_stage)[:, 0]
    assert up.sum() > 10.0
    # every day after emergence: change of plant nitrogen = uptake - senesced root nitrogen
    em = int(np.argmax(gs == 1))
    d = np.arange(em + 1, len(up))
    np.testing.assert_allclose(tot[d] - tot[d - 1], up[d] - sen[d], atol=1e-9)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_zero_supply_is_finite(dtype) -> None:
    s, p, _ = _inputs("vegetative", dtype=dtype)
    z = s.soil_n_conc_in
    conc0 = z.replace(no3_ppm=jnp.zeros_like(z.no3_ppm), nh4_ppm=jnp.zeros_like(z.nh4_ppm))
    k = _kernel(s, p, conc0)
    assert float(jnp.sum(k.uno3 + k.unh4)) == 0.0 and float(jnp.sum(k.res_n)) == 0.0
    assert s.n is not None
    np.testing.assert_array_equal(np.asarray(k.stovn), np.asarray(s.n.stovn))

    def loss(no3, nh4, coef):
        out = _kernel(s, p.replace(n_coefficients=coef), conc0.replace(no3_ppm=no3, nh4_ppm=nh4))
        return jnp.sum(out.stovn + out.rootn + out.tanc + out.ranc) + jnp.sum(out.uno3 + out.res_n)

    grads = jax.grad(loss, argnums=(0, 1, 2))(conc0.no3_ppm, conc0.nh4_ppm, p.n_coef())
    for g in jax.tree_util.tree_leaves(grads):
        assert np.all(np.isfinite(np.asarray(g)))


def test_p21_and_p18_outside_the_calls() -> None:
    s, p, ft = _inputs("vegetative")
    up = s.n_uptake_out.replace(no3=s.n_uptake_out.no3 + 1.0, nh4=s.n_uptake_out.nh4 + 1.0)
    res = s.residue_out.replace(root_n=s.residue_out.root_n + 1.0, root_dm=s.residue_out.root_dm + 1.0)
    base = s.replace(n_uptake_out=up, residue_out=res)
    t = s.tissue_n_out
    for stage in (6, 0):
        out = ceres_n_uptake(
            base.replace(tissue_n_out=t.replace(grosub_stage=t.grosub_stage * 0 + stage)), p, ft
        )
        assert float(jnp.sum(out.n_uptake_out.no3)) == 0.0, stage
        assert float(jnp.sum(out.residue_out.root_n)) == 0.0, stage
        assert out.n is not None and s.n is not None
        np.testing.assert_array_equal(np.asarray(out.n.stovn), np.asarray(s.n.stovn))
    low = base.replace(
        tissue_n_out=t.replace(grosub_stage=t.grosub_stage * 0 + 5),
        growth=s.growth.replace(pltpop=s.growth.pltpop * 0 + 0.005),
    )
    out = ceres_n_uptake(low, p, ft)
    np.testing.assert_array_equal(np.asarray(out.n_uptake_out.no3), np.asarray(up.no3))
    assert float(jnp.sum(out.residue_out.root_n)) == 0.0


def test_uptake_reads_the_pregrowth_weights_and_yesterdays_rlv() -> None:
    s, p, ft = _inputs("vegetative")
    a = ceres_n_uptake(s, p, ft)
    # the post-growth root weight of the crop state is not read: changing it changes nothing
    b = ceres_n_uptake(s.replace(growth=s.growth.replace(rtwt=s.growth.rtwt * 3.0)), p, ft)
    written = lambda z: (z.n, z.n_uptake_out, z.residue_out)  # noqa: E731
    for x, y in zip(
        jax.tree_util.tree_leaves(written(a)), jax.tree_util.tree_leaves(written(b)), strict=True
    ):
        assert np.asarray(x).tobytes() == np.asarray(y).tobytes()
    # the pre-growth root weight of PN4 is
    t = s.tissue_n_out
    c = ceres_n_uptake(s.replace(tissue_n_out=t.replace(rtwt=t.rtwt * 1.5)), p, ft)
    assert c.n is not None and a.n is not None
    assert np.asarray(c.n.ranc).tobytes() != np.asarray(a.n.ranc).tobytes()
    # and the root length density it is given (the crop's roots, before today's root growth)
    d = ceres_n_uptake(s.replace(roots=s.roots.replace(rlv=s.roots.rlv * 0.5)), p, ft)
    assert np.asarray(d.n_uptake_out.no3).tobytes() != np.asarray(a.n_uptake_out.no3).tobytes()


def test_formed_ppm_is_the_real4_product() -> None:
    rng = np.random.default_rng(11)
    n_layer, n_real = 20, 13  # DSSAT's NL = 20 padded layers, 13 of them real
    for _ in range(50):
        kg2ppm = np.zeros(n_layer, np.float32)
        kg2ppm[:n_real] = (10.0 / (rng.uniform(0.9, 1.8, n_real) * rng.uniform(5.0, 40.0, n_real))).astype(
            np.float32
        )
        sno3 = np.zeros(n_layer, np.float32)
        snh4 = np.zeros(n_layer, np.float32)
        sno3[:n_real] = rng.uniform(0.0, 60.0, n_real).astype(np.float32)
        snh4[:n_real] = rng.uniform(0.0, 10.0, n_real).astype(np.float32)
        c = soil_n_ppm(CropSoilNIn(no3=jnp.asarray(sno3), nh4=jnp.asarray(snh4)), jnp.asarray(kg2ppm))
        assert np.asarray(c.no3_ppm).dtype == np.float32
        assert np.asarray(c.no3_ppm).tobytes() == (sno3 * kg2ppm).tobytes()
        assert np.asarray(c.nh4_ppm).tobytes() == (snh4 * kg2ppm).tobytes()
        assert np.asarray(c.kg2ppm).tobytes() == kg2ppm.tobytes()


def test_uptake_reads_p20_and_only_kg2ppm_of_pn7() -> None:
    s, p, ft = _inputs("vegetative")
    a = ceres_n_uptake(s, p, ft)
    written = lambda z: (z.n, z.n_uptake_out, z.residue_out)  # noqa: E731
    # PN7's concentrations are not read
    c = s.soil_n_conc_in
    b = ceres_n_uptake(
        s.replace(soil_n_conc_in=c.replace(no3_ppm=c.no3_ppm * 3.0, nh4_ppm=c.nh4_ppm * 0.0)), p, ft
    )
    for x, y in zip(
        jax.tree_util.tree_leaves(written(a)), jax.tree_util.tree_leaves(written(b)), strict=True
    ):
        assert np.asarray(x).tobytes() == np.asarray(y).tobytes()
    # P20's amounts and PN7's KG2PPM are
    sn = s.soil_n_in
    d = ceres_n_uptake(s.replace(soil_n_in=sn.replace(no3=sn.no3 * 0.5)), p, ft)
    assert np.asarray(d.n_uptake_out.no3).tobytes() != np.asarray(a.n_uptake_out.no3).tobytes()
    e = ceres_n_uptake(s.replace(soil_n_conc_in=c.replace(kg2ppm=c.kg2ppm * 0.5)), p, ft)
    assert np.asarray(e.n_uptake_out.no3).tobytes() != np.asarray(a.n_uptake_out.no3).tobytes()
