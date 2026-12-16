"""The plant nitrogen factors: ``MZ_NFACTO`` and ``NPOOL`` in the computed P10 producer, ``TCNP`` and
``TMNC`` in the crop's ``n_conc``, data-free.

* ``NFAC`` is clamped to ``[0.001, 1]``, ``NDEF3`` branches at ``NFAC = 0.8``, ``NSTRES`` changes slope
  at ``NFAC = 0.5``; the gradients are finite on both sides of each break, in float32 and float64;
* on a day without a ``MZ_NFACTO`` call the producer writes its records back bit for bit (the
  nitrogen-off case: ``CropNIn.initial`` stays ``CropNIn.initial``);
* over a synthetic season (one jitted program, compared within 2 ulp) ``TCNP`` follows **today's** ``XSTAGE`` (it changes on the day ``XSTAGE``
  changes), ``TMNC`` is frozen once ``XSTAGE >= 4``, and P10 and PN6 are ``MZ_NFACTO`` / ``NPOOL`` of
  the same day's PN4;
* ``n_tissue`` uses the ``TNLAB`` of PN6 it is given (it does not recompute it).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agrijax.iface.crop import CropNIn
from agrijax.iface.nitrogen import CropNFactor, CropTissueN
from agrijax.processes.crop.ceres_maize.n_tissue import ceres_n_tissue
from agrijax.processes.n_supply.ceres_maize_coefficients import DSSAT_NFACTO_COEFFICIENTS as C
from agrijax.processes.n_supply.ceres_maize_nfacto import (
    CeresNfactoState,
    ceres_maize_nfacto,
    n_factors,
    n_pool,
)
from agrijax.testing.conformance._builtin import ceres_maize_n as cn


def needs_x64(fn):
    """Tolerances at float64 rounding (the CI float32 pass skips these)."""
    fn = pytest.mark.skipif(not jax.config.jax_enable_x64, reason="tolerances at float64 rounding")(fn)
    return pytest.mark.allow_skip(reason="float64 rounding (CI float32 pass)")(fn)


TCNP, TMNC = 0.03, 0.01


def _nfac_of(tanc, dtype=jnp.float64):
    return n_factors(jnp.asarray(tanc, dtype), jnp.asarray(TCNP, dtype), jnp.asarray(TMNC, dtype), C)


def _tanc_for(nfac: float) -> float:
    """TANC that gives an unclamped NFAC."""
    return TCNP - (1.0 - nfac) * (TCNP - TMNC)


def test_nfac_clamp() -> None:
    assert float(_nfac_of(0.05).nfac) == 1.0
    assert float(_nfac_of(-1.0).nfac) == pytest.approx(C.nfac_min)
    assert float(_nfac_of(_tanc_for(0.37)).nfac) == pytest.approx(0.37)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_ndef3_branch_and_nstres_slope(dtype) -> None:
    eps = 1e-3
    f_lo, f_hi = _nfac_of(_tanc_for(0.8 - eps), dtype), _nfac_of(_tanc_for(0.8 + eps), dtype)
    assert float(f_lo.ndef3) == pytest.approx(C.ndef3_offset + 0.8 - eps, rel=1e-5)
    assert float(f_hi.ndef3) == 1.0

    def nstres(nfac):
        t, m = jnp.asarray(TCNP, dtype), jnp.asarray(TMNC, dtype)
        return n_factors(jnp.asarray(_tanc_for(0.0), dtype) + nfac * (TCNP - TMNC), t, m, C).nstres

    g_lo = jax.grad(nstres)(jnp.asarray(0.5 - eps, dtype))
    g_hi = jax.grad(nstres)(jnp.asarray(0.5 + eps, dtype))
    assert float(g_lo) == pytest.approx(C.nstres_low_slope, rel=1e-4)
    assert float(g_hi) == pytest.approx(C.nstres_high_slope, rel=1e-4)
    for x in (0.0005, 0.5 - eps, 0.5 + eps, 0.8 - eps, 0.8 + eps, 0.999, 1.2):
        for k in ("nfac", "agefac", "ndef3", "nstres"):
            g = jax.grad(lambda t, k=k: getattr(_nfac_of(t, dtype), k))(jnp.asarray(_tanc_for(x), dtype))
            assert np.isfinite(float(g)), (x, k)


def test_no_call_day_writes_the_records_back() -> None:
    s = CeresNfactoState.initial(2)
    t = CropTissueN.zeros(2)  # grosub_stage = 0: no MZ_NFACTO call
    out = ceres_maize_nfacto(s.replace(tissue_n_in=t), None, None)
    for a, b in zip(
        jax.tree_util.tree_leaves(out.n_out), jax.tree_util.tree_leaves(CropNIn.initial(2)), strict=True
    ):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
    for a, b in zip(
        jax.tree_util.tree_leaves(out.nfac_out),
        jax.tree_util.tree_leaves(CropNFactor.initial(2)),
        strict=True,
    ):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()


@pytest.fixture(scope="module")
def season():
    return cn.n_season(11, "float64", 0.05)


def _crop(traj):
    return traj["crops"]["maize"]


@needs_x64
def test_tcnp_follows_todays_xstage_and_tmnc_freezes(season) -> None:
    traj, _, p = season
    c = _crop(traj)
    t = traj["iface"]["crop_tissue_n"]["maize"]
    x = np.asarray(c.phen.xstage)[:, 0]
    gs = np.asarray(t.grosub_stage)[:, 0]
    tcnp = np.asarray(t.tcnp)[:, 0]
    sp = p["crop"].n_coef().species
    on = gs > 0
    assert on.sum() > 60
    want = np.exp(np.asarray(sp.ctcnp1) - np.asarray(sp.ctcnp2) * x) / 100.0
    np.testing.assert_allclose(tcnp[on], want[on], rtol=1e-12)
    changed = on & np.r_[False, np.diff(x) != 0] & np.r_[False, on[:-1]]
    assert changed.sum() > 30
    np.testing.assert_array_less(0.0, np.abs(np.diff(tcnp))[changed[1:]])
    tmnc = np.asarray(t.tmnc)[:, 0]
    frozen = on & (x >= 4.0)
    first = int(np.argmax(frozen))
    assert frozen.sum() > 10
    np.testing.assert_array_equal(tmnc[frozen], tmnc[first])


@needs_x64
def test_p10_and_pn6_are_mz_nfacto_of_the_same_days_pn4(season) -> None:
    traj, _, _ = season
    t = traj["iface"]["crop_tissue_n"]["maize"]
    p10 = traj["iface"]["crop_n"]["maize"]
    pn6 = traj["iface"]["crop_nfac"]["maize"]
    on = np.asarray(t.grosub_stage)[:, 0] > 0
    f = n_factors(t.tanc, t.tcnp, t.tmnc, C)
    rec, npool = n_pool(t, f.nfac, C)
    for got, want in (
        (p10.nstres, f.nstres),
        (p10.agefac, f.agefac),
        (p10.ndef3, f.ndef3),
        (p10.npool, npool),
    ):
        # the season is one jitted program, the recomputation eager: fused multiply-adds round once
        np.testing.assert_allclose(np.asarray(got)[on], np.asarray(want)[on], rtol=4e-16, atol=0)
    for k in ("nfac", "xnf", "tnlab", "rnlab", "npool1", "npool2"):
        np.testing.assert_allclose(
            np.asarray(getattr(pn6, k))[on],
            np.asarray(getattr(rec, k))[on],
            rtol=4e-16,
            atol=1e-18,
            err_msg=k,
        )
    assert float(np.min(np.asarray(p10.nstres)[on])) < 1.0, "the scaled-down soil nitrogen stresses the crop"


def test_n_tissue_reads_tnlab_from_pn6() -> None:
    make = cn.crop_maker("crops.maize.n_tissue")
    s, p, f = make(np.random.default_rng(3), jnp.float64, "grain_fill")
    ft = jax.tree_util.tree_map(lambda x: x[0], f)
    base = ceres_n_tissue(s, p, ft)
    s2 = s.replace(nfac_in=s.nfac_in.replace(tnlab=s.nfac_in.tnlab * 1e-3))
    other = ceres_n_tissue(s2, p, ft)
    assert base.n is not None and other.n is not None and s.n is not None
    moved = np.asarray(base.n.stovn) != np.asarray(other.n.stovn)
    assert moved.any(), "the grain nitrogen block depends on the TNLAB it is given"
    # stover + root + grain nitrogen is conserved by the transfer, whatever TNLAB says
    for out in (base, other):
        assert out.n is not None
        tot0 = np.asarray(s.n.stovn + s.n.rootn + s.n.grainn)
        tot1 = np.asarray(out.n.stovn + out.n.rootn + out.n.grainn)
        np.testing.assert_allclose(tot1, tot0, rtol=1e-13, atol=1e-15)
