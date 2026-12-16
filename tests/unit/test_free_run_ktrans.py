"""The crop's SPAM coefficients in the free run: ``KSEVAP``, ``KTRANS`` and the ``TRATIO`` C3/C4 switch.

CERES-Maize hands SPAM one extinction coefficient (``KSEVAP = KTRANS = KEP``) and the C4 curve of
``TRATIO``; CROPGRO hands ``KSEVAP = -99`` (the old ``PSE`` form), ``KTRANS = KEP`` of the species
file (``CROPGRO.for:246-247``, ``IPPLNT.for:328``) and the C3 ``RLF``/``RLFC`` branch
(``TRANS.for:241-250``). Checked without data:

* maize inputs: ``ktrans`` defaults to ``ksevap``, ``c4`` to ``True``; the day's params equal, bit for
  bit, the ones built before the two fields existed (``day_params(..., ktrans=ksevap)`` without
  ``c4``), and so does ``SpamParams``;
* C3 inputs with their own ``KTRANS`` (``KSEVAP = -99``, ``KTRANS = 0.5``, ``c4 = False``) are accepted, by the
  inputs and by the ``SPAM`` entry table check, and give ``SpamParams.c4 is False``;
* ``TRATIO`` is 1 in both branches at 330 ppm (``RLFC = RLF``) and the C3 and C4 values differ at
  550 ppm.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agrijax.models.day_dssat486 import DssatSite, day_params
from agrijax.processes.pet.spam_dssat import SPAM_COEFFICIENTS, SpamParams, transpiration_ratio
from agrijax.sites.dssat_free_run import SOIL_VALUES, FreeRunInputs, spam_extinction
from agrijax.testing.conformance._builtin import crop as crop_case

KEP = 0.6854839
CO2_REF = SPAM_COEFFICIENTS.trans.co2_ref


def _site() -> DssatSite:
    ds = np.asarray([5.0, 15.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0, 210.0])
    nl = ds.shape[0]
    return DssatSite(
        dlayr=np.diff(np.concatenate([[0.0], ds])),
        ds=ds,
        ll=np.full(nl, 0.025),
        dul=np.full(nl, 0.09),
        sat=np.full(nl, 0.23),
        swcn=np.full(nl, 7.4),
        cn=60.0,
        swcon=0.65,
        salb=0.18,
        u=2.0,
    )


def _inputs(**kw) -> FreeRunInputs:
    return FreeRunInputs(
        key="SYNTH_t01", exp="SYNTH", trno=1, out=None, cultivar="IB0035",
        params_crop=crop_case.params(jnp.float64, crop_case.START + 5), forcing_crop=None,
        summary={}, nl=9, mesev="R", site=_site(), soildyn=False, series={}, sw0=np.zeros(9),
        snow0=0.0, mulch0=0.0, mulch_evap0=0.0, **kw,
    )  # fmt: skip


def _same(a, b) -> None:
    la, ta = jax.tree.flatten(a)
    lb, tb = jax.tree.flatten(b)
    assert ta == tb
    for x, y in zip(la, lb, strict=True):
        x, y = np.asarray(x), np.asarray(y)
        assert x.dtype == y.dtype and x.shape == y.shape and np.array_equal(x, y, equal_nan=True)


def test_maize_inputs_unchanged() -> None:
    x = _inputs(ksevap=KEP)
    assert x.ktrans == KEP and x.c4 is True
    p = x.params()
    old = day_params(x.site, x.params_crop, ksevap=KEP, ktrans=KEP, soil_values=SOIL_VALUES)
    _same(p, old)
    _same(p["spam"], SpamParams(ksevap=jnp.asarray(KEP), ktrans=jnp.asarray(KEP)))
    assert p["spam"].c4 is True and old["spam"].c4 is True


def test_c3_inputs_with_their_own_ktrans() -> None:
    x = _inputs(ksevap=-99.0, ktrans=0.5, c4=False)
    sp = x.params()["spam"]
    assert sp.c4 is False
    assert float(sp.ksevap) == -99.0 and float(sp.ktrans) == 0.5
    rest = day_params(x.site, x.params_crop, ksevap=-99.0, ktrans=0.5, soil_values=SOIL_VALUES)
    _same(
        {k: v for k, v in x.params().items() if k != "spam"}, {k: v for k, v in rest.items() if k != "spam"}
    )


def test_spam_table_extinction() -> None:
    n = 4
    assert spam_extinction("MZ", {"KSEVAP": np.full(n, KEP), "KTRANS": np.full(n, KEP)}) == (KEP, KEP)
    assert spam_extinction("C3", {"KSEVAP": np.full(n, -99.0), "KTRANS": np.full(n, 0.5)}) == (-99.0, 0.5)
    with pytest.raises(ValueError, match="changes during the season"):
        spam_extinction("C3", {"KSEVAP": np.full(n, -99.0), "KTRANS": np.asarray([0.5, 0.5, 0.6, 0.5])})


@pytest.mark.parametrize(
    "dtype",
    [
        jnp.float32,
        pytest.param(jnp.float64, marks=pytest.mark.allow_skip(reason="float64 needs x64 (CI float32 pass)")),
    ],
)
def test_tratio_c3_c4(dtype) -> None:
    if dtype == jnp.float64 and not jax.config.jax_enable_x64:
        pytest.skip("float64 needs x64")
    a = lambda v: jnp.asarray(v, dtype)  # noqa: E731
    tavg, wind, lai = a(22.0), a(150.0), a(3.0)
    for c4 in (True, False):
        r = transpiration_ratio(a(CO2_REF), tavg, wind, lai, c4=c4)
        assert float(r) == pytest.approx(1.0, rel=0, abs=4 * float(jnp.finfo(dtype).eps))
    c3 = float(transpiration_ratio(a(550.0), tavg, wind, lai, c4=False))
    c4_ = float(transpiration_ratio(a(550.0), tavg, wind, lai, c4=True))
    assert c3 != pytest.approx(c4_, rel=1e-3)
    assert 0.0 < c3 < 1.0 and 0.0 < c4_ < 1.0
