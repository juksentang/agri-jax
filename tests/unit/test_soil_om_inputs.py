"""The organic-matter records of :func:`agrijax.sites.soil_om_inputs.soil_om_inputs`, data-free, on the
synthetic fixtures (``tests/fixtures/dssat/n``):

* :class:`SoilOmInitial`: the initial residue as ``SoilOrg_init`` reads it, the ``IPSOIL`` chemistry of
  the previous crop and of the simulated crop, ``OC``/``TOTN``/``BD``/``DMOD`` of ``SOILDYN`` on the
  DSSAT layers, padded to ``NL``; both precisions;
* :class:`SoilOmAdditions` one row per day, empty without a residue level;
* refused: an initial residue with a surface share (``ICRIP < 100``), an applied residue with a
  surface share; a fully incorporated application only with the validation switch off;
* a layer without organic carbon takes ``SOILDYN``'s texture estimate (SOILDYN.for:674-711), the
  ``OC`` of :func:`soil_n_properties`, and the season start is finite;
* the records feed ``soil_om_initial`` (the state of the season start is finite).
"""

from __future__ import annotations

import copy
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agrijax.core.dims import check_tree_dims
from agrijax.io.dssat import read_sol
from agrijax.io.dssat.native_n import ipsoil, read_residue_table, soil_n_properties, sol_n_columns, yrdoy_add
from agrijax.io.dssat.native_soil import NL, native_soil
from agrijax.processes.soil_om.init import soil_om_initial
from agrijax.processes.soil_om.state import SoilOmParams
from agrijax.sites.soil_n_inputs import soil_n_inputs
from agrijax.sites.soil_om_inputs import soil_om_inputs

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "dssat" / "n"
FILEX = FIX / "NTST9001.MZX"
RESCH = FIX / "RESCH_TEST.SDA"
FERCH = FIX / "FERCH_TEST.SDA"


def _days(first: int, n: int) -> list[int]:
    out = [first]
    for _ in range(n - 1):
        out.append(yrdoy_add(out[-1], 1))
    return out


@pytest.fixture(scope="module")
def soil():
    p = read_sol(FIX / "NTEST.SOL", dssat_spans=True)["NT00000001"]
    full = copy.deepcopy(p)
    oc = full.layers["SLOC"].to_numpy(dtype=float)
    full.layers["SLOC"] = np.where(oc > 0, oc, 0.3)  # the fixture leaves one layer's OC missing
    return p, full, native_soil(full, "3")


def _run(soil, trt: int, dtype=np.float32):
    _, full, layers = soil
    return soil_om_inputs(
        FILEX,
        trt,
        full,
        layers,
        days=_days(1990090, 15),
        crop="MZ",
        residue_file=RESCH,
        fertilizer_file=FERCH,
        dtype=dtype,
    )


@pytest.mark.allow_skip(reason="the float64 case needs jax_enable_x64 (skipped in the float32 pass)")
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_initial_record(soil, dtype) -> None:
    if dtype is jnp.float64 and not jax.config.read("jax_enable_x64"):
        pytest.skip("needs float64")
    _, full, layers = soil
    ini, add = _run(soil, 1, dtype)
    assert (float(ini.icres), float(ini.icrip), float(ini.icrid)) == (1200.0, 100.0, 20.0)
    assert float(ini.icrt) == 150.0 and float(ini.icnod) == 0.0
    table = read_residue_table(RESCH)
    prev, crop = ipsoil(table, crop="MZ"), ipsoil(table, crop="MZ")
    np.testing.assert_array_equal(np.asarray(ini.init_frac, np.float32), [prev.prcho, prev.prcel, prev.prlig])
    np.testing.assert_array_equal(np.asarray(ini.sen_frac, np.float32), [crop.prcho, crop.prcel, crop.prlig])
    assert np.float32(ini.init_rcn) == prev.rcn
    props = soil_n_properties(sol_n_columns(full), layers)
    nl = layers.nl
    np.testing.assert_array_equal(np.asarray(ini.oc, np.float32)[:nl], props.oc)
    np.testing.assert_array_equal(np.asarray(ini.bd, np.float32)[:nl], props.bd)
    np.testing.assert_array_equal(np.asarray(ini.totn, np.float32)[:nl], props.totn)
    assert np.all(np.asarray(ini.oc)[nl:] == 0.0) and ini.oc.shape == (NL,) and ini.oc.dtype == dtype
    assert not bool(jnp.any(add.res_day)) and float(jnp.sum(add.res_wt)) == 0.0
    assert check_tree_dims({"i": ini, "a": add}) == {"n_layer": NL, "T": 15}
    nin, _ = soil_n_inputs(
        FILEX, 1, full, layers, days=_days(1990090, 15), fertilizer_file=FERCH, dtype=dtype
    )
    s = soil_om_initial(SoilOmParams(initial=ini, n_initial=nin), np.r_[layers.dlayr, np.zeros(NL - nl)],
                        np.r_[layers.ds, np.zeros(NL - nl)], dtype=dtype)  # fmt: skip
    for x in (s.fpool, s.fon, s.ssomc, s.ssome, s.som_flux.somlitc):
        assert np.all(np.isfinite(np.asarray(x)))
    np.testing.assert_allclose(float(jnp.sum(s.fpool)), 1200.0 + 150.0, rtol=1e-5)


@pytest.mark.parametrize(
    ("trt", "word"),
    [(7, "ICRIP < 100"), (13, "left on the surface")],
)
def test_refused(soil, trt: int, word: str) -> None:
    with pytest.raises(NotImplementedError, match=word):
        _run(soil, trt)


def test_incorporated_refused_with_the_switch_off(soil, monkeypatch) -> None:
    import agrijax.io.dssat.native_n as native_n

    monkeypatch.setattr(native_n, "INCORPORATED_RESIDUES_VALIDATED", False)
    with pytest.raises(NotImplementedError, match="OM_Place is ported but not yet validated"):
        _run(soil, 6)


def test_missing_organic_carbon_estimated(soil) -> None:
    p, _, _ = soil  # the fixture's 30-60 cm layer has no OC
    layers = native_soil(p, "3")
    ini, _ = soil_om_inputs(
        FILEX,
        1,
        p,
        layers,
        days=_days(1990090, 3),
        crop="MZ",
        residue_file=RESCH,
        fertilizer_file=FERCH,
        dtype=np.float32,
    )
    props = soil_n_properties(sol_n_columns(p), layers)
    nl = layers.nl
    assert props.oc_estimated.tolist() == [False, False, False, True, False]
    est = np.float32(np.float32(np.float32(0.15) * np.float32(20.0 + 30.0)) + np.float32(0.69)) / np.float32(
        10.0
    )
    np.testing.assert_array_equal(
        np.asarray(ini.oc, np.float32)[:nl], np.asarray([1.2, 0.8, 0.5, est, 0.1], np.float32)
    )
    nin, _ = soil_n_inputs(
        FILEX, 1, p, layers, days=_days(1990090, 3), fertilizer_file=FERCH, dtype=np.float32
    )
    s = soil_om_initial(SoilOmParams(initial=ini, n_initial=nin), np.r_[layers.dlayr, np.zeros(NL - nl)],
                        np.r_[layers.ds, np.zeros(NL - nl)], dtype=np.float32)  # fmt: skip
    for x in (s.fpool, s.fon, s.ssomc, s.ssome):
        assert np.all(np.isfinite(np.asarray(x)))
