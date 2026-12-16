"""The soil-nitrogen records of :func:`agrijax.sites.soil_n_inputs.soil_n_inputs` and the
``nitrogen=`` gate of the native inputs, data-free.

* ``nitrogen="off"`` (the default) leaves every native-input answer as it was: the refusal list of
  :func:`unsupported_features` does not change and needs no fertiliser table, and the soil read
  (``read_sol``) gives the same layers whether or not the new ``unread`` record is looked at;
* with ``nitrogen="ceres"`` an initial surface residue left on the surface (``ICRIP < 100``) and
  applied residues (``*RESIDUES``) with a surface share are refused; a fully incorporated application
  is admitted (``OM_Place`` validated; refused with the validation switch off);
* the records: :class:`SoilNInitial` with ``SOILDYN``'s defaults of ``PH``, ``CEC``, ``ADCOEF`` on a
  fixture soil with ``-99`` and out-of-range entries, padded to ``NL`` layers; :class:`SoilNAdditions`
  one row per day; both in the requested float precision, ``REAL*4`` values.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agrijax.core.dims import check_tree_dims
from agrijax.iface.nitrogen import SoilNAdditions, SoilNInitial
from agrijax.io.dssat import read_filex, read_sol
from agrijax.io.dssat.native_management import unsupported_features
from agrijax.io.dssat.native_n import read_fertilizer_materials, yrdoy_add
from agrijax.io.dssat.native_soil import NL, native_soil
from agrijax.sites.soil_n_inputs import soil_n_inputs

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "dssat" / "n"
FILEX = FIX / "NTST9001.MZX"
FERCH = FIX / "FERCH_TEST.SDA"
F = np.float32


def _days(first: int, n: int) -> list[int]:
    out = [first]
    for _ in range(n - 1):
        out.append(yrdoy_add(out[-1], 1))
    return out


@pytest.fixture(scope="module")
def soil():
    p = read_sol(FIX / "NTEST.SOL", dssat_spans=True)["NT00000001"]
    return p, native_soil(p, "3")


def test_off_is_the_default_and_unchanged() -> None:
    x = read_filex(FILEX)
    m = read_fertilizer_materials(FERCH)
    for t in range(1, 13):
        off = unsupported_features(x, t)
        assert unsupported_features(x, t, nitrogen="off") == off
        ceres = unsupported_features(x, t, nitrogen="ceres", fertilizer_materials=m)
        # "ceres" only adds, except that it states the applied residues in its own terms (and admits a
        # fully incorporated one): a residue refusal of "ceres" only where "off" refuses the residues
        res = [r for r in off if r.startswith("organic residue applications")]
        assert [r for r in ceres if r in off] == [r for r in off if r not in res]
        assert bool(res) or not any("residue" in r and "ICRIP" not in r for r in ceres)
    with pytest.raises(ValueError):
        unsupported_features(x, 1, nitrogen="century")
    with pytest.raises(ValueError, match="FERCH"):
        unsupported_features(x, 1, nitrogen="ceres")


def test_sol_layers_unchanged_by_the_unread_record() -> None:
    a = read_sol(FIX / "NTEST.SOL", dssat_spans=True)
    b = read_sol(FIX / "NTEST.SOL")
    for pid in a:
        assert a[pid].layers.shape[0] == b[pid].layers.shape[0]
        fa = {f.name for f in dataclasses.fields(a[pid])}
        assert "unread" in fa and b[pid].unread == {}  # filled with dssat_spans only
    # profile 3's unread SADC is NaN in the layer table either way (as before)
    assert np.isnan(a["NT00000003"].layers["SADC"].iloc[2])


@pytest.mark.parametrize("trt,word", [(7, "ICRIP < 100"), (13, "left on the surface")])
def test_residues_refused_with_ceres(soil, trt: int, word: str) -> None:
    p, s = soil
    with pytest.raises(NotImplementedError, match=word):
        soil_n_inputs(FILEX, trt, p, s, days=_days(1990090, 30), fertilizer_file=FERCH)


def test_incorporated_residue_admitted(soil, monkeypatch) -> None:
    """A fully incorporated application (treatment 6: 100 % to 15 cm) is admitted (``OM_Place`` is
    validated against reference runs with incorporated residues) and refused with the validation
    switch off; one with a surface share (treatment 13: 50 %) stays refused, and so does the initial
    residue left on the surface (treatment 7)."""
    import agrijax.io.dssat.native_n as native_n

    x = read_filex(FILEX)
    m = read_fertilizer_materials(FERCH)
    assert native_n.INCORPORATED_RESIDUES_VALIDATED
    assert unsupported_features(x, 6, nitrogen="ceres", fertilizer_materials=m) == []
    assert any(
        "left on the surface" in r
        for r in unsupported_features(x, 13, nitrogen="ceres", fertilizer_materials=m)
    )
    assert any(
        "ICRIP < 100" in r for r in unsupported_features(x, 7, nitrogen="ceres", fertilizer_materials=m)
    )
    with monkeypatch.context() as mp:
        mp.setattr(native_n, "INCORPORATED_RESIDUES_VALIDATED", False)
        assert any(
            "not yet validated" in r
            for r in unsupported_features(x, 6, nitrogen="ceres", fertilizer_materials=m)
        )
    p, s = soil
    ini, _ = soil_n_inputs(FILEX, 6, p, s, days=_days(1990090, 30), fertilizer_file=FERCH)
    assert ini.no3_init.shape == (NL,)
    # nitrogen off keeps the old refusal of every residue level
    assert any("organic residue applications" in r for r in unsupported_features(x, 6))


@pytest.mark.allow_skip(reason="the float64 case needs jax_enable_x64 (skipped in the float32 pass)")
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_records(soil, dtype) -> None:
    if dtype is jnp.float64 and not jax.config.read("jax_enable_x64"):
        pytest.skip("needs float64")
    p, s = soil
    days = _days(1990090, 60)
    ini, add = soil_n_inputs(FILEX, 1, p, s, days=days, fertilizer_file=FERCH, dtype=dtype)
    assert isinstance(ini, SoilNInitial) and isinstance(add, SoilNAdditions)
    assert check_tree_dims({"i": ini, "a": add}) == {"n_layer": NL, "T": len(days)}
    nl = s.nl
    # SOILDYN defaults on the fixture soil (-99, 11, 0.5 -> 7; 0, -99 -> 15.5; 0, -99 -> 0)
    np.testing.assert_array_equal(np.asarray(ini.ph[:nl]), np.asarray([6.5, 7, 7, 7, 10], dtype=dtype))
    np.testing.assert_array_equal(np.asarray(ini.cec[:nl]), np.asarray([12, 15.5, 15.5, 25, 30.5], dtype=F))
    np.testing.assert_array_equal(np.asarray(ini.adcoef[:nl]), np.asarray([0.5, 0.2, 0, 0, 1.0], dtype=F))
    np.testing.assert_array_equal(
        np.asarray(ini.no3_init[:nl]), np.asarray([2.5, 7.4, 12.3, 0.7, 23.5], dtype=F)
    )
    for name in ("no3_init", "nh4_init", "ph", "cec", "adcoef"):
        v = getattr(ini, name)
        assert v.dtype == dtype and v.shape == (NL,) and not np.asarray(v[nl:]).any(), name
        # REAL*4 values in the run precision
        assert np.array_equal(np.asarray(v).astype(F).astype(np.asarray(v).dtype), np.asarray(v)), name
    assert add.add_no3.dtype == dtype and add.add_no3.shape == (len(days), NL)
    i = days.index(1990100)
    assert float(add.add_no3[i, 0]) == 15.0 and float(add.add_oxh4[i]) == 15.0
    assert bool(add.fert_day[i]) and int(np.asarray(add.fert_day).sum()) == 1
    assert add.fertype.dtype == jnp.int32 and add.lfd10.dtype == jnp.int32
    assert int(add.lfd10[0]) == 1990090 and int(add.lfd10[i]) == 1990110


def test_no_fertiliser_is_the_none_record(soil) -> None:
    p, s = soil
    days = _days(1990090, 20)
    _, add = soil_n_inputs(FILEX, 12, p, s, days=days, fertilizer_file=FERCH, dtype=jnp.float32)
    ref = SoilNAdditions.none(len(days), NL, days[0], jnp.float32)
    for f in dataclasses.fields(ref):
        np.testing.assert_array_equal(
            np.asarray(getattr(add, f.name)), np.asarray(getattr(ref, f.name)), f.name
        )


def test_nitrogen_switch_off_is_refused_with_ceres() -> None:
    """``NITRO = N``: ``dscsm048`` simulates no soil nitrogen, so the nitrogen inputs refuse it."""
    x = read_filex(FILEX)
    m = read_fertilizer_materials(FERCH)
    x["SIMULATION CONTROLS"][1]["OPTIONS"]["NITRO"] = "N"
    assert unsupported_features(x, 1, nitrogen="off") == []
    (bad,) = unsupported_features(x, 1, nitrogen="ceres", fertilizer_materials=m)
    assert bad.startswith("NITRO != Y")
