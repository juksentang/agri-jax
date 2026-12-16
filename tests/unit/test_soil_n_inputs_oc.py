"""The season-start organic carbon ``SoilNInitial.oc`` of :func:`agrijax.sites.soil_n_inputs.soil_n_inputs`,
data-free.

``oc`` is the soil file's ``SLOC`` on the DSSAT layers as ``SOILDYN`` SEASINIT holds it (the
``DSSAT48.INP`` value, :func:`agrijax.io.dssat.native_n.soil_n_properties`): on the fixture soil
1.2, 0.8, 0.5, 0.81900007 (missing in a deeper layer: ``SOILDYN``'s texture estimate
``(0.15 (CLAY + SILT) + 0.69) / 10``, ``SOILDYN.for:674-711``, on clay 20 % and silt 30 %) and 0.1,
padded layers 0, in the requested float precision with ``REAL*4`` values; the other fields are
unchanged by it. A missing ``OC`` of layer 1 (missing, zero, printed 0.000) takes the same estimate;
the ``NSWITCH`` values that change the soil-nitrogen chemistry (5-8) are refused, while 0 (set to 1)
and 1 pass.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agrijax.io.dssat import read_sol
from agrijax.io.dssat.native_n import soil_n_properties, sol_n_columns, yrdoy_add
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


@pytest.mark.allow_skip(reason="the float64 case needs jax_enable_x64 (skipped in the float32 pass)")
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_oc_on_the_dssat_layers(dtype) -> None:
    if dtype is jnp.float64 and not jax.config.read("jax_enable_x64"):
        pytest.skip("needs float64")
    p = read_sol(FIX / "NTEST.SOL", dssat_spans=True)["NT00000001"]
    s = native_soil(p, "3")
    ini, _ = soil_n_inputs(FILEX, 1, p, s, days=_days(1990090, 20), fertilizer_file=FERCH, dtype=dtype)
    nl = s.nl
    assert ini.oc is not None and ini.oc.shape == (NL,) and ini.oc.dtype == dtype
    oc = np.asarray(ini.oc)
    np.testing.assert_array_equal(oc[:nl], np.asarray([1.2, 0.8, 0.5, 0.81900007, 0.1], dtype=F))
    assert not oc[nl:].any()
    assert np.array_equal(oc.astype(F).astype(oc.dtype), oc)  # REAL*4 values
    props = soil_n_properties(sol_n_columns(p), s)
    np.testing.assert_array_equal(oc[:nl], props.oc.astype(oc.dtype))


def _soil():
    p = read_sol(FIX / "NTEST.SOL", dssat_spans=True)["NT00000001"]
    return p, native_soil(p, "3")


#: 4e-4 is printed 0.000 in DSSAT48.INP (5e-4 would print 0.001, not missing)
@pytest.mark.parametrize("oc1", [-99.0, 0.0, 4e-4])
def test_missing_oc_of_layer_1_is_estimated(oc1) -> None:
    """``OC(1)`` below 1e-3 is the texture estimate (SOILDYN.for:702, REAL*4, clay 20 % and silt 30 %
    of the fixture), the value the oxidation layer reads (OXLAYER.for:126-129); the other layers keep
    theirs."""
    p, s = _soil()
    layers = p.layers.copy()
    layers.loc[layers.index[0], "SLOC"] = oc1
    q = dataclasses.replace(p, layers=layers)
    ini, _ = soil_n_inputs(FILEX, 1, q, s, days=_days(1990090, 20), fertilizer_file=FERCH)
    assert ini.oc is not None
    est = F(F(F(0.15) * F(20.0 + 30.0)) + F(0.69)) / F(10.0)
    np.testing.assert_array_equal(np.asarray(ini.oc, F)[: s.nl], np.asarray([est, 0.8, 0.5, est, 0.1], F))


def _with_nswit(tmp_path: Path, value: str) -> Path:
    """The fixture FileX with the ``NSWIT`` of simulation-control level 1 set to ``value``."""
    lines = FILEX.read_text(encoding="latin-1").splitlines()
    head = next(i for i, ln in enumerate(lines) if ln.startswith("@N METHODS"))
    col = lines[head].index("NSWIT")
    row = lines[head + 1]
    assert row.startswith(" 1 ME")
    lines[head + 1] = row[:col] + value.rjust(5) + row[col + 5 :]
    out = tmp_path / FILEX.name
    out.write_text("\n".join(lines) + "\n", encoding="latin-1")
    return out


@pytest.mark.parametrize(
    "value, refused", [("0", False), ("1", False), ("5", True), ("6", True), ("8", True)]
)
def test_nswitch(tmp_path: Path, value: str, refused: bool) -> None:
    p, s = _soil()
    fx = _with_nswit(tmp_path, value)
    if refused:
        with pytest.raises(NotImplementedError, match=f"NSWITCH = {value}"):
            soil_n_inputs(fx, 1, p, s, days=_days(1990090, 20), fertilizer_file=FERCH)
    else:
        ini, _ = soil_n_inputs(fx, 1, p, s, days=_days(1990090, 20), fertilizer_file=FERCH)
        assert ini.oc is not None and float(ini.oc[0]) == pytest.approx(1.2)
