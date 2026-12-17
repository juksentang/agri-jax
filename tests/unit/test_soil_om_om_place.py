"""The residue placement of ``OM_Place`` (:func:`agrijax.sites.soil_om_inputs.om_place`), data-free:

* the incorporated share is spread evenly over the incorporation depth (``(RESDEPTH - top) /
  RESDEPTH`` in the layer holding the depth, ``DLAYR / RESDEPTH`` above it): mass-preserving on fixture
  layers, the surface share in layer 0, nitrogen likewise;
* the application day (``RESID = R``: the date; ``D``: days after planting, 0 the planting day), the
  day's applications summed, no depth: on the surface; ``RESDAT`` and the season totals; the residue
  type's ``IPSOIL`` fractions on the day;
* the fully incorporated treatment of the fixture FileX is admitted and gives the records (refused
  with the validation switch off).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from agrijax.io.dssat import read_filex, read_sol
from agrijax.io.dssat.native_n import (
    ResidueApplication,
    ipsoil,
    read_residue_table,
    residue_applications,
    yrdoy_add,
)
from agrijax.io.dssat.native_soil import NL, native_soil
from agrijax.sites.soil_om_inputs import om_place, residue_layers, soil_om_inputs

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "dssat" / "n"
F = np.float32
DLAYR = np.array([5.0, 10.0, 15.0, 30.0, 40.0], F)


def _days(first: int, n: int) -> list[int]:
    out = [first]
    for _ in range(n - 1):
        out.append(yrdoy_add(out[-1], 1))
    return out


@pytest.mark.parametrize("depth", [3.0, 5.0, 15.0, 22.5, 100.0, 120.0])
def test_layer_fractions_mass_preserving(depth: float) -> None:
    fr = residue_layers(DLAYR, 5, F(1000.0), F(depth))
    total = float(np.sum(DLAYR))
    np.testing.assert_allclose(float(np.sum(fr)), min(depth, total) / depth, rtol=1e-6)
    top = np.r_[0.0, np.cumsum(DLAYR)[:-1]]
    assert np.all(fr[:5][top >= depth] == 0.0) and np.all(fr[5:] == 0.0)
    assert np.all(fr >= 0.0)
    assert np.all(residue_layers(DLAYR, 5, F(0.0), F(depth)) == 0.0)
    assert np.all(residue_layers(DLAYR, 5, F(1000.0), F(0.0)) == 0.0)


def _app(day: int, amt: float, resn: float, rip: float, dep: float, t: str = "RE101") -> ResidueApplication:
    return ResidueApplication(day, t, F(amt), F(resn), F(rip), F(dep), 0)


def test_daily_records() -> None:
    table = read_residue_table(FIX / "RESCH_TEST.SDA")
    days = _days(1990090, 10)
    apps = [_app(1990092, 1000.0, 1.0, 100.0, 15.0), _app(1990092, 500.0, 2.0, 50.0, 20.0, "RE201"),
            _app(1990095, 300.0, 1.5, 100.0, 0.0)]  # fmt: skip
    om = om_place(apps, "R", days, DLAYR, 5, table)
    assert list(np.nonzero(om.res_day)[0]) == [2, 5]
    d = 2
    np.testing.assert_allclose(float(om.res_wt[d, 0]), 250.0, rtol=1e-6)  # half of the second on the surface
    np.testing.assert_allclose(float(np.sum(om.res_wt[d, 1:])), 1250.0, rtol=1e-6)
    np.testing.assert_allclose(float(np.sum(om.res_n[d])), 10.0 + 10.0, rtol=1e-6)
    # the depth of the day's last application (20 cm) spreads the incorporated share
    np.testing.assert_allclose(om.res_wt[d, 1:4], 1250.0 * np.array([5.0, 10.0, 5.0]) / 20.0, rtol=1e-6)
    assert np.all(om.res_wt[d, 4:] == 0.0)
    # no depth: the third stays on the surface
    np.testing.assert_allclose(float(om.res_wt[5, 0]), 300.0, rtol=1e-6)
    assert float(np.sum(om.res_wt[5, 1:])) == 0.0
    assert om.restype[2] == 201 and om.restype[5] == 101 and om.restype[0] == 0
    chem = ipsoil(table, restype="RE201")
    np.testing.assert_array_equal(om.res_frac[2], [chem.prcho, chem.prcel, chem.prlig])
    np.testing.assert_allclose(om.cum_res_wt[[1, 2, 9]], [0.0, 1500.0, 1800.0], rtol=1e-6)
    np.testing.assert_allclose(om.cum_res_n[9], 20.0 + 4.5, rtol=1e-6)
    assert om.res_wt.shape == (10, NL + 1)


def test_days_after_planting() -> None:
    table = read_residue_table(None)
    days = _days(1990090, 10)
    om = om_place([_app(0, 100.0, 1.0, 100.0, 15.0), _app(3, 100.0, 1.0, 100.0, 15.0)], "D", days, DLAYR, 5,
                  table, yrplt=1990092)  # fmt: skip
    assert list(np.nonzero(om.res_day)[0]) == [2, 5]


def test_fixture_treatment() -> None:
    x = read_filex(FIX / "NTST9001.MZX")
    table = read_residue_table(FIX / "RESCH_TEST.SDA")
    apps = residue_applications(x, 6, table, first_day=1990090)
    assert len(apps) == 1 and not apps[0].surface_share
    p = read_sol(FIX / "NTEST.SOL", dssat_spans=True)["NT00000001"]
    p.layers["SLOC"] = np.where(p.layers["SLOC"].to_numpy(dtype=float) > 0, p.layers["SLOC"], 0.3)
    layers = native_soil(p, "3")
    _, add = soil_om_inputs(
        FIX / "NTST9001.MZX", 6, p, layers, days=_days(1990090, 10), crop="MZ",
        residue_file=FIX / "RESCH_TEST.SDA",
        fertilizer_file=FIX / "FERCH_TEST.SDA",
    )  # fmt: skip
    d = int(np.nonzero(np.asarray(add.res_day))[0][0])
    assert d == 5  # 90095
    np.testing.assert_allclose(float(np.sum(np.asarray(add.res_wt)[d])), 1000.0, rtol=1e-6)
    assert float(add.res_wt[d, 0]) == 0.0
    np.testing.assert_allclose(float(np.sum(np.asarray(add.res_n)[d])), 10.0, rtol=1e-6)
