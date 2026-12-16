"""``SOILDYN``'s texture defaults and its texture estimate of a missing organic carbon
(:func:`agrijax.io.dssat.native_n.soildyn_texture`, :func:`~agrijax.io.dssat.native_n.oc_texture_estimate`),
data-free, against hand values of DSSAT-CSM v4.8.6.0 ``S/SoilUtilities/SOILDYN.for``:

* the texture defaults (:627-655): clay plus silt above 100.001 sets both missing, then each 30
  (:629-632, :636, :646); a clay or silt content at or below -0.001 or above 100.001 becomes 30
  (:635-636, :645-646), capped so that clay plus silt stays at or below 100 (:640, :650); a valid
  texture is unchanged;
* the estimate (:674-711): an organic carbon below 1e-3 % is ``(0.15 (CLAY + SILT) + 0.69) / 10``
  (:702) in ``REAL*4`` on the defaulted texture; a present one is unchanged;
* the threshold is declared once, in :mod:`agrijax.io.dssat.native_n` (no other coefficient set of
  the soil inputs cites ``SOILDYN.for:676``), and the site producers' refusals are gone.
"""

from __future__ import annotations

import numpy as np
import pytest

from agrijax.core.coefficients import coefficient_table
from agrijax.io.dssat.native_n import (
    DSSAT_N_INPUT,
    DSSAT_RESIDUE_INPUT,
    oc_texture_estimate,
    soildyn_texture,
)
from agrijax.io.dssat.native_soil import DSSAT_SOIL_INPUT
from agrijax.sites.soil_n_inputs import DSSAT_FERT_PLACE
from agrijax.sites.soil_om_inputs import DSSAT_OM_PLACE

F = np.float32
MISSING = -99.0


def _est(clay_plus_silt: float) -> np.float32:
    """SOILDYN.for:702 in REAL*4, one operation at a time."""
    return F(F(F(0.15) * F(clay_plus_silt)) + F(0.69)) / F(10.0)


@pytest.mark.parametrize(
    ("clay", "silt", "want"),
    [
        # a valid texture: no branch taken
        (20.0, 30.0, (20.0, 30.0)),
        (50.0, 50.0, (50.0, 50.0)),  # 100 is not above 100.001 (:629)
        (0.0, 0.0, (0.0, 0.0)),  # 0 is above -0.001 (:635, :645)
        # :629-632 clay + silt (+ SAND = 0) > 100.001 -> both -99, then :636 clay 30, :646 silt 30
        (60.0, 50.0, (30.0, 30.0)),
        # :635-636 clay missing -> 30 (silt given, 30 + 40 <= 100)
        (MISSING, 40.0, (30.0, 40.0)),
        # :635 clay at -0.001 is missing -> 30
        (-0.001, 40.0, (30.0, 40.0)),
        # :640 the defaulted clay capped: 30 + 80 > 100 -> CLAY = 100 - 80
        (MISSING, 80.0, (20.0, 80.0)),
        # :645-646 silt missing -> 30 (clay given, 40 + 30 <= 100)
        (40.0, MISSING, (40.0, 30.0)),
        # :650 the defaulted silt capped: 85 + 30 > 100 -> SILT = 100 - 85
        (85.0, MISSING, (85.0, 15.0)),
        # :635-636, :645-646 both missing -> 30 and 30
        (MISSING, MISSING, (30.0, 30.0)),
        # :635 clay above 100.001 (silt missing: the sum 51 passes :629) -> 30; :646 silt 30
        (150.0, MISSING, (30.0, 30.0)),
        # :645 silt above 100.001 with clay missing (sum 51 passes :629): :636 clay 30, :640 30 + 150 > 100
        # -> CLAY = 100 - 150 = -50, then :646 silt 30 (-50 + 30 is not above 100, :650): as written
        (MISSING, 150.0, (-50.0, 30.0)),
    ],
)
def test_texture_defaults(clay: float, silt: float, want: tuple[float, float]) -> None:
    c, s = soildyn_texture(np.asarray([clay], F), np.asarray([silt], F))
    assert c.dtype == F and s.dtype == F
    assert (c[0], s[0]) == (F(want[0]), F(want[1])), (clay, silt, c, s)


def test_texture_defaults_per_layer() -> None:
    """The layers are independent: every branch on one profile gives the values of each row alone."""
    clay = np.asarray([20.0, 60.0, MISSING, 85.0, MISSING], F)
    silt = np.asarray([30.0, 50.0, 80.0, MISSING, 150.0], F)
    c, s = soildyn_texture(clay, silt)
    np.testing.assert_array_equal(c, np.asarray([20.0, 30.0, 20.0, 85.0, -50.0], F))
    np.testing.assert_array_equal(s, np.asarray([30.0, 30.0, 80.0, 15.0, 30.0], F))


@pytest.mark.parametrize(
    ("oc", "clay", "silt", "want"),
    [
        (MISSING, 20.0, 30.0, _est(50.0)),  # :676 missing -> :702
        (0.0, 20.0, 30.0, _est(50.0)),  # :676 zero (allowed since 2008, estimated since 2010)
        (4e-4, 20.0, 30.0, _est(50.0)),  # below 1e-3
        (MISSING, 30.0, 30.0, _est(60.0)),  # the defaulted texture of a soil without one
        (MISSING, 0.0, 0.0, _est(0.0)),
        (1e-3, 20.0, 30.0, F(1e-3)),  # :676 .LT.: 1e-3 itself is present
        (1.2, 20.0, 30.0, F(1.2)),  # present: unchanged
        (0.1, MISSING, MISSING, F(0.1)),  # present: the texture is not read
    ],
)
def test_oc_estimate(oc: float, clay: float, silt: float, want: np.float32) -> None:
    got = oc_texture_estimate(np.asarray([oc], F), np.asarray([clay], F), np.asarray([silt], F))
    assert got.dtype == F and got[0] == want, (oc, clay, silt, got, want)


def test_oc_estimate_values() -> None:
    """The REAL*4 estimate, written out: 0.15 * 50 + 0.69 = 8.19 -> 0.81900007 (not 0.819)."""
    assert _est(50.0) == F(0.81900007) and _est(60.0) == F(0.969) and _est(0.0) == F(0.069)


def test_the_threshold_is_declared_once() -> None:
    """``SOILDYN.for:676`` is cited by one coefficient, ``DSSAT_N_INPUT.oc_missing``, and the site
    producers keep no organic carbon threshold of their own."""
    rows = [
        (name, r)
        for name, tree in (
            ("DSSAT_N_INPUT", DSSAT_N_INPUT),
            ("DSSAT_RESIDUE_INPUT", DSSAT_RESIDUE_INPUT),
            ("DSSAT_SOIL_INPUT", DSSAT_SOIL_INPUT),
            ("DSSAT_FERT_PLACE", DSSAT_FERT_PLACE),
            ("DSSAT_OM_PLACE", DSSAT_OM_PLACE),
        )
        for r in coefficient_table(tree)
    ]
    at_676 = [
        (n, r["path"]) for n, r in rows if (r["file"] or "").endswith("SOILDYN.for") and r["line"] == 676
    ]
    assert at_676 == [("DSSAT_N_INPUT", "oc_missing")], at_676
    assert DSSAT_N_INPUT.oc_missing == 1e-3
    assert not hasattr(DSSAT_FERT_PLACE, "oc_min") and not hasattr(DSSAT_OM_PLACE, "oc_min")
