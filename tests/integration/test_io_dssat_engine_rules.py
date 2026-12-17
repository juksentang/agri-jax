"""The DSSAT readers follow the engine on the shipped example files where a naive reading differs:
the first of two soil profiles of one id (``IPSOIL_Inp``), and the next annual weather file read
with the first file's ``@DATE`` header (``IPWTH_alt.for`` 666-697)."""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np
import pytest

from agrijax.io.dssat import read_sol
from agrijax.io.dssat.native_soil import find_soil_profile
from agrijax.io.dssat.native_weather import native_weather
from agrijax.io.dssat.sol import read_sol_profile
from agrijax.port.run_fortran import DEFAULT_DSSAT_ENGINE

DSSAT_ENGINE = Path(os.environ.get("AGRI_JAX_DSSAT", str(DEFAULT_DSSAT_ENGINE))).expanduser()
EXAMPLES = DSSAT_ENGINE / "example_data"


def _need(path: Path) -> Path:
    if not path.is_file():
        pytest.skip(f"{path} not found (AGRI_JAX_DSSAT)")
    return path


def test_the_first_of_two_profiles_of_one_id_is_read() -> None:
    """UA.SOL has ``*UAFD040002`` twice (Faisalabad, then Sahiwal); DSSAT reads the first."""
    ua = _need(EXAMPLES / "Soil" / "UA.SOL")
    for spans in (False, True):
        one = read_sol_profile(ua, "UAFD040002", dssat_spans=spans)
        assert one is not None and one.site["SITE"] == "FAISALABAD"
        assert one.layers["SLB"].tolist() == [15.0, 92.0, 127.0, 152.0]
        assert read_sol(ua, dssat_spans=spans)["UAFD040002"].site["SITE"] == "FAISALABAD"
    assert find_soil_profile("UAFD040002", [ua.parent]).site["SITE"] == "FAISALABAD"


def test_ufip9601_is_read_with_the_header_of_ufip9501() -> None:
    """UFIP9601.WTH has its numbers one column right of its own header; dscsm048 reads it with the
    header of UFIP9501.WTH and so keeps the decimals (rain of 1996-010: 8.1 mm in Weather.OUT)."""
    first = _need(EXAMPLES / "Weather" / "UFIP9501.WTH")
    _need(EXAMPLES / "Weather" / "UFIP9601.WTH")
    days = [1995000 + d for d in range(360, 366)] + [1996000 + d for d in range(1, 11)]
    with pytest.warns(UserWarning, match=r"UFIP9601\.WTH: read with the first weather file's header"):
        r = native_weather(first, days, co2_option="W")
    assert r.files == ("UFIP9501.WTH", "UFIP9601.WTH")
    np.testing.assert_array_equal(r.rain[-1], np.float32(8.1))
    np.testing.assert_array_equal(r.srad[6:8], np.float32([2.7, 6.8]))


def test_ghwa0401_after_ghwa0301_reads_the_same_values() -> None:
    """GHWA0401.MZX crosses from GHWA0301.WTH (with DEWP WIND PAR) into GHWA0401.WTH (without):
    the first file's header gives the same values (the missing columns stay missing), no warning."""
    first = _need(EXAMPLES / "Weather" / "GHWA0301.WTH")
    _need(EXAMPLES / "Weather" / "GHWA0401.WTH")
    days = [2003000 + d for d in range(355, 366)] + [2004000 + d for d in range(1, 31)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = native_weather(first, days, co2_option="W")
    assert r.files == ("GHWA0301.WTH", "GHWA0401.WTH")
    np.testing.assert_array_equal(r.srad[11:13], np.float32([20.7, 23.1]))
