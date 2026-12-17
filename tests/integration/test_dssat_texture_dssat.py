"""The texture rule of ``SOILDYN`` (:func:`agrijax.io.dssat.texture.texture_class`, DSSAT-CSM v4.8.6.0
``TEXTURECLASS``) against the reference (data on the cluster).

* The 17 ``SOILDYN`` case files of the nitrogen sets (``n/runs_residue/dumps/cases/SOILDYN``,
  ``n/dumps/tables/ceres_n486/cases/SOILDYN``): ``TEXTURE`` and ``COARSE`` of every real layer from
  the dumped ``CLAY``, ``SILT``, ``SAND`` of the record, and the ``SAND`` the record holds equals
  :func:`~agrijax.io.dssat.texture.soildyn_sand` of its ``CLAY`` and ``SILT``
  (``SOILDYN.for:654-655``).
* The grid of the routine alone (``soil_dyn/texture_grid.npz``: ``TEXTURECLASS`` compiled from the
  reference build and driven on the whole-percent grid ``CLAY + SILT <= 100`` and on points 0.001 on
  each side of every threshold it tests, ``SAND`` formed by the driver as the caller does): every
  point's class and ``COARSE``, and the driver's ``SAND``. Until a separate reference run has written the
  file the test skips with that reason.

Skips (``allow_skip``) without the reference data (cluster only).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from agrijax.io.dssat.texture import TEXTURES, soildyn_sand, texture_class
from agrijax.port.data_layout import data_path

pytestmark = pytest.mark.allow_skip(reason="the texture references are kept outside the repository (cluster)")

CASE_DIRS = ("n/runs_residue/dumps/cases/SOILDYN", "n/dumps/tables/ceres_n486/cases/SOILDYN")
GRID = "soil_dyn/texture_grid.npz"
RATE = 3


def _decode(a: np.ndarray) -> np.ndarray:
    return np.char.strip(np.char.decode(np.asarray(a, dtype="S"), "ascii"))


def test_texture_of_the_case_files(data_dir: Path) -> None:
    paths = sorted(p for d in CASE_DIRS for p in data_path(data_dir, d).glob("*.npz"))
    if not paths:
        pytest.skip(f"no SOILDYN cases under {data_dir}")
    assert len(paths) == 17
    seen: dict[str, int] = {}
    coarse_layers = 0
    for path in paths:
        z = np.load(path, allow_pickle=False)
        row = int(np.flatnonzero(z["in.DYNAMIC"] == RATE)[0])
        nl = int(z["in.SOILPROP%NLAYR"][row])
        clay, silt, sand = (z[f"in.SOILPROP%{k}"][row][:nl] for k in ("CLAY", "SILT", "SAND"))
        np.testing.assert_array_equal(soildyn_sand(clay, silt), sand, err_msg=path.stem)
        got = texture_class(clay, sand, silt)
        want = _decode(z["in.SOILPROP%TEXTURE"][row][:nl])
        assert list(got.texture) == list(want), (path.stem, list(got.texture), list(want))
        np.testing.assert_array_equal(got.coarse, z["in.SOILPROP%COARSE"][row][:nl], err_msg=path.stem)
        for t in want:
            seen[str(t)] = seen.get(str(t), 0) + 1
        coarse_layers += int(got.coarse.sum())
    print(f"classes of the case-file layers: {seen}; {coarse_layers} coarse layers")


def test_texture_on_the_reference_grid(data_dir: Path) -> None:
    path = data_path(data_dir, GRID)
    if not path.is_file():
        pytest.skip(f"{path} not written yet (a separate reference run writes it)")
    g = np.load(path, allow_pickle=False)
    clay, silt, sand = g["clay"], g["silt"], g["sand"]
    assert clay.dtype == silt.dtype == sand.dtype == np.float32
    np.testing.assert_array_equal(soildyn_sand(clay, silt), sand)
    got = texture_class(clay, sand, silt)
    want = _decode(g["texture"])
    assert set(want) <= set(TEXTURES)
    bad = np.flatnonzero(got.texture != want)
    assert not bad.size, [
        (float(clay[i]), float(silt[i]), str(got.texture[i]), str(want[i])) for i in bad[:20]
    ]
    np.testing.assert_array_equal(got.coarse, g["coarse"])
    on = g["on_grid"]
    assert int(on.sum()) == 5151
    print(
        f"{clay.size} points ({int(on.sum())} on the whole-percent grid), "
        f"{int((want == 'Unknown').sum())} Unknown, {int(got.coarse.sum())} coarse"
    )
