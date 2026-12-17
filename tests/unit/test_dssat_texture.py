"""The texture rule of DSSAT-CSM v4.8.6.0 ``TEXTURECLASS`` (``agrijax.io.dssat.texture``), data-free.

The expected classes are read from ``Soil/SoilUtilities/TextureClass.for:44-138``: one point inside
each of the 12 classes (worked by hand through the ``IF``/``ELSEIF`` chain, below), a set of points
on both sides of each threshold with the class written out, and every point of a grid made of each
threshold, its two ``REAL*4`` neighbours and a few interior values, against a scalar transcription
of the chain in this file (the reference's statements, one ``elif`` per class, ``REAL*4``
arithmetic). Each threshold of :class:`TextureCoefficients` changes the class of some grid point when
it moves (so none is unused or misplaced). The thirteenth outcome ``Unknown`` (no branch taken,
``COARSE`` left ``.FALSE.``, :127-133) by a direct call on triples that no branch takes; nothing is
raised. ``SAND = AMAX1(100. - CLAY - SILT, 0.)`` of ``SOILDYN`` (:654-656) in ``REAL*4``.
"""

from __future__ import annotations

import dataclasses
import itertools

import numpy as np
import pytest

from agrijax.core.coefficients import iter_coefficients
from agrijax.io.dssat.texture import (
    COARSE_TEXTURES,
    DSSAT_TEXTURE,
    TEXTURES,
    TextureCoefficients,
    soildyn_sand,
    texture_class,
)

F = np.float32


def _below(x: float) -> F:
    return np.nextafter(F(x), F(-np.inf))


def _above(x: float) -> F:
    return np.nextafter(F(x), F(np.inf))


def _chain(clay: F, sand: F, silt: F) -> str:
    """``TEXTURECLASS`` as written (TextureClass.for:49-129), on ``REAL*4`` scalars."""
    clay, sand, silt = F(clay), F(sand), F(silt)
    fines = silt + F(1.5) * clay
    fines2 = silt + F(2.0) * clay
    if sand >= 85.0 and fines <= 15.0:
        return "Sand"
    if (sand >= 85.0 and sand < 90.0 and fines >= 15.0) or (sand >= 70.0 and sand < 85.0 and fines2 <= 30.0):
        return "LoamySand"
    if (clay <= 20.0 and sand >= 52.0 and fines2 > 30.0) or (
        clay < 7.0 and silt < 50.0 and sand > 43.0 and sand < 52.0
    ):
        return "SandyLoam"
    if clay >= 7.0 and clay <= 27.0 and silt >= 28.0 and silt < 50.0 and sand >= 23.0 and sand < 52.0:
        return "Loam"
    if (silt >= 50.0 and silt <= 88.0 and clay >= 12.0 and clay <= 27.0) or (
        silt >= 50.0 and silt < 80.0 and clay >= 0.0 and clay < 12.0
    ):
        return "SiltyLoam"
    if silt >= 80.0 and clay < 12.0:
        return "Silt"
    if clay >= 20.0 and clay < 35.0 and silt >= 0.0 and silt < 28.0 and sand >= 45.0:
        return "SandClayLoam"
    if clay >= 27.0 and clay < 40.0 and sand >= 20.0 and sand < 45.0:
        return "ClayLoam"
    if clay >= 27.0 and clay < 40.0 and sand >= 0.0 and sand < 20.0:
        return "SiltClayLoam"
    if clay >= 35.0 and sand >= 45.0:
        return "SandyClay"
    if clay >= 40.0 and silt >= 40.0:
        return "SiltyClay"
    if clay >= 40.0 and sand < 45.0 and silt < 40.0:
        return "Clay"
    return "Unknown"


# (clay, silt, sand) inside each class, worked through the chain by hand
INSIDE = {
    "Sand": (2.0, 3.0, 95.0),  # SAND >= 85, SILT + 1.5 CLAY = 6 <= 15
    "LoamySand": (5.0, 10.0, 85.0),  # not Sand (17.5 > 15); 85 <= SAND < 90, 17.5 >= 15
    "SandyLoam": (10.0, 25.0, 65.0),  # SAND < 70; CLAY <= 20, SAND >= 52, SILT + 2 CLAY = 45 > 30
    "Loam": (20.0, 40.0, 40.0),  # SAND < 52 (no SandyLoam); 7 <= CLAY <= 27, 28 <= SILT < 50, 23 <= SAND < 52
    "SiltyLoam": (15.0, 65.0, 20.0),  # 50 <= SILT <= 88, 12 <= CLAY <= 27
    "Silt": (5.0, 90.0, 5.0),  # SILT > 88 (no SiltyLoam); SILT >= 80, CLAY < 12
    "SandClayLoam": (25.0, 15.0, 60.0),  # CLAY > 20 (no SandyLoam), SILT < 28 (no Loam); 20 <= CLAY < 35
    "ClayLoam": (33.0, 34.0, 33.0),  # CLAY > 27 (no Loam); 27 <= CLAY < 40, 20 <= SAND < 45
    "SiltClayLoam": (33.0, 57.0, 10.0),  # CLAY > 27 (no SiltyLoam); 27 <= CLAY < 40, SAND < 20
    "SandyClay": (40.0, 5.0, 55.0),  # CLAY >= 35, SAND >= 45
    "SiltyClay": (45.0, 45.0, 10.0),  # SAND < 45 (no SandyClay); CLAY >= 40, SILT >= 40
    "Clay": (60.0, 20.0, 20.0),  # SILT < 40 (no SiltyClay); CLAY >= 40, SAND < 45, SILT < 40
}

# (clay, silt, sand, class): the two sides of thresholds, the class read from the chain
SIDES = [
    # Sand: SAND >= 85
    (0.0, 10.0, 85.0, "Sand"),
    (0.0, 10.0, _below(85.0), "LoamySand"),  # 70 <= SAND < 85, SILT + 2 CLAY = 10 <= 30
    # Sand: SILT + 1.5 CLAY <= 15 (through the silt, then through the clay weight)
    (0.0, 15.0, 87.0, "Sand"),
    (0.0, _above(15.0), 87.0, "LoamySand"),  # 85 <= SAND < 90 and SILT + 1.5 CLAY >= 15
    (10.0, 0.0, 90.0, "Sand"),  # 1.5 * 10 = 15
    (_above(10.0), 0.0, 90.0, "Unknown"),  # SAND = 90: no LoamySand; SILT + 2 CLAY = 20: no SandyLoam
    # LoamySand, first branch: SAND < 90 (above it no branch holds for this triple)
    (5.0, 10.0, _below(90.0), "LoamySand"),
    (5.0, 10.0, 90.0, "Unknown"),
    # LoamySand, first branch: SAND >= 85 (below it the second branch fails on SILT + 2 CLAY = 35)
    (5.0, 25.0, 85.0, "LoamySand"),
    (5.0, 25.0, _below(85.0), "SandyLoam"),
    # LoamySand, second branch: SAND >= 70, SILT + 2 CLAY <= 30
    (0.0, 25.0, 70.0, "LoamySand"),
    (0.0, 25.0, _below(70.0), "Unknown"),
    (0.0, 30.0, 75.0, "LoamySand"),
    (0.0, _above(30.0), 75.0, "SandyLoam"),  # SILT + 2 CLAY > 30
    # SandyLoam, first branch: CLAY <= 20, SAND >= 52
    (20.0, 10.0, 60.0, "SandyLoam"),
    (_above(20.0), 10.0, 60.0, "SandClayLoam"),
    (10.0, 30.0, 52.0, "SandyLoam"),
    (10.0, 30.0, _below(52.0), "Loam"),
    # SandyLoam, second branch: CLAY < 7, SILT < 50, 43 < SAND < 52
    (_below(7.0), 45.0, 48.0, "SandyLoam"),
    (7.0, 45.0, 48.0, "Loam"),
    (3.0, _below(50.0), 47.0, "SandyLoam"),
    (3.0, 50.0, 47.0, "SiltyLoam"),
    (3.0, 45.0, 43.0, "Unknown"),
    (3.0, 45.0, _above(43.0), "SandyLoam"),
    # Loam: CLAY <= 27, 28 <= SILT < 50, 23 <= SAND < 52
    (27.0, 40.0, 33.0, "Loam"),
    (_above(27.0), 40.0, 33.0, "ClayLoam"),
    (15.0, 28.0, 50.0, "Loam"),
    (15.0, _below(28.0), 50.0, "Unknown"),
    (15.0, _below(50.0), 35.0, "Loam"),
    (15.0, 50.0, 35.0, "SiltyLoam"),
    (20.0, 45.0, 23.0, "Loam"),
    (20.0, 45.0, _below(23.0), "Unknown"),
    # SiltyLoam: SILT <= 88 with 12 <= CLAY <= 27, SILT < 80 with CLAY < 12
    (12.0, 88.0, 0.0, "SiltyLoam"),
    (12.0, _above(88.0), 0.0, "Unknown"),
    (_below(12.0), 70.0, 18.0, "SiltyLoam"),
    (5.0, _below(80.0), 15.0, "SiltyLoam"),
    (5.0, 80.0, 15.0, "Silt"),
    (27.0, 60.0, 13.0, "SiltyLoam"),
    (_above(27.0), 60.0, 13.0, "SiltClayLoam"),
    # Silt: CLAY < 12
    (_below(12.0), 85.0, 3.0, "Silt"),
    (12.0, 85.0, 3.0, "SiltyLoam"),
    # SandClayLoam: CLAY < 35, SILT < 28, SAND >= 45
    (_below(35.0), 10.0, 55.0, "SandClayLoam"),
    (35.0, 10.0, 55.0, "SandyClay"),
    (25.0, 20.0, 45.0, "SandClayLoam"),
    (25.0, 20.0, _below(45.0), "Unknown"),
    # ClayLoam: CLAY < 40, 20 <= SAND < 45
    (_below(40.0), 30.0, 30.0, "ClayLoam"),
    (40.0, 30.0, 30.0, "Clay"),
    (30.0, 50.0, 20.0, "ClayLoam"),
    (30.0, 50.0, _below(20.0), "SiltClayLoam"),
    (30.0, 25.0, _below(45.0), "ClayLoam"),
    (30.0, 25.0, 45.0, "SandClayLoam"),
    # SiltyClay: SILT >= 40
    (50.0, 40.0, 10.0, "SiltyClay"),
    (50.0, _below(40.0), 10.0, "Clay"),
]

# triples that no branch takes (the thirteenth outcome)
NO_BRANCH = [(5.0, 10.0, 90.0), (0.0, 25.0, 69.0), (15.0, 20.0, 40.0), (25.0, 20.0, 40.0)]


def _classify(rows) -> tuple[list[str], list[bool]]:
    clay, silt, sand = (np.asarray([r[i] for r in rows], dtype=F) for i in range(3))
    out = texture_class(clay, sand, silt)
    return list(out.texture), list(out.coarse)


# ------------------------------------------------------------------------------------- points
def test_one_point_inside_each_class() -> None:
    assert set(INSIDE) == set(TEXTURES) - {"Unknown"}
    rows = list(INSIDE.values())
    names, coarse = _classify(rows)
    assert names == list(INSIDE)
    assert coarse == [n in COARSE_TEXTURES for n in INSIDE]
    assert [_chain(cl, sa, si) for cl, si, sa in rows] == list(INSIDE)


def test_both_sides_of_the_thresholds() -> None:
    names, coarse = _classify(SIDES)
    for (cl, si, sa, want), got, co in zip(SIDES, names, coarse, strict=True):
        assert got == want == _chain(cl, sa, si), (cl, si, sa)
        assert co == (want in COARSE_TEXTURES), (cl, si, sa)


def test_unknown_is_the_thirteenth_outcome_and_nothing_is_raised() -> None:
    names, coarse = _classify(NO_BRANCH)
    assert names == ["Unknown"] * len(NO_BRANCH) and coarse == [False] * len(NO_BRANCH)
    assert all(_chain(cl, sa, si) == "Unknown" for cl, si, sa in NO_BRANCH)
    out = texture_class(np.nan, 10.0, 20.0)
    assert str(out.texture) == "Unknown" and not bool(out.coarse)
    assert TEXTURES[-1] == "Unknown" and len(TEXTURES) == 13


# --------------------------------------------------------------------------------------- grid
def _grid() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    def axis(thresholds: tuple[float, ...], interior: tuple[float, ...]) -> list[F]:
        vals = {F(v) for v in interior}
        for t in thresholds:
            vals |= {_below(t), F(t), _above(t)}
        return sorted(vals)

    clay = axis((0.0, 7.0, 10.0, 12.0, 15.0, 20.0, 27.0, 35.0, 40.0), (5.0, 33.0, 45.0, 60.0))
    silt = axis((0.0, 10.0, 15.0, 28.0, 30.0, 40.0, 50.0, 80.0, 88.0), (5.0, 33.0, 45.0, 60.0, 95.0))
    sand = axis((0.0, 20.0, 23.0, 43.0, 45.0, 52.0, 70.0, 85.0, 90.0), (5.0, 10.0, 30.0, 60.0, 95.0))
    pts = np.asarray(list(itertools.product(clay, silt, sand)), dtype=F)
    return pts[:, 0], pts[:, 1], pts[:, 2]


GRID = _grid()


def test_grid_against_the_chain() -> None:
    clay, silt, sand = GRID
    out = texture_class(clay, sand, silt)
    want = np.asarray([_chain(c, a, s) for c, s, a in zip(clay, silt, sand, strict=True)])
    np.testing.assert_array_equal(out.texture, want)
    np.testing.assert_array_equal(out.coarse, np.isin(want, COARSE_TEXTURES))
    assert set(want) == set(TEXTURES)  # the grid reaches every outcome


@pytest.mark.parametrize(
    "name", [p for p, _, _ in iter_coefficients(DSSAT_TEXTURE) if p != "sand_total"], ids=str
)
def test_every_threshold_moves_some_class(name: str) -> None:
    clay, silt, sand = GRID
    base = texture_class(clay, sand, silt).texture
    v = getattr(DSSAT_TEXTURE, name)
    step = 0.1 if name.endswith("weight") else 0.5
    moved = [
        texture_class(clay, sand, silt, dataclasses.replace(DSSAT_TEXTURE, **{name: v + d})).texture
        for d in (-step, step)
    ]
    assert any(np.any(m != base) for m in moved), name


def test_thresholds_are_labelled_and_not_calibrated() -> None:
    rows = list(iter_coefficients(TextureCoefficients()))
    assert len(rows) >= 40
    for path, f, _ in rows:
        prov = f.metadata["provenance"]
        assert prov.ref_version == "dssat-4.8.6.0" and prov.line, path
        assert prov.file in ("Soil/SoilUtilities/TextureClass.for", "Soil/SoilUtilities/SOILDYN.for"), path
        assert not f.metadata["calibrate"], path
        assert f.metadata["description"].strip(), path


# --------------------------------------------------------------------------------------- sand
def test_sand_is_formed_in_real4_with_a_floor() -> None:
    clay = np.asarray([30.1, 60.0, 12.3, 0.0], dtype=F)
    silt = np.asarray([20.3, 50.0, 45.6, 100.0], dtype=F)
    want = np.maximum((F(100.0) - clay) - silt, F(0.0))
    got = soildyn_sand(clay, silt)
    assert got.dtype == F
    np.testing.assert_array_equal(got, want)
    assert got[1] == 0.0 and got[3] == 0.0
