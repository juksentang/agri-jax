"""Host-side: the soil texture class of DSSAT-CSM v4.8.6.0 ``TEXTURECLASS`` and its ``COARSE`` flag
(NumPy, ``REAL*4``).

``SOILDYN`` RUNINIT calls ``TEXTURECLASS (CLAY, SAND, SILT, TEXTURE, COARSE)`` for every layer
(``Soil/SoilUtilities/SOILDYN.for:669-670``) after its texture defaults (:625-652, ported in
:func:`agrijax.io.dssat.native_n.soildyn_texture`) and after forming the sand content
``SAND = AMAX1(100. - CLAY - SILT, 0.)`` (:654-656; :func:`soildyn_sand`). ``TEXTURECLASS``
(``Soil/SoilUtilities/TextureClass.for:44-135``) tests twelve classes in a fixed order, the first
that holds wins (an ``IF``/``ELSEIF`` chain), on the contents in percent:

=============  ======  ====================================================================
class          coarse  condition (line)
=============  ======  ====================================================================
Sand           yes     SAND >= 85 and SILT + 1.5 CLAY <= 15 (:49)
LoamySand      yes     85 <= SAND < 90 and SILT + 1.5 CLAY >= 15, or 70 <= SAND < 85 and
                       SILT + 2 CLAY <= 30 (:54-58)
SandyLoam      yes     CLAY <= 20 and SAND >= 52 and SILT + 2 CLAY > 30, or CLAY < 7 and
                       SILT < 50 and 43 < SAND < 52 (:64-67)
Loam           no      7 <= CLAY <= 27 and 28 <= SILT < 50 and 23 <= SAND < 52 (:73-75)
SiltyLoam      no      50 <= SILT <= 88 and 12 <= CLAY <= 27, or 50 <= SILT < 80 and
                       0 <= CLAY < 12 (:80-84)
Silt           no      SILT >= 80 and CLAY < 12 (:88)
SandClayLoam   no      20 <= CLAY < 35 and 0 <= SILT < 28 and SAND >= 45 (:92-95)
ClayLoam       no      27 <= CLAY < 40 and 20 <= SAND < 45 (:100-101)
SiltClayLoam   no      27 <= CLAY < 40 and 0 <= SAND < 20 (:106-107)
SandyClay      no      CLAY >= 35 and SAND >= 45 (:112)
SiltyClay      no      CLAY >= 40 and SILT >= 40 (:117)
Clay           no      CLAY >= 40 and SAND < 45 and SILT < 40 (:122-123)
Unknown        no      no branch taken (:127-133)
=============  ======  ====================================================================

``COARSE`` is ``.FALSE.`` on entry (:44) and set only by the three coarse classes; the fine flag
(:45, :97-125) is local and not returned. The thirteenth outcome ``Unknown`` leaves ``COARSE``
``.FALSE.``; there the reference writes a message and stops the run (:130-133). :func:`texture_class`
returns ``Unknown`` with ``coarse = False`` and raises nothing: refusing a soil with an unknown
texture is the caller's decision. The sums ``SILT + 1.5 CLAY`` and ``SILT + 2 CLAY`` are formed in
``REAL*4`` as the reference does; every threshold is a field of :class:`TextureCoefficients`, kept
out of the calibration vector (a class boundary, not a physical parameter). Reference: DSSAT-CSM
v4.8.6.0 (BSD-3); file, line and routine are cited.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

from agrijax.core.coefficients import Coefficients, Provenance, coef

__all__ = [
    "COARSE_TEXTURES",
    "DSSAT_TEXTURE",
    "TEXTURES",
    "TextureClasses",
    "TextureCoefficients",
    "soildyn_sand",
    "texture_class",
]

REF = "dssat-4.8.6.0"
TEXTURECLASS_FOR = "Soil/SoilUtilities/TextureClass.for"
SOILDYN_FOR = "Soil/SoilUtilities/SOILDYN.for"
_GATE = "a class boundary of TEXTURECLASS, not a physical parameter"
_F = np.float32

#: the outcomes of ``TEXTURECLASS`` in the order it tests them, ``Unknown`` last (TextureClass.for:50-129)
TEXTURES: tuple[str, ...] = (
    "Sand",
    "LoamySand",
    "SandyLoam",
    "Loam",
    "SiltyLoam",
    "Silt",
    "SandClayLoam",
    "ClayLoam",
    "SiltClayLoam",
    "SandyClay",
    "SiltyClay",
    "Clay",
    "Unknown",
)
#: the classes with ``COARSE = .TRUE.`` (TextureClass.for:51, 60, 69)
COARSE_TEXTURES: tuple[str, ...] = ("Sand", "LoamySand", "SandyLoam")


def _p(line: int, note: str = _GATE) -> Provenance:
    return Provenance.at(REF, f"{TEXTURECLASS_FOR}:{line}", routine="TEXTURECLASS", note=note)


def _t(value: float, unit: str, description: str, line: int, note: str = _GATE) -> Any:
    return coef(value, unit, description, _p(line, note), calibrate=False)


class TextureCoefficients(Coefficients):
    """The class boundaries of ``TEXTURECLASS`` (module docstring) and the sand content ``SOILDYN``
    forms before calling it."""

    # SOILDYN RUNINIT: SAND = AMAX1(100. - CLAY - SILT, 0.)
    sand_total: float = coef(
        100.0,
        "%",
        "the whole of the mineral fraction: SAND = 100 - CLAY - SILT",
        Provenance.at(REF, f"{SOILDYN_FOR}:655", routine="SOILDYN", note="also the floor 0 of :656"),
        calibrate=False,
    )
    # Sand
    sand_sand_min: float = _t(85.0, "%", "least sand content of the class Sand", 49)
    sand_fines_max: float = _t(15.0, "%", "largest SILT + 1.5 CLAY of the class Sand", 49)
    fines_clay_weight: float = _t(
        1.5, "-", "weight of the clay content in SILT + 1.5 CLAY (classes Sand, LoamySand)", 49, "also :56"
    )
    # LoamySand
    loamy_sand_sand_min: float = _t(85.0, "%", "least sand content of the first LoamySand branch", 54)
    loamy_sand_sand_max: float = _t(
        90.0, "%", "sand content below which the first LoamySand branch holds", 54
    )
    loamy_sand_fines_min: float = _t(15.0, "%", "least SILT + 1.5 CLAY of the first LoamySand branch", 56)
    loamy_sand_sand2_min: float = _t(70.0, "%", "least sand content of the second LoamySand branch", 57)
    loamy_sand_sand2_max: float = _t(
        85.0, "%", "sand content below which the second LoamySand branch holds", 57
    )
    fines2_clay_weight: float = _t(
        2.0, "-", "weight of the clay content in SILT + 2 CLAY (classes LoamySand, SandyLoam)", 58, "also :65"
    )
    loamy_sand_fines2_max: float = _t(30.0, "%", "largest SILT + 2 CLAY of the second LoamySand branch", 58)
    # SandyLoam
    sandy_loam_clay_max: float = _t(20.0, "%", "largest clay content of the first SandyLoam branch", 64)
    sandy_loam_sand_min: float = _t(52.0, "%", "least sand content of the first SandyLoam branch", 64)
    sandy_loam_fines2_min: float = _t(
        30.0, "%", "SILT + 2 CLAY above which the first SandyLoam branch holds", 65
    )
    sandy_loam_clay2_max: float = _t(
        7.0, "%", "clay content below which the second SandyLoam branch holds", 66
    )
    sandy_loam_silt2_max: float = _t(
        50.0, "%", "silt content below which the second SandyLoam branch holds", 66
    )
    sandy_loam_sand2_min: float = _t(
        43.0, "%", "sand content above which the second SandyLoam branch holds", 66
    )
    sandy_loam_sand2_max: float = _t(
        52.0, "%", "sand content below which the second SandyLoam branch holds", 67
    )
    # Loam
    loam_clay_min: float = _t(7.0, "%", "least clay content of the class Loam", 73)
    loam_clay_max: float = _t(27.0, "%", "largest clay content of the class Loam", 73)
    loam_silt_min: float = _t(28.0, "%", "least silt content of the class Loam", 74)
    loam_silt_max: float = _t(50.0, "%", "silt content below which the class Loam holds", 74)
    loam_sand_min: float = _t(23.0, "%", "least sand content of the class Loam", 75)
    loam_sand_max: float = _t(52.0, "%", "sand content below which the class Loam holds", 75)
    # SiltyLoam
    silty_loam_silt_min: float = _t(50.0, "%", "least silt content of the first SiltyLoam branch", 80)
    silty_loam_silt_max: float = _t(88.0, "%", "largest silt content of the first SiltyLoam branch", 80)
    silty_loam_clay_min: float = _t(12.0, "%", "least clay content of the first SiltyLoam branch", 82)
    silty_loam_clay_max: float = _t(27.0, "%", "largest clay content of the first SiltyLoam branch", 82)
    silty_loam_silt2_min: float = _t(50.0, "%", "least silt content of the second SiltyLoam branch", 83)
    silty_loam_silt2_max: float = _t(
        80.0, "%", "silt content below which the second SiltyLoam branch holds", 83
    )
    silty_loam_clay2_min: float = _t(0.0, "%", "least clay content of the second SiltyLoam branch", 84)
    silty_loam_clay2_max: float = _t(
        12.0, "%", "clay content below which the second SiltyLoam branch holds", 84
    )
    # Silt
    silt_silt_min: float = _t(80.0, "%", "least silt content of the class Silt", 88)
    silt_clay_max: float = _t(12.0, "%", "clay content below which the class Silt holds", 88)
    # SandClayLoam
    sandy_clay_loam_clay_min: float = _t(20.0, "%", "least clay content of the class SandClayLoam", 92)
    sandy_clay_loam_clay_max: float = _t(
        35.0, "%", "clay content below which the class SandClayLoam holds", 92
    )
    sandy_clay_loam_silt_min: float = _t(0.0, "%", "least silt content of the class SandClayLoam", 93)
    sandy_clay_loam_silt_max: float = _t(
        28.0, "%", "silt content below which the class SandClayLoam holds", 93
    )
    sandy_clay_loam_sand_min: float = _t(45.0, "%", "least sand content of the class SandClayLoam", 95)
    # ClayLoam
    clay_loam_clay_min: float = _t(27.0, "%", "least clay content of the class ClayLoam", 100)
    clay_loam_clay_max: float = _t(40.0, "%", "clay content below which the class ClayLoam holds", 100)
    clay_loam_sand_min: float = _t(20.0, "%", "least sand content of the class ClayLoam", 101)
    clay_loam_sand_max: float = _t(45.0, "%", "sand content below which the class ClayLoam holds", 101)
    # SiltClayLoam
    silty_clay_loam_clay_min: float = _t(27.0, "%", "least clay content of the class SiltClayLoam", 106)
    silty_clay_loam_clay_max: float = _t(
        40.0, "%", "clay content below which the class SiltClayLoam holds", 106
    )
    silty_clay_loam_sand_min: float = _t(0.0, "%", "least sand content of the class SiltClayLoam", 107)
    silty_clay_loam_sand_max: float = _t(
        20.0, "%", "sand content below which the class SiltClayLoam holds", 107
    )
    # SandyClay
    sandy_clay_clay_min: float = _t(35.0, "%", "least clay content of the class SandyClay", 112)
    sandy_clay_sand_min: float = _t(45.0, "%", "least sand content of the class SandyClay", 112)
    # SiltyClay
    silty_clay_clay_min: float = _t(40.0, "%", "least clay content of the class SiltyClay", 117)
    silty_clay_silt_min: float = _t(40.0, "%", "least silt content of the class SiltyClay", 117)
    # Clay
    clay_clay_min: float = _t(40.0, "%", "least clay content of the class Clay", 122)
    clay_sand_max: float = _t(45.0, "%", "sand content below which the class Clay holds", 122)
    clay_silt_max: float = _t(40.0, "%", "silt content below which the class Clay holds", 123)


#: the DSSAT-CSM v4.8.6.0 values
DSSAT_TEXTURE = TextureCoefficients()


class TextureClasses(NamedTuple):
    """The outcome of :func:`texture_class` per layer: the class name (one of :data:`TEXTURES`) and
    ``COARSE``."""

    texture: np.ndarray  # str, one of TEXTURES
    coarse: np.ndarray  # bool


def soildyn_sand(clay: Any, silt: Any, c: TextureCoefficients = DSSAT_TEXTURE) -> np.ndarray:
    """Host-side: ``SAND = AMAX1(100. - CLAY - SILT, 0.)`` [%] in ``REAL*4``, left to right, as
    ``SOILDYN`` RUNINIT forms it before ``TEXTURECLASS`` (S/SoilUtilities/SOILDYN.for:655-656)."""
    clay = np.asarray(clay, dtype=_F)
    silt = np.asarray(silt, dtype=_F)
    return np.maximum((_F(c.sand_total) - clay) - silt, _F(0.0)).astype(_F)


def texture_class(clay: Any, sand: Any, silt: Any, c: TextureCoefficients = DSSAT_TEXTURE) -> TextureClasses:
    """Host-side: ``TEXTURECLASS (CLAY, SAND, SILT, TEXTURE, COARSE)`` on each layer (module
    docstring), the contents [%] taken as ``REAL*4``. Returns one of the thirteen outcomes of
    :data:`TEXTURES` per layer and ``coarse`` (``False`` for ``Unknown``); raises nothing (a ``NaN``
    content takes no branch and gives ``Unknown``).

    Source: DSSAT-CSM v4.8.6.0 Soil/SoilUtilities/TextureClass.for:44-135 (BSD-3).
    """
    clay = np.asarray(clay, dtype=_F)
    sand = np.asarray(sand, dtype=_F)
    silt = np.asarray(silt, dtype=_F)
    k = lambda v: _F(v)  # noqa: E731
    fines = silt + k(c.fines_clay_weight) * clay  # SILT + 1.5 * CLAY, REAL*4
    fines2 = silt + k(c.fines2_clay_weight) * clay  # SILT + 2.0 * CLAY, REAL*4
    rules = (
        # Sand (:49)
        (sand >= k(c.sand_sand_min)) & (fines <= k(c.sand_fines_max)),
        # LoamySand (:54-58)
        (
            (sand >= k(c.loamy_sand_sand_min))
            & (sand < k(c.loamy_sand_sand_max))
            & (fines >= k(c.loamy_sand_fines_min))
        )
        | (
            (sand >= k(c.loamy_sand_sand2_min))
            & (sand < k(c.loamy_sand_sand2_max))
            & (fines2 <= k(c.loamy_sand_fines2_max))
        ),
        # SandyLoam (:64-67)
        (
            (clay <= k(c.sandy_loam_clay_max))
            & (sand >= k(c.sandy_loam_sand_min))
            & (fines2 > k(c.sandy_loam_fines2_min))
        )
        | (
            (clay < k(c.sandy_loam_clay2_max))
            & (silt < k(c.sandy_loam_silt2_max))
            & (sand > k(c.sandy_loam_sand2_min))
            & (sand < k(c.sandy_loam_sand2_max))
        ),
        # Loam (:73-75)
        (clay >= k(c.loam_clay_min))
        & (clay <= k(c.loam_clay_max))
        & (silt >= k(c.loam_silt_min))
        & (silt < k(c.loam_silt_max))
        & (sand >= k(c.loam_sand_min))
        & (sand < k(c.loam_sand_max)),
        # SiltyLoam (:80-84)
        (
            (silt >= k(c.silty_loam_silt_min))
            & (silt <= k(c.silty_loam_silt_max))
            & (clay >= k(c.silty_loam_clay_min))
            & (clay <= k(c.silty_loam_clay_max))
        )
        | (
            (silt >= k(c.silty_loam_silt2_min))
            & (silt < k(c.silty_loam_silt2_max))
            & (clay >= k(c.silty_loam_clay2_min))
            & (clay < k(c.silty_loam_clay2_max))
        ),
        # Silt (:88)
        (silt >= k(c.silt_silt_min)) & (clay < k(c.silt_clay_max)),
        # SandClayLoam (:92-95)
        (clay >= k(c.sandy_clay_loam_clay_min))
        & (clay < k(c.sandy_clay_loam_clay_max))
        & (silt >= k(c.sandy_clay_loam_silt_min))
        & (silt < k(c.sandy_clay_loam_silt_max))
        & (sand >= k(c.sandy_clay_loam_sand_min)),
        # ClayLoam (:100-101)
        (clay >= k(c.clay_loam_clay_min))
        & (clay < k(c.clay_loam_clay_max))
        & (sand >= k(c.clay_loam_sand_min))
        & (sand < k(c.clay_loam_sand_max)),
        # SiltClayLoam (:106-107)
        (clay >= k(c.silty_clay_loam_clay_min))
        & (clay < k(c.silty_clay_loam_clay_max))
        & (sand >= k(c.silty_clay_loam_sand_min))
        & (sand < k(c.silty_clay_loam_sand_max)),
        # SandyClay (:112)
        (clay >= k(c.sandy_clay_clay_min)) & (sand >= k(c.sandy_clay_sand_min)),
        # SiltyClay (:117)
        (clay >= k(c.silty_clay_clay_min)) & (silt >= k(c.silty_clay_silt_min)),
        # Clay (:122-123)
        (clay >= k(c.clay_clay_min)) & (sand < k(c.clay_sand_max)) & (silt < k(c.clay_silt_max)),
    )
    shape = np.broadcast_shapes(clay.shape, sand.shape, silt.shape)
    rules = tuple(np.broadcast_to(r, shape) for r in rules)
    index = np.select(rules, list(range(len(rules))), default=len(rules))
    texture = np.asarray(np.asarray(TEXTURES)[index])
    coarse = np.isin(texture, COARSE_TEXTURES)
    return TextureClasses(texture=texture, coarse=coarse)
