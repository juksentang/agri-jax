"""The numbers DSSAT-CSM v4.8.6.0 ``STEMP`` / ``SOILT`` hard-code (``SPAM/STEMP.for``).

Each field names its unit, meaning, the ``STEMP.for`` line and the statement it comes from. The
soil-thermal coefficients (the damping depth's bulk-density curve, the water-content factor, the
hottest day of the year) are calibratable; the unit conversions, the rounding scales and the loop
counts of the reference are leaves kept out of the calibration vector, or static.

Source: DSSAT-CSM v4.8.6.0 SPAM/STEMP.for (BSD-3, Copyright 1998-2026 DSSAT Foundation, University
of Florida, International Fertilizer Development Center); the EPIC soil temperature equations
(Williams et al. 1984, as cited in the reference's header).
"""

from __future__ import annotations

from typing import Any

from agrijax.core.coefficients import Coefficients, Provenance, coef

__all__ = ["STEMP_COEFFICIENTS", "StempCoefficients"]

_REF = "dssat-4.8.6.0"
_FILE = "SPAM/STEMP.for"
_CONST = "constant of the reference arithmetic, not calibrated"


def _at(line: int, routine: str, statement: str, **kw: Any) -> Provenance:
    return Provenance.at(_REF, f"{_FILE}:{line}", routine=routine, statement=statement, **kw)


class StempCoefficients(Coefficients):
    """``STEMP`` (season initialisation and daily rate) and ``SOILT`` (the daily profile)."""

    hday_south: float = coef(
        20.0,
        "d",
        "day of year of the hottest soil temperature in the southern hemisphere (XLAT < 0)",
        _at(143, "STEMP", "HDAY =  20.0"),
    )
    hday_north: float = coef(
        200.0,
        "d",
        "day of year of the hottest soil temperature in the northern hemisphere",
        _at(145, "STEMP", "HDAY = 200.0"),
    )
    half_layer_mm_per_cm: float = coef(
        5.0,
        "mm cm-1",
        "depth of a layer's midpoint per cm of thickness (mm per cm over 2)",
        _at(159, "STEMP", "DSMID(L) = CUMDPT + DLI(L)* 5.0", note=_CONST),
        calibrate=False,
    )
    mm_per_cm: float = coef(
        10.0,
        "mm cm-1",
        "millimetres per centimetre of the profile depth CUMDPT",
        _at(160, "STEMP", "CUMDPT   = CUMDPT + DLI(L)*10.0", note=_CONST),
        calibrate=False,
    )
    fx_bd_scale: float = coef(
        686.0,
        "g cm-3",
        "scale of the bulk-density curve FX = ABD / (ABD + 686 exp(-5.63 ABD))",
        _at(223, "STEMP", "FX     = ABD/(ABD+686.0*EXP(-5.63*ABD))"),
    )
    fx_bd_rate: float = coef(
        5.63,
        "cm3 g-1",
        "rate of the bulk-density curve FX",
        _at(223, "STEMP", "FX     = ABD/(ABD+686.0*EXP(-5.63*ABD))"),
    )
    dp_base: float = coef(
        1000.0,
        "mm",
        "maximum damping depth at zero bulk-density factor (DP = 1000 + 2500 FX)",
        _at(224, "STEMP", "DP     = 1000.0 + 2500.0*FX"),
    )
    dp_slope: float = coef(
        2500.0,
        "mm",
        "increase of the maximum damping depth per unit FX",
        _at(224, "STEMP", "DP     = 1000.0 + 2500.0*FX"),
    )
    ww_base: float = coef(
        0.356,
        "-",
        "water-content scale WW = 0.356 - 0.144 ABD at zero bulk density",
        _at(225, "STEMP", "WW     = 0.356  - 0.144*ABD"),
    )
    ww_slope: float = coef(
        0.144,
        "cm3 g-1",
        "decrease of WW per unit bulk density",
        _at(225, "STEMP", "WW     = 0.356  - 0.144*ABD"),
    )
    dd_ref: float = coef(
        500.0,
        "mm",
        "damping depth of a wet soil: B = ln(500 / DP)",
        _at(226, "STEMP", "B      = ALOG(500.0/DP)"),
    )
    tma_decimals: int = coef(
        4,
        "-",
        "decimals the 5-day temperature buffer TMA keeps (NINT(x * 10000) / 10000)",
        _at(320, "SOILT", "TMA(1) = NINT(TMA(1)*10000.)/10000.", note="also STEMP.for:186"),
        static=True,
    )
    st_decimals: int = coef(
        3,
        "-",
        "decimals of the layer temperatures ST (NINT(x * 1000) / 1000)",
        _at(357, "SOILT", "ST(L) = NINT(ST(L) * 1000.) / 1000.", note=_CONST),
        static=True,
    )
    tma_days: int = coef(
        5,
        "-",
        "length of the buffer of daily surface temperatures TMA",
        _at(60, "STEMP", "REAL TMA(5)", note=_CONST),
        static=True,
    )
    tma_count: float = coef(
        5.0,
        "-",
        "days of the buffer as a REAL: ATOT = 5 TMA(1) at the start, mean ATOT / 5",
        _at(352, "SOILT", "DT = ATOT / 5.0 - TA", note="also STEMP.for:188 ATOT = TMA(1) * 5.0"),
        calibrate=False,
    )
    init_iterations: int = coef(
        8,
        "-",
        "SOILT calls of the season initialisation (spin-up of the buffer)",
        _at(194, "STEMP", "DO I = 1, 8", note=_CONST),
        static=True,
    )
    alx_per_day: float = coef(
        0.0174,
        "rad d-1",
        "angle of the annual temperature wave per day (2 pi / 365, as the reference rounds it)",
        _at(302, "SOILT", "ALX    = (FLOAT(DOY) - HDAY) * 0.0174"),
        calibrate=False,
    )
    srad_factor: float = coef(
        0.03,
        "m2 d MJ-1",
        "radiation factor of the surface temperature TAVG + (TMAX - TAVG) sqrt(0.03 SRAD) (METMP = R)",
        _at(315, "SOILT", "SQRT(SRAD * 0.03)) + ALBEDO * TMA(1)"),
    )
    wc_min: float = coef(
        0.01,
        "cm",
        "least extractable soil water of the water-content ratio WC",
        _at(333, "SOILT", "WC = AMAX1(0.01, PESW) / (WW * CUMDPT) * 10.0"),
    )
    wc_mm_per_cm: float = coef(
        10.0,
        "mm cm-1",
        "millimetres per centimetre of PESW in WC",
        _at(333, "SOILT", "WC = AMAX1(0.01, PESW) / (WW * CUMDPT) * 10.0", note=_CONST),
        calibrate=False,
    )
    half_amplitude: float = coef(
        2.0,
        "-",
        "TAMP is the full annual range: the wave's amplitude is TAMP / 2",
        _at(351, "SOILT", "TA = TAV + TAMP * COS(ALX) / 2.0", note="also STEMP.for:356, 363"),
        calibrate=False,
    )


#: the DSSAT-CSM v4.8.6.0 values of :class:`StempCoefficients`
STEMP_COEFFICIENTS = StempCoefficients()
