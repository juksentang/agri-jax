"""The numbers DSSAT-CSM v4.8.6.0 ``SoilNi`` and its subroutines hard-code (``Soil/Inorganic_N``,
``Soil/GHG``).

Each field names its unit, meaning, the source line and the statement it comes from. The process
coefficients (nitrification, denitrification, urea hydrolysis, the soil water and temperature
factors) are calibratable; unit conversions, thresholds that gate a branch, the ring-buffer
lengths of ``nox_pulse`` and the particle density of the porosity are leaves kept out of the
calibration vector, or static.

Source: DSSAT-CSM v4.8.6.0 Soil/Inorganic_N/SoilNi_init.for, SOILNI.for, NFLUX.for, OXLAYER.for,
EQUIL2.for; Soil/FloodN/Flood_Chem.for; Soil/GHG/Denit_Ceres.for, diffusiv.for, nox_pulse.f90;
Soil/SoilUtilities/SOILDYN.for;
Utilities/ModuleDefs.for (BSD-3, Copyright 1998-2026 DSSAT Foundation, University of Florida,
International Fertilizer Development Center). Gilmour (1984) nitrification, Godwin and Jones
(1991) and Godwin and Singh (1998) CERES nitrogen, Del Grosso et al. (2000) N2O and NO, Davidson
and Trumbore (1995) diffusivity, as cited in the reference's comments.
"""

from __future__ import annotations

from typing import Any

from agrijax.core.coefficients import Coefficients, Provenance, coef

__all__ = ["SOILNI_COEFFICIENTS", "SoilNiCoefficients"]

_REF = "dssat-4.8.6.0"
_INIT = "Soil/Inorganic_N/SoilNi_init.for"
_SOILNI = "Soil/Inorganic_N/SOILNI.for"
_NFLUX = "Soil/Inorganic_N/NFLUX.for"
_DENIT = "Soil/GHG/Denit_Ceres.for"
_DIFF = "Soil/GHG/diffusiv.for"
_NOX = "Soil/GHG/nox_pulse.f90"
_SOILDYN = "Soil/SoilUtilities/SOILDYN.for"
_DEFS = "Utilities/ModuleDefs.for"
_OXLAYER = "Soil/Inorganic_N/OXLAYER.for"
_EQUIL2 = "Soil/Inorganic_N/EQUIL2.for"
_FLOOD = "Soil/FloodN/Flood_Chem.for"
_CONST = "constant of the reference arithmetic, not calibrated"
_GATE = "threshold of a branch of the reference, not calibrated"


def _at(file: str, line: int, routine: str, statement: str, **kw: Any) -> Provenance:
    return Provenance.at(_REF, f"{file}:{line}", routine=routine, statement=statement, **kw)


class SoilNiCoefficients(Coefficients):
    """``SoilNi_init``, ``SoilNi`` RATE (urea hydrolysis, net mineralisation, Gilmour nitrification
    and its N2O/NO share, the NO step of the denitrification), ``Denit_Ceres``,
    ``DayCent_diffusivity``, ``nox_pulse``, ``NFLUX``, the porosity and the top-layer organic carbon
    of ``SOILDYN``, and the oxidation layer: ``OXLAYER`` with the SEASINIT branch of ``FLOOD_CHEM``,
    ``EQUIL2`` and ``AMTHERM``."""

    # ---------------------------------------------------------------- SoilNi_init, SEASINIT
    tfnity_st_min: float = coef(
        5.0,
        "degC",
        "soil temperature below which the initial nitrification temperature factor TFNITY is 0",
        _at(_INIT, 115, "SoilNi_init", "IF (ST(L) .LT. 5.0) THEN", note=_GATE),
        calibrate=False,
    )
    tfnity_st2: float = coef(
        0.0009766,
        "degC-2",
        "initial nitrification temperature factor TFNITY per squared soil temperature",
        _at(_INIT, 118, "SoilNi_init", "TFNITY(L) = 0.0009766 * ST(L) * ST(L)"),
    )
    n_init_floor: float = coef(
        1e-6,
        "mg kg-1",
        "least initial NO3 and NH4 concentration of a layer",
        _at(_INIT, 127, "SoilNi_init", "NO3(L) = AMAX1 (NO3(L), 1.E-6)", note="also :128 for NH4"),
        calibrate=False,
    )
    swef_max: float = coef(
        0.9,
        "-",
        "air-dry fraction of LL of the top layer SWEF = 0.9 - 0.00038 (DLAYR(1) - 30)^2 at 30 cm",
        _at(_SOILNI, 292, "SoilNi", "SWEF = 0.9-0.00038*(DLAYR(1)-30.)**2"),
    )
    swef_curv: float = coef(
        0.00038,
        "cm-2",
        "curvature of SWEF in the top-layer thickness",
        _at(_SOILNI, 292, "SoilNi", "SWEF = 0.9-0.00038*(DLAYR(1)-30.)**2"),
    )
    swef_dlayr_ref: float = coef(
        30.0,
        "cm",
        "top-layer thickness of the largest SWEF",
        _at(_SOILNI, 292, "SoilNi", "SWEF = 0.9-0.00038*(DLAYR(1)-30.)**2"),
    )
    # ---------------------------------------------------------------- RATE: uptake, water factor
    kg_ha_per_g_m2: float = coef(
        10.0,
        "kg ha-1 g-1 m2",
        "kilograms per hectare in a gram per square metre (WTNUP accumulates g[N] m-2)",
        _at(_SOILNI, 357, "SoilNi", "WTNUP = WTNUP + (UNO3(L) + UNH4(L)) / 10.", note=_CONST),
        calibrate=False,
    )
    wfsom_wet_slope: float = coef(
        0.5,
        "-",
        "decrease of the soil water factor WFSOM per fraction of the excess water above DUL",
        _at(_SOILNI, 501, "SoilNi", "WFSOM = 1.0 - 0.5 * XL"),
    )
    # ---------------------------------------------------------------- RATE: urea hydrolysis
    tfurea_st_scale: float = coef(
        40.0,
        "degC",
        "soil temperature scale of the urea hydrolysis temperature factor TFUREA = ST / 40 + 0.2",
        _at(_SOILNI, 514, "SoilNi", "TFUREA = (ST(L) / 40.) + 0.20"),
    )
    tfurea_base: float = coef(
        0.20,
        "-",
        "urea hydrolysis temperature factor at 0 degC",
        _at(_SOILNI, 514, "SoilNi", "TFUREA = (ST(L) / 40.) + 0.20"),
    )
    ak_base: float = coef(
        -1.12,
        "d-1",
        "intercept of the maximum urea hydrolysis rate AK",
        _at(_SOILNI, 526, "SoilNi", "AK = -1.12 + 1.31 * SSOMC(L) * 1.E-4 * KG2PPM(L) + 0.203*PH(L)"),
    )
    ak_oc: float = coef(
        1.31,
        "d-1",
        "increase of AK per percent organic carbon (SSOMC 1e-4 KG2PPM)",
        _at(_SOILNI, 526, "SoilNi", "AK = -1.12 + 1.31 * SSOMC(L) * 1.E-4 * KG2PPM(L) + 0.203*PH(L)"),
    )
    ak_ph: float = coef(
        0.203,
        "d-1",
        "increase of AK per pH unit",
        _at(_SOILNI, 526, "SoilNi", "AK = -1.12 + 1.31 * SSOMC(L) * 1.E-4 * KG2PPM(L) + 0.203*PH(L)"),
    )
    ak_oc_ph: float = coef(
        0.155,
        "d-1",
        "decrease of AK per percent organic carbon and pH unit",
        _at(_SOILNI, 527, "SoilNi", "- 0.155 * SSOMC(L) * 1.E-4 * KG2PPM(L) * PH(L)"),
    )
    pct_oc_per_ppm_c: float = coef(
        1e-4,
        "kg mg-1 ha-1",
        "percent organic carbon per mg[C] kg-1 (SSOMC KG2PPM in mg kg-1 times 1e-4)",
        _at(_SOILNI, 526, "SoilNi", "AK = -1.12 + 1.31 * SSOMC(L) * 1.E-4 * KG2PPM(L) + 0.203*PH(L)",
            note=_CONST),
        calibrate=False,
    )  # fmt: skip
    ak_min: float = coef(
        0.25,
        "d-1",
        "least maximum urea hydrolysis rate",
        _at(_SOILNI, 528, "SoilNi", "AK = AMAX1 (AK, 0.25)"),
    )
    wfurea_offset: float = coef(
        0.20,
        "-",
        "urea hydrolysis water factor WFUREA = WFSOM + 0.2",
        _at(_SOILNI, 541, "SoilNi", "WFUREA = WFSOM + 0.20"),
    )
    # ---------------------------------------------------------------- RATE: Gilmour nitrification
    kelvin_offset: float = coef(
        273.0,
        "K",
        "degC to K as the reference writes it (273, not 273.15)",
        _at(_SOILNI, 621, "SoilNi", "TKELVIN = ST(L) + 273.0", note=_CONST),
        calibrate=False,
    )
    nit_activation: float = coef(
        6572.0,
        "K",
        "activation temperature of the nitrification rate TFACTOR = exp(-6572 / T + 21.4)",
        _at(_SOILNI, 622, "SoilNi", "TFACTOR = EXP(-6572 / TKELVIN + 21.4)"),
    )
    nit_log_rate: float = coef(
        21.4,
        "-",
        "logarithm of the nitrification rate at infinite temperature",
        _at(_SOILNI, 622, "SoilNi", "TFACTOR = EXP(-6572 / TKELVIN + 21.4)"),
    )
    wf2_wet_slope: float = coef(
        2.5,
        "-",
        "decrease of the nitrification water factor WF2 per unit SW / SAT above DUL",
        _at(_SOILNI, 626, "SoilNi", "WF2 = -2.5 * WFPL + 2.55"),
    )
    wf2_wet_base: float = coef(
        2.55,
        "-",
        "nitrification water factor WF2 above DUL at SW / SAT = 0",
        _at(_SOILNI, 626, "SoilNi", "WF2 = -2.5 * WFPL + 2.55"),
    )
    wf2_dry_break: float = coef(
        0.4,
        "-",
        "SW / SAT above which WF2 = 1 below DUL",
        _at(_SOILNI, 628, "SoilNi", "IF (WFPL .GT. 0.4) THEN"),
    )
    wf2_dry_slope: float = coef(
        3.15,
        "-",
        "increase of WF2 per unit SW / SAT below the break",
        _at(_SOILNI, 631, "SoilNi", "WF2 = 3.15 * WFPL - 0.1"),
    )
    wf2_dry_base: float = coef(
        -0.1,
        "-",
        "WF2 below the break at SW / SAT = 0",
        _at(_SOILNI, 631, "SoilNi", "WF2 = 3.15 * WFPL - 0.1"),
    )
    phfact_slope: float = coef(
        0.33,
        "-",
        "increase of the nitrification pH factor PHFACT = min(1, 0.33 PH - 1.36) per pH unit",
        _at(_SOILNI, 637, "SoilNi", "PHFACT  = AMIN1 (1.0, 0.33 * PH(L) - 1.36)"),
    )
    phfact_base: float = coef(
        -1.36,
        "-",
        "PHFACT at pH 0",
        _at(_SOILNI, 637, "SoilNi", "PHFACT  = AMIN1 (1.0, 0.33 * PH(L) - 1.36)"),
    )
    tfnity_nh4_min: float = coef(
        0.01,
        "mg kg-1",
        "NH4 concentration at or below which the nitrification lag counter TFNITY is reset",
        _at(_SOILNI, 669, "SoilNi", "IF (NH4(L).LE. 0.01) THEN", note=_GATE),
        calibrate=False,
    )
    pn2o_nitrif: float = coef(
        0.001,
        "-",
        "fraction of the nitrified N emitted as N2O (pn2Onitrif, calibrated for DayCent)",
        _at(_SOILNI, 260, "SoilNi", "pn2Onitrif = .001"),
    )
    nitrif_min: float = coef(
        1e-6,
        "kg ha-1 d-1",
        "nitrification above which the N2O and NO shares are formed",
        _at(_SOILNI, 688, "SoilNi", "if (NITRIF(L) > 1.E-6) then", note=_GATE),
        calibrate=False,
    )
    no_n2o_base: float = coef(
        8.0,
        "-",
        "NO:N2O ratio at the centre of the diffusivity response",
        _at(_SOILNI, 695, "SoilNi", "NO_N2O_ratio(L) = 8.0+(18.0*atan(0.75*PI*(10*dD0(L)-1.86)))/PI"),
    )
    no_n2o_amp: float = coef(
        18.0,
        "-",
        "amplitude of the arctangent NO:N2O response to the relative diffusivity",
        _at(_SOILNI, 695, "SoilNi", "NO_N2O_ratio(L) = 8.0+(18.0*atan(0.75*PI*(10*dD0(L)-1.86)))/PI"),
    )
    no_n2o_steep: float = coef(
        0.75,
        "-",
        "steepness (times pi) of the NO:N2O response",
        _at(_SOILNI, 695, "SoilNi", "NO_N2O_ratio(L) = 8.0+(18.0*atan(0.75*PI*(10*dD0(L)-1.86)))/PI"),
    )
    no_n2o_dd0_scale: float = coef(
        10.0,
        "-",
        "scale of the relative diffusivity dD0 in the NO:N2O response",
        _at(_SOILNI, 695, "SoilNi", "NO_N2O_ratio(L) = 8.0+(18.0*atan(0.75*PI*(10*dD0(L)-1.86)))/PI"),
    )
    no_n2o_centre: float = coef(
        1.86,
        "-",
        "centre of the NO:N2O response in 10 dD0",
        _at(_SOILNI, 695, "SoilNi", "NO_N2O_ratio(L) = 8.0+(18.0*atan(0.75*PI*(10*dD0(L)-1.86)))/PI"),
    )
    no_n2o_agri: float = coef(
        0.5,
        "-",
        "factor of the NO:N2O ratio for agricultural systems",
        _at(_SOILNI, 697, "SoilNi", "NO_N2O_ratio(L) = NO_N2O_ratio(L) * 0.5"),
    )
    pi: float = coef(
        3.14159265,
        "-",
        "pi as the reference declares it (REAL*4)",
        _at(_DEFS, 63, "ModuleDefs", "&    PI = 3.14159265,", note=_CONST),
        calibrate=False,
    )
    # ---------------------------------------------------------------- Denit_Ceres
    denit_no3_min: float = coef(
        0.01,
        "mg kg-1",
        "NO3 concentration above which a layer denitrifies",
        _at(_DENIT, 93, "Denit_Ceres", "IF (NO3(L) .GT. 0.01 .AND. SW(L) .GT. DUL(L) .AND.", note=_GATE),
        calibrate=False,
    )
    denit_st_min: float = coef(
        5.0,
        "degC",
        "soil temperature at or above which a layer denitrifies",
        _at(_DENIT, 94, "Denit_Ceres", "&       ST(L) .GE. 5.0) THEN", note=_GATE),
        calibrate=False,
    )
    cw_base: float = coef(
        24.5,
        "mg kg-1",
        "water-extractable carbon CW at zero soil carbon",
        _at(_DENIT, 127, "Denit_Ceres", "CW = 24.5 + 0.0031 * (SSOMC(L) + 0.2 * LITC(L)) * KG2PPM(L)"),
    )
    cw_slope: float = coef(
        0.0031,
        "-",
        "water-extractable fraction of the soil carbon concentration",
        _at(_DENIT, 127, "Denit_Ceres", "CW = 24.5 + 0.0031 * (SSOMC(L) + 0.2 * LITC(L)) * KG2PPM(L)"),
    )
    cw_litter: float = coef(
        0.2,
        "-",
        "weight of the litter carbon in CW",
        _at(_DENIT, 127, "Denit_Ceres", "CW = 24.5 + 0.0031 * (SSOMC(L) + 0.2 * LITC(L)) * KG2PPM(L)"),
    )
    tfdenit_base: float = coef(
        0.1,
        "-",
        "denitrification temperature factor TFDENIT = 0.1 exp(0.046 ST) at 0 degC",
        _at(_DENIT, 158, "Denit_Ceres", "TFDENIT = 0.1 * EXP (0.046 * ST(L))"),
    )
    tfdenit_rate: float = coef(
        0.046,
        "degC-1",
        "exponential rate of TFDENIT in the soil temperature",
        _at(_DENIT, 158, "Denit_Ceres", "TFDENIT = 0.1 * EXP (0.046 * ST(L))"),
    )
    dlag_days: int = coef(
        5,
        "d",
        "consecutive wet days before denitrification starts (DLAG)",
        _at(_DENIT, 171, "Denit_Ceres", "IF (DLAG(L) .LT. 5) THEN", note=_GATE),
        static=True,
    )
    denit_rate: float = coef(
        6.0,
        "-",
        "denitrification rate constant (in units of denit_rate_scale per mg kg-1 of CW)",
        _at(_DENIT, 179, "Denit_Ceres", "DENITRIF(L) = 6.0 * 1.E-04 * CW * NO3(L) * WFDENIT *"),
    )
    denit_rate_scale: float = coef(
        1e-4,
        "kg mg-1",
        "scale of the denitrification rate constant (the reference's REAL*4 product 6.0 * 1.E-04)",
        _at(_DENIT, 179, "Denit_Ceres", "DENITRIF(L) = 6.0 * 1.E-04 * CW * NO3(L) * WFDENIT *", note=_CONST),
        calibrate=False,
    )
    n2o_half_no3: float = coef(
        30.0,
        "mg kg-1",
        "NO3 concentration of an N2O fraction 1/2 of the denitrification (NO3 / (NO3 + 30))",
        _at(_DENIT, 226, "Denit_Ceres", "Rn2odenit = NO3(L)/(NO3(L)+30.)"),
    )
    wfps_wet: float = coef(
        0.80,
        "-",
        "water-filled pore space at or above which a day counts as wet",
        _at(_DENIT, 230, "Denit_Ceres", "if (wfps(L) >= 0.80) then", note=_GATE),
        calibrate=False,
    )
    ndays_wet_max: int = coef(
        7,
        "d",
        "largest count of consecutive wet days",
        _at(_DENIT, 231, "Denit_Ceres", "ndays_wet(L) = min(7, ndays_wet(L) + 1)"),
        static=True,
    )
    ratio2_base: float = coef(
        -330.0,
        "-",
        "N2:N2O ratio of the wet-day response at zero water-filled pore space",
        _at(_DENIT, 238, "Denit_Ceres", "ratio2(L) = -330. + 334 * wfps(L) + 18.4 * ndays_wet(L)"),
    )
    ratio2_wfps: float = coef(
        334.0,
        "-",
        "increase of the wet-day N2:N2O ratio per unit water-filled pore space",
        _at(_DENIT, 238, "Denit_Ceres", "ratio2(L) = -330. + 334 * wfps(L) + 18.4 * ndays_wet(L)"),
    )
    ratio2_day: float = coef(
        18.4,
        "d-1",
        "increase of the wet-day N2:N2O ratio per wet day",
        _at(_DENIT, 238, "Denit_Ceres", "ratio2(L) = -330. + 334 * wfps(L) + 18.4 * ndays_wet(L)"),
    )
    # ---------------------------------------------------------------- DayCent_diffusivity
    pct: float = coef(
        100.0,
        "%",
        "percent per fraction (pfc, the water content in percent of DUL)",
        _at(_DIFF, 122, "DayCent_diffusivity", "pfc = SW(L) / DUL(L) * 100.", note=_CONST),
        calibrate=False,
    )  # fmt: skip
    ms_half: float = coef(
        0.5,
        "-",
        "slope of the Millington-Shearer tortuosity exponent x ** (0.5 x + 1.16)",
        _at(_DIFF, 139, "DayCent_diffusivity", "TP3 = TP2 ** (0.5*TP2 + 1.16)", note="also :140, :142"),
    )
    ms_base: float = coef(
        1.16,
        "-",
        "intercept of the Millington-Shearer tortuosity exponent",
        _at(_DIFF, 139, "DayCent_diffusivity", "TP3 = TP2 ** (0.5*TP2 + 1.16)", note="also :140, :142"),
    )
    tp8_eps: float = coef(
        1e-6,
        "-",
        "offset of the denominator of the harmonic term TP8",
        _at(
            _DIFF,
            145,
            "DayCent_diffusivity",
            "&   (1.E-6 + (TP1 * TP3 * TP4) + TP5 - TP6) * 1.E7)",
            note=_CONST,
        ),
        calibrate=False,
    )
    tp8_scale: float = coef(
        1e7,
        "-",
        "scale of TP8 (multiplied at :145, divided at :147)",
        _at(
            _DIFF,
            145,
            "DayCent_diffusivity",
            "&   (1.E-6 + (TP1 * TP3 * TP4) + TP5 - TP6) * 1.E7)",
            note=_CONST,
        ),
        calibrate=False,
    )
    # ---------------------------------------------------------------- nox_pulse
    ppt_days: int = coef(
        15,
        "d",
        "length of the rain record of nox_pulse (PPTDAYS)",
        _at(_NOX, 63, "nox_pulse", "PPTDAYS = 15,       &", note=_CONST),
        static=True,
    )
    pl_days: int = coef(
        2,
        "d",
        "length of the low pulse (PLDAYS)",
        _at(_NOX, 64, "nox_pulse", "PLDAYS = 2,         &", note=_CONST),
        static=True,
    )
    pm_days: int = coef(
        6,
        "d",
        "length of the medium pulse (PMDAYS)",
        _at(_NOX, 65, "nox_pulse", "PMDAYS = 6,         &", note=_CONST),
        static=True,
    )
    ph_days: int = coef(
        13,
        "d",
        "length of the high pulse (PHDAYS)",
        _at(_NOX, 66, "nox_pulse", "PHDAYS = 13", note=_CONST),
        static=True,
    )
    pulse_dry_ppt: float = coef(
        1.0,
        "mm",
        "rain of the previous 14 days at or below which new rain starts a pulse",
        _at(_NOX, 119, "nox_pulse", "else if ((sumppt <= 1.0) .and. (rain > 0.1)) then", note=_GATE),
        calibrate=False,
    )
    pulse_rain_min: float = coef(
        0.1,
        "mm",
        "rain above which a dry soil starts a pulse",
        _at(_NOX, 119, "nox_pulse", "else if ((sumppt <= 1.0) .and. (rain > 0.1)) then", note=_GATE),
        calibrate=False,
    )
    pulse_low_max: float = coef(
        0.5,
        "mm",
        "rain below which the pulse is low",
        _at(_NOX, 121, "nox_pulse", "if (rain < 0.5) then", note=_GATE),
        calibrate=False,
    )
    pulse_mid_max: float = coef(
        1.5,
        "mm",
        "rain at or below which the pulse is medium",
        _at(_NOX, 128, "nox_pulse", "else if ((rain >= 0.5) .and. (rain <= 1.5)) then", note=_GATE),
        calibrate=False,
    )
    pl_amp: float = coef(
        2.8,
        "-",
        "low pulse multiplier 2.8 exp(-0.805 day)",
        _at(_NOX, 124, "nox_pulse", "pl(indx) = 2.8 * exp(-0.805 * (ii+1))"),
    )
    pl_decay: float = coef(
        0.805,
        "d-1",
        "decay of the low pulse",
        _at(_NOX, 124, "nox_pulse", "pl(indx) = 2.8 * exp(-0.805 * (ii+1))"),
    )
    pm_amp: float = coef(
        3.67,
        "-",
        "medium pulse multiplier 3.67 exp(-0.384 day)",
        _at(_NOX, 131, "nox_pulse", "pm(indx) = 3.67 * exp(-0.384 * (ii+1))"),
    )
    pm_decay: float = coef(
        0.384,
        "d-1",
        "decay of the medium pulse",
        _at(_NOX, 131, "nox_pulse", "pm(indx) = 3.67 * exp(-0.384 * (ii+1))"),
    )
    ph_amp: float = coef(
        4.615,
        "-",
        "high pulse multiplier 4.615 exp(-0.208 day)",
        _at(_NOX, 138, "nox_pulse", "ph(indx) = 4.615 * exp(-0.208 * (ii+1))"),
    )
    ph_decay: float = coef(
        0.208,
        "d-1",
        "decay of the high pulse",
        _at(_NOX, 138, "nox_pulse", "ph(indx) = 4.615 * exp(-0.208 * (ii+1))"),
    )
    # ---------------------------------------------------------------- NFLUX
    nflux_water_min: float = coef(
        0.001,
        "cm",
        "layer water plus drainage above which the saturated flow carries N",
        _at(_NFLUX, 89, "NFLUX", "IF ((SW(L) * DLAYR(L) + DRN(L)) .GT. 0.001) THEN", note=_GATE),
        calibrate=False,
    )
    nflux_out_min: float = coef(
        1e-6,
        "kg ha-1 d-1",
        "outflow above which the N flow out of a layer is limited to the available amount",
        _at(_NFLUX, 124, "NFLUX", "&      NDOWN(L) + NUP(L) .GT. 1.E-6) THEN", note=_GATE),
        calibrate=False,
    )
    # ---------------------------------------------------------------- SOILDYN porosity
    particle_density: float = coef(
        2.65,
        "g cm-3",
        "particle density of the porosity POROS = 1 - BD / 2.65 (SOIL_PARTICLE_DENSITY)",
        _at(_SOILDYN, 1379, "SOILDYN", "POROS(L)  = 1.0 - BD(L) / 2.65", note=_CONST),
        calibrate=False,
    )

    # ---------------------------------------------------------------- SEASINIT: FLOOD_CHEM, OXLAYER
    flood_algact0: float = coef(
        0.1,
        "-",
        "algal activity FLOOD_CHEM stores in OXLAYR % ALGACT at the season start",
        _at(_FLOOD, 127, "FLOOD_CHEM", "ALGACT  = 0.1"),
    )
    ox_oxlt_base: float = coef(
        0.5,
        "cm",
        "thickness of the oxidised surface layer OXLT = 0.5 - 0.1 OC(1) at OC(1) = 0",
        _at(_OXLAYER, 126, "OXLAYER", "OXLT  = 0.50 - 0.1*OC(1)"),
    )
    ox_oxlt_oc: float = coef(
        0.1,
        "cm %-1",
        "decrease of OXLT per percent organic carbon of the top layer",
        _at(_OXLAYER, 126, "OXLAYER", "OXLT  = 0.50 - 0.1*OC(1)"),
    )
    ox_oxlt_min: float = coef(
        0.001,
        "cm",
        "least thickness of the oxidised layer",
        _at(_OXLAYER, 127, "OXLAYER", "OXLT  = MAX(0.001,OXLT)", note=_GATE),
        calibrate=False,
    )
    ox_conv: float = coef(
        0.1,
        "kg ha-1 g-1 cm3 cm-1",
        "kg ha-1 per (g cm-3 cm mg kg-1): OXFAC = 1 / (BD1 OXLT 0.1) turns kg[N] ha-1 into mg kg-1",
        _at(_OXLAYER, 129, "OXLAYER", "OXFAC = 1.0/(BD1*OXLT*1.0E-01)", note=_CONST + "; also :150"),
        calibrate=False,
    )
    ox_oxni0: float = coef(
        0.05,
        "-",
        "nitrogen index of algal activity OXNI at the season start",
        _at(_OXLAYER, 134, "OXLAYER", "OXNI  = 0.05"),
    )
    ox_algact0: float = coef(
        0.1,
        "-",
        "algal activity of the oxidised layer at the season start",
        _at(_OXLAYER, 142, "OXLAYER", "ALGACT = 0.1"),
    )
    ox_fpi: float = coef(
        0.5,
        "-",
        "phosphorus index FPI, an upper limit of the activity index ELAG",
        _at(_OXLAYER, 121, "OXLAYER", "FPI = 0.50"),
    )
    # ---------------------------------------------------------------- RATE: algal activity, mode
    ox_lai_ext: float = coef(
        0.85,
        "-",
        "extinction coefficient of the radiation reaching the soil SURAD = SRAD (1 - MSALB) exp(-0.85 XHLAI)",
        _at(_OXLAYER, 185, "OXLAYER", "SURAD = SRAD*(1.0-MSALB)*EXP(-0.85*XHLAI)"),
    )
    ox_surad_scale: float = coef(
        10.0,
        "MJ m-2 d-1",
        "radiation scale of the light index OXALI = 1 - exp(-SURAD / 10)",
        _at(_OXLAYER, 186, "OXLAYER", "OXALI = 1.0 - EXP(-SURAD/10.0)", note="also :189 (ALI)"),
    )
    ox_sti_break: float = coef(
        30.0,
        "degC",
        "top-layer temperature from which the temperature index STI decreases",
        _at(_OXLAYER, 194, "OXLAYER", "IF (ST(1) .LT. 30.0)  THEN", note=_GATE + "; also :196-197"),
        calibrate=False,
    )
    ox_sti_base: float = coef(
        15.0,
        "degC",
        "top-layer temperature at which STI = 0 below the break",
        _at(_OXLAYER, 195, "OXLAYER", "STI = (ST(1)-15.0)*0.1"),
    )
    ox_sti_slope: float = coef(
        0.1,
        "degC-1",
        "increase of STI per degree below the break",
        _at(_OXLAYER, 195, "OXLAYER", "STI = (ST(1)-15.0)*0.1"),
    )
    ox_sti_decline: float = coef(
        0.05,
        "degC-1",
        "decrease of STI per degree above the break",
        _at(_OXLAYER, 197, "OXLAYER", "STI = 1.0-(ST(1)-30.0)*0.05"),
    )
    ox_algact_growth: float = coef(
        4.0,
        "-",
        "logistic growth factor of the algal activity ALGACT = ELAG (4 - ALGACT) ALGACT",
        _at(_OXLAYER, 208, "OXLAYER", "ALGACT = ELAG*(4.0-ALGACT)*ALGACT"),
    )
    ox_lai_shade: float = coef(
        1.5,
        "m2 m-2",
        "leaf area index above which the light index ALI limits ALGACT",
        _at(_OXLAYER, 209, "OXLAYER", "IF (XHLAI .GT. 1.5) THEN", note=_GATE),
        calibrate=False,
    )
    ox_algact_max: float = coef(
        1.0,
        "-",
        "largest algal activity",
        _at(_OXLAYER, 212, "OXLAYER", "ALGACT = AMIN1 (ALGACT,1.00)", note=_GATE),
        calibrate=False,
    )
    ox_algact_min: float = coef(
        0.05,
        "-",
        "least algal activity",
        _at(_OXLAYER, 213, "OXLAYER", "ALGACT = AMAX1 (ALGACT,0.05)"),
    )
    ox_ampes: float = coef(
        0.38,
        "h-1",
        "peak hourly share of the day's soil evaporation AMPES = 0.38 ES",
        _at(_OXLAYER, 217, "OXLAYER", "AMPES   = 0.38*ES"),
    )
    ox_algact_hourly: float = coef(
        0.2,
        "-",
        "algal activity from which the hourly calculation is used",
        _at(_OXLAYER, 220, "OXLAYER", "IF (ALGACT .GE. 0.2 .OR. YRDOY .LT. LFD10) THEN", note=_GATE),
        calibrate=False,
    )
    ox_daily_hour: int = coef(
        6,
        "h",
        "the one hour of the daily calculation (IST = IHR = 6)",
        _at(_OXLAYER, 226, "OXLAYER", "IST   = 6", note=_GATE + "; also :227"),
        static=True,
    )
    ox_hours: int = coef(
        12,
        "h",
        "hours of the hourly calculation (IST = 1, IHR = IHDAY = 12): the length of the masked hour scan",
        _at(_OXLAYER, 229, "OXLAYER", "IHDAY = 12", note=_GATE + "; also :230-231"),
        static=True,
    )
    ox_ak_base: float = coef(
        0.25,
        "h-1",
        "potential urea hydrolysis AK = 0.25 + 0.075 OC(1) of the oxidised layer at OC(1) = 0",
        _at(_OXLAYER, 236, "OXLAYER", "AK = 0.25+0.075*OC(1)"),
    )
    ox_ak_oc: float = coef(
        0.075,
        "h-1 %-1",
        "increase of AK per percent organic carbon",
        _at(_OXLAYER, 236, "OXLAYER", "AK = 0.25+0.075*OC(1)"),
    )
    ox_ak_min: float = coef(
        0.25,
        "h-1",
        "least AK",
        _at(_OXLAYER, 237, "OXLAYER", "AK = AMAX1 (AK,0.25)"),
    )
    ox_ak_max: float = coef(
        1.0,
        "h-1",
        "largest AK",
        _at(_OXLAYER, 238, "OXLAYER", "AK = AMIN1 (AK,1.00)", note=_GATE),
        calibrate=False,
    )
    # ---------------------------------------------------------------- RATE: the hours
    ox_hour_fold: int = coef(
        6,
        "h",
        "hour that folds the hour index K = 7 - I (I <= 6), I - 6 (I > 6); the hour of OXNI and the "
        "last hour of the morning terms",
        _at(_OXLAYER, 242, "OXLAYER", "IF (I .GT. 6) THEN", note=_GATE + "; also :243, 254, 261, 306, 330"),
        static=True,
    )
    ox_hour_mirror: int = coef(
        7,
        "h",
        "K = 7 - I for the morning hours",
        _at(_OXLAYER, 241, "OXLAYER", "K      = 7 - I", note=_GATE),
        static=True,
    )
    ox_htm_a0: float = coef(
        0.931,
        "-",
        "hourly surface temperature factor HTMFAC = 0.931 + 0.114 K - 0.0703 K^2 + 0.0053 K^3",
        _at(_OXLAYER, 245, "OXLAYER", "HTMFAC = 0.931+0.114*K-0.0703*K**2+0.0053*K**3"),
    )
    ox_htm_a1: float = coef(
        0.114,
        "h-1",
        "linear term of HTMFAC",
        _at(_OXLAYER, 245, "OXLAYER", "HTMFAC = 0.931+0.114*K-0.0703*K**2+0.0053*K**3"),
    )
    ox_htm_a2: float = coef(
        0.0703,
        "h-2",
        "quadratic term of HTMFAC (subtracted)",
        _at(_OXLAYER, 245, "OXLAYER", "HTMFAC = 0.931+0.114*K-0.0703*K**2+0.0053*K**3"),
    )
    ox_htm_a3: float = coef(
        0.0053,
        "h-3",
        "cubic term of HTMFAC",
        _at(_OXLAYER, 245, "OXLAYER", "HTMFAC = 0.931+0.114*K-0.0703*K**2+0.0053*K**3"),
    )
    ox_stemp_tmax_off: float = coef(
        2.0,
        "degC",
        "excess of the soil surface maximum over TMAX: STEMP = TMIN + HTMFAC (TMAX + 2 - TMIN)",
        _at(_OXLAYER, 248, "OXLAYER", "STEMP  = TMIN + HTMFAC*(TMAX+2.0-TMIN)"),
    )
    ox_hes_last: int = coef(
        9,
        "h",
        "last hour that keeps the previous hour's evaporation (hours 7-9)",
        _at(_OXLAYER, 254, "OXLAYER", "IF (I .LE. 6 .OR. I .GT. 9) THEN", note=_GATE),
        static=True,
    )
    ox_hes_pi: float = coef(
        3.141593,
        "rad",
        "pi of the hourly evaporation HES = AMPES sin(pi I / 12) + 0.08",
        _at(_OXLAYER, 255, "OXLAYER", "HES = AMPES*SIN(3.141593*FLOAT(I)/12.0)+0.08", note=_CONST),
        calibrate=False,
    )
    ox_hes_period: float = coef(
        12.0,
        "h",
        "half period of the hourly evaporation sine",
        _at(_OXLAYER, 255, "OXLAYER", "HES = AMPES*SIN(3.141593*FLOAT(I)/12.0)+0.08", note=_CONST),
        calibrate=False,
    )
    ox_hes_base: float = coef(
        0.08,
        "mm h-1",
        "hourly evaporation added to the sine",
        _at(_OXLAYER, 255, "OXLAYER", "HES = AMPES*SIN(3.141593*FLOAT(I)/12.0)+0.08"),
    )
    ox_hours_per_day: float = coef(
        24.0,
        "h d-1",
        "hours in the day (the hourly evaporation at least ES / 24)",
        _at(_OXLAYER, 258, "OXLAYER", "HES = AMAX1 (ES/24.0,ABS(HES))", note=_CONST),
        calibrate=False,
    )
    ox_oxni_scale: float = coef(
        10.0,
        "mg kg-1",
        "concentration scale of the nitrogen index OXNI = (OXH4C + OXN3C) / 10 + 0.1",
        _at(_OXLAYER, 262, "OXLAYER", "OXNI = (OXH4C+OXN3C)/10.0+0.10"),
    )
    ox_oxni_base: float = coef(
        0.1,
        "-",
        "nitrogen index without mineral nitrogen in the oxidised layer",
        _at(_OXLAYER, 262, "OXLAYER", "OXNI = (OXH4C+OXN3C)/10.0+0.10"),
    )
    ox_phshift_base: float = coef(
        0.75,
        "-",
        "pH shift of the oxidised layer PHSHIFT = 0.75 + 2 ALGACT at ALGACT = 0",
        _at(_OXLAYER, 267, "OXLAYER", "PHSHIFT = 0.75 + 2.0*ALGACT"),
    )
    ox_phshift_algact: float = coef(
        2.0,
        "-",
        "increase of PHSHIFT per unit algal activity",
        _at(_OXLAYER, 267, "OXLAYER", "PHSHIFT = 0.75 + 2.0*ALGACT"),
    )
    ox_fertype_a_max: int = coef(
        3,
        "-",
        "fertiliser types 0..3 of the nitrate-limited pH shift",
        _at(_OXLAYER, 270, "OXLAYER", "CASE (0:3,8,11:50)", note=_GATE),
        static=True,
    )
    ox_fertype_b: int = coef(
        8,
        "-",
        "fertiliser type 8 of the nitrate-limited pH shift",
        _at(_OXLAYER, 270, "OXLAYER", "CASE (0:3,8,11:50)", note=_GATE),
        static=True,
    )
    ox_fertype_c_min: int = coef(
        11,
        "-",
        "first fertiliser type of the range 11..50 of the nitrate-limited pH shift",
        _at(_OXLAYER, 270, "OXLAYER", "CASE (0:3,8,11:50)", note=_GATE),
        static=True,
    )
    ox_fertype_c_max: int = coef(
        50,
        "-",
        "last fertiliser type of the range 11..50 of the nitrate-limited pH shift",
        _at(_OXLAYER, 270, "OXLAYER", "CASE (0:3,8,11:50)", note=_GATE),
        static=True,
    )
    ox_phshift_low: float = coef(
        0.6,
        "-",
        "pH shift of those fertiliser types where OXH4C <= OXN3C",
        _at(_OXLAYER, 272, "OXLAYER", "PHSHIFT = 0.6"),
    )
    ox_tempfu_slope: float = coef(
        0.04,
        "degC-1",
        "urea hydrolysis temperature factor TEMPFU = 0.04 STEMP - 0.2",
        _at(_OXLAYER, 280, "OXLAYER", "TEMPFU  = 0.04*STEMP - 0.2"),
    )
    ox_tempfu_base: float = coef(
        0.2,
        "-",
        "TEMPFU at 0 degC (subtracted)",
        _at(_OXLAYER, 280, "OXLAYER", "TEMPFU  = 0.04*STEMP - 0.2"),
    )
    ox_ll_frac: float = coef(
        0.5,
        "-",
        "fraction of LL(1) of the air-dry point of the moisture factor MF = (SW - 0.5 LL) / (DUL - 0.5 LL)",
        _at(_OXLAYER, 283, "OXLAYER", "XL      = DUL(1) - LL(1)*0.5", note="also :284"),
    )
    ox_swf_base: float = coef(
        0.2,
        "-",
        "water factor SWF = MF + 0.2 of the urea hydrolysis",
        _at(_OXLAYER, 287, "OXLAYER", "SWF     = MF + 0.20"),
    )
    ox_ualgct: float = coef(
        0.25,
        "h-1",
        "urea hydrolysis per unit algal activity UALGCT = 0.25 ALGACT",
        _at(_OXLAYER, 293, "OXLAYER", "UALGCT  = 0.25*ALGACT"),
    )
    ox_ph_pi: float = coef(
        3.1412,
        "rad",
        "pi of the hourly pH OXPH1 = PH(1) + PHSHIFT sin(3.1412 I / 12), as the reference writes it",
        _at(_OXLAYER, 307, "OXLAYER", "OXPH1 = PH(1)+PHSHIFT*SIN(3.1412*FLOAT(I)/12.0)", note=_CONST),
        calibrate=False,
    )
    ox_ph_period: float = coef(
        12.0,
        "h",
        "half period of the hourly pH sine",
        _at(_OXLAYER, 307, "OXLAYER", "OXPH1 = PH(1)+PHSHIFT*SIN(3.1412*FLOAT(I)/12.0)", note=_CONST),
        calibrate=False,
    )
    ox_mf_wet: float = coef(
        1.5,
        "-",
        "moisture factor above which the hourly pH is at least 7.2",
        _at(_OXLAYER, 311, "OXLAYER", "IF (MF .GT. 1.5 .AND. OXPH1 .LT. 7.2) THEN", note=_GATE),
        calibrate=False,
    )
    ox_ph_wet: float = coef(
        7.2,
        "-",
        "least hourly pH of a wet oxidised layer",
        _at(_OXLAYER, 312, "OXLAYER", "OXPH1 = 7.2"),
    )
    ox_uhydr_min: float = coef(
        0.001,
        "kg ha-1 h-1",
        "hydrolysed urea above which it raises the pH of the oxidised layer",
        _at(_OXLAYER, 314, "OXLAYER", "IF (OXUHYDR .GT. 0.001) THEN", note=_GATE),
        calibrate=False,
    )
    ox_g_per_mg: float = coef(
        0.001,
        "g mg-1",
        "grams per milligram (mg l-1 to molar)",
        _at(_OXLAYER, 316, "OXLAYER", "OXUHYDM = OXUHYDC*0.001/14.0", note=_CONST + "; also :347"),
        calibrate=False,
    )
    ox_n_molar: float = coef(
        14.0,
        "g",
        "molar mass of nitrogen, g[N] mol-1 (no mol in the unit grammar)",
        _at(_OXLAYER, 316, "OXLAYER", "OXUHYDM = OXUHYDC*0.001/14.0", note=_CONST + "; also :347"),
        calibrate=False,
    )
    ox_phuhy_max: float = coef(
        10.0,
        "-",
        "largest pH of the hydrolysed urea PHOXUHY = min(10, -log10(OXUHYDM))",
        _at(_OXLAYER, 317, "OXLAYER", "PHOXUHY = AMIN1 (10.0,-LOG10(OXUHYDM))"),
    )
    ox_phuhy_ref: float = coef(
        10.0,
        "-",
        "pH of the urea term OXPH = OXPH1 + OXALI (10 - PHOXUHY) / 10",
        _at(_OXLAYER, 318, "OXLAYER", "OXPH    = OXPH1 + OXALI*(10.0-PHOXUHY)/10.0"),
    )
    ox_phuhy_scale: float = coef(
        10.0,
        "-",
        "divisor of the urea term of OXPH",
        _at(_OXLAYER, 318, "OXLAYER", "OXPH    = OXPH1 + OXALI*(10.0-PHOXUHY)/10.0"),
    )
    ox_ph_max: float = coef(
        9.0,
        "-",
        "largest pH of the oxidised layer",
        _at(_OXLAYER, 320, "OXLAYER", "OXPH = AMIN1 (OXPH,9.0)"),
    )
    ox_kelvin: float = coef(
        273.15,
        "K",
        "degC to K",
        _at(_OXLAYER, 324, "OXLAYER", "TK     = STEMP + 273.15", note=_CONST),
        calibrate=False,
    )
    ox_pka_base: float = coef(
        0.09018,
        "-",
        "ammonium dissociation pKa = 0.09018 + 2729.92 / TK of the ammonia fraction",
        _at(_OXLAYER, 331, "OXLAYER", "OXH3C = OXH4C/(1.0+10.0**(0.09018+2729.92/TK-OXPH))"),
    )
    ox_pka_temp: float = coef(
        2729.92,
        "K",
        "temperature term of the ammonium pKa",
        _at(_OXLAYER, 331, "OXLAYER", "OXH3C = OXH4C/(1.0+10.0**(0.09018+2729.92/TK-OXPH))"),
    )
    ox_pow_base: float = coef(
        10.0,
        "-",
        "base of the pH powers",
        _at(_OXLAYER, 331, "OXLAYER", "OXH3C = OXH4C/(1.0+10.0**(0.09018+2729.92/TK-OXPH))", note=_CONST),
        calibrate=False,
    )
    ox_nh3c_min: float = coef(
        1e-05,
        "mg kg-1",
        "ammonia concentration at or below which it is set to 0",
        _at(_OXLAYER, 335, "OXLAYER", "IF (OXH3C .LE. 0.00001 .AND. OXH3C .GT. 0.0) THEN", note=_GATE),
        calibrate=False,
    )
    ox_wind_hes: float = coef(
        7.15,
        "-",
        "wind index per hourly evaporation WIND = 7.15 HES",
        _at(_OXLAYER, 344, "OXLAYER", "WIND    = 7.15*HES"),
    )
    ox_hk_a: float = coef(
        158.559,
        "-",
        "ln of Henry's constant of ammonia ALOGHK = 158.559 - 8621.06 / TK - 25.6767 ln TK + 0.035388 TK",
        _at(_OXLAYER, 345, "OXLAYER", "ALOGHK  = 158.559-8621.06/TK-25.6767*ALOG(TK)+0.035388*TK"),
    )
    ox_hk_b: float = coef(
        8621.06,
        "K",
        "temperature term of ALOGHK (subtracted)",
        _at(_OXLAYER, 345, "OXLAYER", "ALOGHK  = 158.559-8621.06/TK-25.6767*ALOG(TK)+0.035388*TK"),
    )
    ox_hk_c: float = coef(
        25.6767,
        "-",
        "ln TK term of ALOGHK (subtracted)",
        _at(_OXLAYER, 345, "OXLAYER", "ALOGHK  = 158.559-8621.06/TK-25.6767*ALOG(TK)+0.035388*TK"),
    )
    ox_hk_d: float = coef(
        0.035388,
        "K-1",
        "linear TK term of ALOGHK",
        _at(_OXLAYER, 345, "OXLAYER", "ALOGHK  = 158.559-8621.06/TK-25.6767*ALOG(TK)+0.035388*TK"),
    )
    ox_nh3p_scale: float = coef(
        10.0,
        "-",
        "ammonia partial pressure OXH3P = 10 OXH3M / HK",
        _at(_OXLAYER, 348, "OXLAYER", "OXH3P   = 10.0*OXH3M/HK"),
    )
    ox_aml_p: float = coef(
        0.0012,
        "kg ha-1 h-1",
        "hourly ammonia loss per unit partial pressure AMLOS1 = 0.0012 OXH3P + 0.0014 WIND + "
        "0.00086 OXH3P^2 WIND",
        _at(_OXLAYER, 350, "OXLAYER", "AMLOS1  = 0.0012*OXH3P+0.0014*WIND+0.00086*OXH3P**2*WIND"),
    )
    ox_aml_w: float = coef(
        0.0014,
        "kg ha-1 h-1",
        "hourly ammonia loss per unit wind index",
        _at(_OXLAYER, 350, "OXLAYER", "AMLOS1  = 0.0012*OXH3P+0.0014*WIND+0.00086*OXH3P**2*WIND"),
    )
    ox_aml_pw: float = coef(
        0.00086,
        "kg ha-1 h-1",
        "hourly ammonia loss per squared partial pressure and wind index",
        _at(_OXLAYER, 350, "OXLAYER", "AMLOS1  = 0.0012*OXH3P+0.0014*WIND+0.00086*OXH3P**2*WIND"),
    )
    ox_nit_activation: float = coef(
        6572.0,
        "K",
        "activation temperature of the oxidised layer's nitrification TFACTOR = exp(-6572 / TK + 21.4)",
        _at(_OXLAYER, 369, "OXLAYER", "TFACTOR = EXP(-6572 / TK + 21.4)"),
    )
    ox_nit_log_rate: float = coef(
        21.4,
        "-",
        "ln of the nitrification rate at infinite temperature",
        _at(_OXLAYER, 369, "OXLAYER", "TFACTOR = EXP(-6572 / TK + 21.4)"),
    )
    ox_wf2_wet_slope: float = coef(
        2.5,
        "-",
        "decrease of the nitrification water factor WF2 per unit SW / SAT above DUL",
        _at(_OXLAYER, 373, "OXLAYER", "WF2 = -2.5 * WFP + 2.55"),
    )
    ox_wf2_wet_base: float = coef(
        2.55,
        "-",
        "WF2 above DUL at SW / SAT = 0",
        _at(_OXLAYER, 373, "OXLAYER", "WF2 = -2.5 * WFP + 2.55"),
    )
    ox_wf2_dry_break: float = coef(
        0.4,
        "-",
        "SW / SAT above which WF2 = 1 below DUL",
        _at(_OXLAYER, 375, "OXLAYER", "IF (WFP .GT. 0.4) THEN", note=_GATE),
        calibrate=False,
    )
    ox_wf2_dry_slope: float = coef(
        3.15,
        "-",
        "increase of WF2 per unit SW / SAT below the break",
        _at(_OXLAYER, 378, "OXLAYER", "WF2 = 3.15 * WFP - 0.1"),
    )
    ox_wf2_dry_base: float = coef(
        0.1,
        "-",
        "WF2 at SW / SAT = 0 below DUL (subtracted)",
        _at(_OXLAYER, 378, "OXLAYER", "WF2 = 3.15 * WFP - 0.1"),
    )
    ox_phfact_slope: float = coef(
        0.3,
        "-",
        "nitrification pH factor PHFACT = 0.3 OXPH - 1.8",
        _at(_OXLAYER, 383, "OXLAYER", "PHFACT  = 0.3*OXPH - 1.8"),
    )
    ox_phfact_base: float = coef(
        1.8,
        "-",
        "PHFACT at pH 0 (subtracted)",
        _at(_OXLAYER, 383, "OXLAYER", "PHFACT  = 0.3*OXPH - 1.8"),
    )
    ox_rntrfi_div: float = coef(
        13.0,
        "-",
        "divisor of the hourly nitrification fraction RNTRFI = TFACTOR WF2 PHFACT / 13",
        _at(_OXLAYER, 386, "OXLAYER", "RNTRFI  = TFACTOR*WF2*PHFACT/13.0"),
    )
    ox_rntrfi_max: float = coef(
        0.9,
        "-",
        "largest hourly nitrification fraction",
        _at(_OXLAYER, 387, "OXLAYER", "RNTRFI  = AMIN1 (RNTRFI,0.90)"),
    )
    ox_hoxrnt_tiny: float = coef(
        1e-05,
        "kg ha-1 h-1",
        "hourly nitrification below which (in magnitude) it is set to 0",
        _at(_OXLAYER, 395, "OXLAYER", "IF (HOXRNT .GT. -0.00001 .AND. HOXRNT .LT. 0.00001) THEN", note=_GATE),
        calibrate=False,
    )
    # ---------------------------------------------------------------- SOILDYN: KG2PPM, OC(1)
    kg2ppm_num: float = coef(
        10.0,
        "mg kg-1 ha kg-1 g cm-2",
        "kg ha-1 to mg kg-1 per unit BD DLAYR of a layer: KG2PPM = 10 / (BD DLAYR) at the season start",
        _at(_SOILDYN, 997, "SOILDYN", "KG2PPM(L) = 10.0 / (BD(L) * DLAYR(L))", note=_CONST + "; also :1368"),
        calibrate=False,
    )
    oc_conv: float = coef(
        1e-05,
        "-",
        "kg[C] ha-1 per (g cm-3 cm) to a mass fraction: OC = SomLitC 1e-5 / (BD DLAYR) 100",
        _at(_SOILDYN, 1202, "SOILDYN", "OC(L) = SomLitC(L) * 1.E-5 / (BD(L) * DLAYR(L)) * 100.", note=_CONST),
        calibrate=False,
    )
    oc_percent: float = coef(
        100.0,
        "%",
        "percent per unit mass fraction",
        _at(_SOILDYN, 1202, "SOILDYN", "OC(L) = SomLitC(L) * 1.E-5 / (BD(L) * DLAYR(L)) * 100.", note=_CONST),
        calibrate=False,
    )
    # ---------------------------------------------------------------- EQUIL2 without flood water
    eq_conv: float = coef(
        0.1,
        "kg ha-1 g-1 cm3 cm-1",
        "kg ha-1 per (g cm-3 cm mg kg-1) of the top layer FAC1 = 1 / (BD1 0.1 DLAYR1)",
        _at(_EQUIL2, 37, "EQUIL2", "FAC1  = 1.0 / (BD1 * 1.E-01 * DLAYR1)", note=_CONST + "; also :46"),
        calibrate=False,
    )
    eq_ox_conv: float = coef(
        0.1,
        "kg ha-1 g-1 cm3 cm-1",
        "the same for the oxidised layer OXFAC = 1 / (BD1 OXLT 0.1)",
        _at(_EQUIL2, 38, "EQUIL2", "OXFAC = 1.0 / (BD1 * OXLT * 1.0E-01)", note=_CONST),
        calibrate=False,
    )
    eq_fis_urea: float = coef(
        0.9,
        "-",
        "solution share FIS of the urea",
        _at(_EQUIL2, 63, "EQUIL2", "FIS   = 0.9"),
    )
    eq_aqdc_urea: float = coef(
        1.8,
        "cm2 s-1",
        "aqueous diffusion coefficient AQDC of the urea, in 1e-5 cm2 s-1",
        _at(_EQUIL2, 65, "EQUIL2", "AQDC  = 1.8"),
    )
    eq_fis_no3: float = coef(
        0.9,
        "-",
        "solution share FIS of the nitrate",
        _at(_EQUIL2, 74, "EQUIL2", "FIS   = 0.9"),
    )
    eq_aqdc_no3: float = coef(
        1.8,
        "cm2 s-1",
        "aqueous diffusion coefficient of the nitrate, in 1e-5 cm2 s-1",
        _at(_EQUIL2, 75, "EQUIL2", "AQDC  = 1.8"),
    )
    eq_fis_nh4: float = coef(
        1.0,
        "-",
        "solution share FIS of the ammonium",
        _at(_EQUIL2, 83, "EQUIL2", "FIS   = 1.0"),
    )
    eq_aqdc_nh4: float = coef(
        0.8,
        "cm2 s-1",
        "aqueous diffusion coefficient of the ammonium, in 1e-5 cm2 s-1",
        _at(_EQUIL2, 84, "EQUIL2", "AQDC  = 0.8"),
    )
    eq_litre: float = coef(
        100000.0,
        "cm2",
        "litres of water per (cm of layer, unit water content) on a hectare: VOLSW = DLAYR1 SW1 1e5",
        _at(_EQUIL2, 89, "EQUIL2", "VOLSW = DLAYR1 * SW1 * 1.E5", note=_CONST + "; also :90"),
        calibrate=False,
    )
    eq_ox_tiny: float = coef(
        1e-10,
        "kg ha-1",
        "oxidised-layer amount below which it is set to 0",
        _at(_EQUIL2, 123, "EQUIL2", "IF (OXSPEC .LT. 1.E-10) THEN", note=_GATE),
        calibrate=False,
    )
    eq_mg_per_kg: float = coef(
        1000000.0,
        "mg kg-1",
        "milligrams per kilogram (kg ha-1 per litre to mg l-1)",
        _at(_EQUIL2, 138, "EQUIL2", "OXSC  = OXSPP/VOLOX*1.E6", note=_CONST),
        calibrate=False,
    )
    eq_kg_per_mg: float = coef(
        1e-06,
        "kg mg-1",
        "kilograms per milligram (mg l-1 times litres to kg ha-1)",
        _at(_EQUIL2, 171, "EQUIL2", "OXSPP = OXSC*VOLOX*1.E-6", note=_CONST + "; also :173"),
        calibrate=False,
    )
    eq_ox_small: float = coef(
        1e-06,
        "kg ha-1",
        "oxidised-layer amount below which its solution amount OXSPP is 0",
        _at(_EQUIL2, 143, "EQUIL2", "IF (OXSPEC .LT. 1.E-6) THEN", note=_GATE),
        calibrate=False,
    )
    eq_sspp_small: float = coef(
        1e-06,
        "kg ha-1",
        "solution amount below which it is set to 0",
        _at(_EQUIL2, 164, "EQUIL2", "IF (SSPP .LT. 1.E-6) THEN", note=_GATE + "; also :174, 188"),
        calibrate=False,
    )
    eq_half: float = coef(
        0.5,
        "-",
        "half thicknesses of the diffusion distance DELX = DLAYR1 / 2 - OXLT / 2",
        _at(_EQUIL2, 226, "EQUIL2", "DELX = DLAYR1 * 0.5 - OXLT * 0.5", note=_CONST),
        calibrate=False,
    )
    eq_diff_unit: float = coef(
        1e-05,
        "-",
        "unit of AQDC: DE = AQDC 1e-5 sqrt(SW1) SW1 / BPS (cm2 s-1)",
        _at(_EQUIL2, 233, "EQUIL2", "DE = AQDC * 1.E-5 * SQRT(SW1) * SW1 / BPS", note=_CONST),
        calibrate=False,
    )
    eq_diff_tiny: float = coef(
        1e-10,
        "-",
        "gradient and diffusivity below which (in magnitude) no diffusion is computed",
        _at(_EQUIL2, 240, "EQUIL2", "IF (ABS(DELC) > 1.E-10 .AND. ABS(DE) > 1.E-10) THEN", note=_GATE),
        calibrate=False,
    )
    eq_diff_conv: float = coef(
        360.0,
        "-",
        "s h-1 times mg to kg over (litre to cm3 times cm2 to ha) of the diffusion flux",
        _at(_EQUIL2, 241, "EQUIL2", "DIFFN = DELC/DELX*DE*360.0*24.0/FLOAT(IHDAY)", note=_CONST),
        calibrate=False,
    )
    eq_hours_per_day: float = coef(
        24.0,
        "h d-1",
        "hours in the day of the diffusion flux",
        _at(_EQUIL2, 241, "EQUIL2", "DIFFN = DELC/DELX*DE*360.0*24.0/FLOAT(IHDAY)", note=_CONST),
        calibrate=False,
    )
    eq_dir_tiny: float = coef(
        1e-10,
        "kg ha-1",
        "flux below which it goes from the oxidised layer into the soil",
        _at(_EQUIL2, 246, "EQUIL2", "IF (DIFFN .LT. 1.E-10) THEN", note=_GATE),
        calibrate=False,
    )
    eq_ox_left: float = coef(
        1e-06,
        "kg ha-1",
        "oxidised-layer amount left below which the flux empties it to OXMIN",
        _at(_EQUIL2, 250, "EQUIL2", "IF ((DIFFN + OXSPEC - OXMIN) .LT. 1.E-6) THEN", note=_GATE),
        calibrate=False,
    )
    eq_min_tiny: float = coef(
        1e-10,
        "kg ha-1",
        "deficit below the least amount from which an amount is reset to it",
        _at(_EQUIL2, 267, "EQUIL2", "IF ((SMIN-SSPEC) .GT. 1.E-10) THEN", note=_GATE + "; also :292"),
        calibrate=False,
    )
    # ---------------------------------------------------------------- AMTHERM
    am_effc_max: float = coef(
        4.0,
        "-",
        "largest effective CEC term EFFC = min(4, 0.225 SURCEC^0.65)",
        _at(_EQUIL2, 326, "AMTHERM", "EFFC = AMIN1 (4.0,0.225*SURCEC**0.65)"),
    )
    am_effc_a: float = coef(
        0.225,
        "-",
        "factor of the effective CEC term",
        _at(_EQUIL2, 326, "AMTHERM", "EFFC = AMIN1 (4.0,0.225*SURCEC**0.65)"),
    )
    am_effc_b: float = coef(
        0.65,
        "-",
        "exponent of the effective CEC term",
        _at(_EQUIL2, 326, "AMTHERM", "EFFC = AMIN1 (4.0,0.225*SURCEC**0.65)"),
    )
    am_b0: float = coef(
        4.1,
        "-",
        "isotherm exponent B = 4.1 - EFFC of ln[SOLN] = ln(A) + B ln[SOIL]",
        _at(_EQUIL2, 327, "AMTHERM", "B    = 4.1 - EFFC"),
    )
    am_b_min: float = coef(
        0.001,
        "-",
        "least isotherm exponent",
        _at(_EQUIL2, 331, "AMTHERM", "B    = AMAX1 (B,0.001)"),
    )
    am_bp1_max: float = coef(
        30.0,
        "-",
        "largest buffer power BP1 = 30 (1 - exp(-0.065 SURCEC))",
        _at(_EQUIL2, 336, "AMTHERM", "BP1 = 30.0*(1.0-EXP(-0.065*SURCEC))"),
    )
    am_bp1_rate: float = coef(
        0.065,
        "-",
        "CEC rate of the buffer power, per cmol kg-1",
        _at(_EQUIL2, 336, "AMTHERM", "BP1 = 30.0*(1.0-EXP(-0.065*SURCEC))"),
    )
    am_n_molar: float = coef(
        14.0,
        "g",
        "molar mass of nitrogen, g[N] mol-1, of the soil concentration C = (SPPM - SMINC) / 14 PBD",
        _at(_EQUIL2, 337, "AMTHERM", "C   = (SPPM-SMINC)/14.0*PBD", note=_CONST),
        calibrate=False,
    )
    am_c_low: float = coef(
        -0.1,
        "-",
        "soil concentration above which (and below 1e-6) it is set to 0",
        _at(_EQUIL2, 338, "AMTHERM", "IF (C .GT. -0.1 .AND. C .LT. 1.E-6) THEN", note=_GATE),
        calibrate=False,
    )
    am_c_tiny: float = coef(
        1e-06,
        "-",
        "soil concentration below which (in magnitude) there is no solution",
        _at(
            _EQUIL2,
            338,
            "AMTHERM",
            "IF (C .GT. -0.1 .AND. C .LT. 1.E-6) THEN",
            note=_GATE + "; also :342, 346",
        ),
        calibrate=False,
    )
    am_c_small: float = coef(
        1e-05,
        "-",
        "soil concentration below which (and above 1e-6) it is set to 0",
        _at(_EQUIL2, 342, "AMTHERM", "IF (C .LT. 0.00001 .AND. C. GT. 1.E-6) THEN", note=_GATE),
        calibrate=False,
    )
    am_ln_a: float = coef(
        1.83,
        "-",
        "ln(1/A) of the isotherm ln[SOLN] = B ln[SOIL] - 1.83",
        _at(_EQUIL2, 355, "AMTHERM", "A      = 1.83"),
    )
    am_soilc_molar: float = coef(
        14.0,
        "g",
        "molar mass of nitrogen of the solution concentration SOILC = 14 SOLN",
        _at(_EQUIL2, 361, "AMTHERM", "SOILC  = SOLN*14.0", note=_CONST),
        calibrate=False,
    )


#: the DSSAT-CSM v4.8.6.0 values of :class:`SoilNiCoefficients`
SOILNI_COEFFICIENTS = SoilNiCoefficients()
