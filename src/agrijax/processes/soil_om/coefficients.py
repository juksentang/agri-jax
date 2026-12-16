"""The numbers DSSAT-CSM v4.8.6.0 ``SoilOrg`` (the CERES-Godwin soil organic matter) and the routines it
calls hard-code (``Soil/CERES_OrganicMatter``, ``Soil/SoilUtilities``).

Each field names its unit, meaning, the source line and the statement it comes from. The process
coefficients (decomposition rates, the water, temperature, pH and C:N factors, the humus share of the
decomposed litter, the immobilisation threshold) are calibratable; unit conversions, thresholds that
gate a branch and the carbon fractions of the conversions are leaves kept out of the calibration
vector.

Source: DSSAT-CSM v4.8.6.0 Soil/CERES_OrganicMatter/SoilOrg.for, SoilOrg_init.for, NCHECK_organic.for;
Soil/SoilUtilities/IPSOIL.for, SOILDYN.for (BSD-3, Copyright 1998-2026 DSSAT Foundation, University of
Florida, International Fertilizer Development Center). Godwin and Jones (1991) and Godwin and Singh
(1998) CERES nitrogen, as cited in the reference's comments.
"""

from __future__ import annotations

from typing import Any

from agrijax.core.coefficients import Coefficients, Provenance, coef

__all__ = ["SOILORG_COEFFICIENTS", "SoilOrgCoefficients"]

_REF = "dssat-4.8.6.0"
_ORG = "Soil/CERES_OrganicMatter/SoilOrg.for"
_INIT = "Soil/CERES_OrganicMatter/SoilOrg_init.for"
_NCHECK = "Soil/CERES_OrganicMatter/NCHECK_organic.for"
_IPSOIL = "Soil/SoilUtilities/IPSOIL.for"
_SOILDYN = "Soil/SoilUtilities/SOILDYN.for"
_CONST = "constant of the reference arithmetic, not calibrated"
_GATE = "threshold of a branch of the reference, not calibrated"


def _at(file: str, line: int, routine: str, statement: str, **kw: Any) -> Provenance:
    return Provenance.at(_REF, f"{file}:{line}", routine=routine, statement=statement, **kw)


class SoilOrgCoefficients(Coefficients):
    """``SoilOrg_init``, ``SoilOrg`` SEASINIT, RATE (litter and humus decomposition, mineralisation
    and immobilisation) and INTEGR, ``NCHECK_organic`` and the season-start ``TotOrgN`` and ``KG2PPM`` of
    ``SOILDYN``."""

    # ---------------------------------------------------------------- carbon fractions
    fom_c_frac: float = coef(
        0.4,
        "-",
        "carbon fraction of the fresh organic matter (litter): LITC = 0.4 FOM",
        _at(_ORG, 150, "SoilOrg", "REAL, PARAMETER :: FOMCFrac = 0.4", note=_CONST),
        calibrate=False,
    )
    humus_c_frac: float = coef(
        0.526,
        "-",
        "carbon fraction of the humus (1 / 1.9 kg[OM] per kg[C], Adams 1973): SomLit = SSOMC / 0.526 + FOM",
        _at(_ORG, 151, "SoilOrg", "REAL, PARAMETER :: HumusCFrac = 0.526", note=_CONST),
        calibrate=False,
    )
    # ---------------------------------------------------------------- decomposition rates
    rdcho: float = coef(
        0.2,
        "d-1",
        "potential decomposition rate of the carbohydrate pool of the litter",
        _at(_ORG, 216, "SoilOrg", "RDCHO = 0.2000", note="IPSOIL gives the same on a residue day, :110"),
    )
    rdcel: float = coef(
        0.05,
        "d-1",
        "potential decomposition rate of the cellulose pool of the litter",
        _at(_ORG, 217, "SoilOrg", "RDCEL = 0.0500", note="IPSOIL gives the same on a residue day, :111"),
    )
    rdlig: float = coef(
        0.0095,
        "d-1",
        "potential decomposition rate of the lignin pool of the litter",
        _at(_ORG, 218, "SoilOrg", "RDLIG = 0.0095"),
    )
    dminr: float = coef(
        8.3e-5,
        "d-1",
        "potential decomposition rate of the humus (stable organic matter)",
        _at(_IPSOIL, 108, "IPSOIL", "ADMINR = 8.3E-05", note="returned to SoilOrg SEASINIT, SoilOrg.for:244"),
    )
    # ---------------------------------------------------------------- SEASINIT: SWEF
    swef_max: float = coef(
        0.9,
        "-",
        "air-dry fraction of LL of the top layer SWEF = 0.9 - 0.00038 (DLAYR(1) - 30)^2 at 30 cm",
        _at(_ORG, 261, "SoilOrg", "SWEF = 0.9-0.00038*(DLAYR(1)-30.)**2"),
    )
    swef_curv: float = coef(
        0.00038,
        "cm-2",
        "curvature of SWEF in the top-layer thickness",
        _at(_ORG, 261, "SoilOrg", "SWEF = 0.9-0.00038*(DLAYR(1)-30.)**2"),
    )
    swef_dlayr_ref: float = coef(
        30.0,
        "cm",
        "top-layer thickness at which SWEF is largest",
        _at(_ORG, 261, "SoilOrg", "SWEF = 0.9-0.00038*(DLAYR(1)-30.)**2"),
        calibrate=False,
    )
    # ---------------------------------------------------------------- RATE: environment factors
    wfsom_wet_slope: float = coef(
        0.5,
        "-",
        "reduction of the soil water factor per unit excess water above DUL (fraction of SAT - DUL)",
        _at(_ORG, 512, "SoilOrg", "WFSOM = 1.0 - 0.5 * XL"),
    )
    phmin_scale: float = coef(
        3.0,
        "-",
        "pH per unit of the pH factor of the humus decomposition PHMIN = PH / 3 - 1.1",
        _at(_ORG, 520, "SoilOrg", "PHMIN = PH(L)/3.0 - 1.1"),
    )
    phmin_offset: float = coef(
        1.1,
        "-",
        "offset of the pH factor PHMIN = PH / 3 - 1.1",
        _at(_ORG, 520, "SoilOrg", "PHMIN = PH(L)/3.0 - 1.1"),
    )
    tfsom_st_min: float = coef(
        5.0,
        "degC",
        "soil temperature at which the temperature factor TFSOM = (ST - 5) / 30 starts",
        _at(_ORG, 529, "SoilOrg", "TFSOM = (ST(L) - 5.) / 30."),
    )
    tfsom_st_range: float = coef(
        30.0,
        "degC",
        "soil temperature range over which TFSOM rises from 0 to 1",
        _at(_ORG, 529, "SoilOrg", "TFSOM = (ST(L) - 5.) / 30."),
    )
    tfsom_cold: float = coef(
        5.0,
        "degC",
        "soil temperature below which TFSOM is 0",
        _at(_ORG, 531, "SoilOrg", "IF (ST(L) .LT. 5.) TFSOM = 0.", note=_GATE),
        calibrate=False,
    )
    # ---------------------------------------------------------------- RATE: litter (FOM)
    fom_min: float = coef(
        1e-3,
        "kg ha-1",
        "litter mass below which a layer has no litter decomposition",
        _at(_ORG, 548, "SoilOrg", "IF (FOM(L) >= 1.E-3) THEN", note=_GATE),
        calibrate=False,
    )
    cmf_offset: float = coef(
        0.25,
        "-",
        "water factor of the humus decomposition with litter CMF = WFSOM + 0.25 (from the RICE model)",
        _at(_ORG, 550, "SoilOrg", "CMF = WFSOM + 0.25"),
    )
    cnr_n_min: float = coef(
        1e-6,
        "kg ha-1",
        "litter plus mineral nitrogen below which the litter C:N ratio is the critical one",
        _at(_ORG, 556, "SoilOrg", "IF (FON(L) + SNH4NO3(L) > 1.E-6) THEN", note=_GATE),
        calibrate=False,
    )
    cnr_default: float = coef(
        25.0,
        "-",
        "litter C:N ratio taken without litter and mineral nitrogen",
        _at(_ORG, 559, "SoilOrg", "CNR = 25."),
        calibrate=False,
    )
    cnrf_slope: float = coef(
        0.693,
        "-",
        "decay of the C:N factor CNRF = EXP(-0.693 (CNR - 25) / 25) (a halving per critical ratio)",
        _at(_ORG, 563, "SoilOrg", "CNRF = EXP (-0.693 * (CNR - 25.) / 25.0)"),
    )
    cnr_crit: float = coef(
        25.0,
        "-",
        "critical C:N ratio of the litter (CNRF = 1 below it)",
        _at(_ORG, 563, "SoilOrg", "CNRF = EXP (-0.693 * (CNR - 25.) / 25.0)"),
    )
    fom_decomp_min: float = coef(
        5.0,
        "kg ha-1",
        "litter mass below which the litter does not decompose (DECFACT = 0)",
        _at(_ORG, 571, "SoilOrg", "IF (FOM(L) .LT. 5.0) THEN", note=_GATE),
        calibrate=False,
    )
    reqn: float = coef(
        0.02,
        "g g-1",
        "nitrogen content of the litter below which its decomposition immobilises mineral nitrogen",
        _at(_ORG, 588, "SoilOrg", "REQN = 0.02"),
    )
    # ---------------------------------------------------------------- RATE: humus
    hum_c_share: float = coef(
        0.2,
        "-",
        "share of the decomposed litter carbon that becomes humus carbon",
        _at(_ORG, 681, "SoilOrg", "DLTHUMC(L) = DLTHUMC(L) + 0.2 * FOMCFrac * DLTFOM"),
    )
    hum_n_share: float = coef(
        0.2,
        "-",
        "share of the decomposed litter nitrogen that becomes humus nitrogen",
        _at(_ORG, 689, "SoilOrg", "DLTNI2 = - HUMFRAC * SSOME(L,N) + 0.2 * FOMFRAC * FON(L)"),
    )
    # ---------------------------------------------------------------- SoilOrg_init
    icres_min: float = coef(
        1e-3,
        "kg ha-1",
        "initial surface residue above which it is distributed over the surface and the soil",
        _at(_INIT, 160, "SoilOrg_init", "IF (ICRES > 1.E-3) THEN", note=_GATE),
        calibrate=False,
    )
    pct: float = coef(
        100.0,
        "%",
        "percent per fraction of the incorporated share and the nitrogen contents",
        _at(_INIT, 230, "SoilOrg_init", "RESSOL = ICRES * ICRIP / 100.", note=_CONST),
        calibrate=False,
    )
    ressol_min: float = coef(
        0.001,
        "kg ha-1",
        "incorporated initial residue above which it is distributed over the incorporation depth",
        _at(_INIT, 257, "SoilOrg_init", "IF (RESSOL .GT. 0.001) THEN", note=_GATE),
        calibrate=False,
    )
    root_res_min: float = coef(
        1e-4,
        "kg ha-1",
        "initial root and nodule residue above which it is distributed over the profile",
        _at(_INIT, 288, "SoilOrg_init", "IF (ICRT + ICNOD > 1.E-4) THEN", note=_GATE),
        calibrate=False,
    )
    layer_mid: float = coef(
        2.0,
        "-",
        "a layer's midpoint is half its thickness below its top",
        _at(_INIT, 299, "SoilOrg_init", "DEPTH  = DS(L-1) + DLAYR(L) / 2.0", note=_CONST),
        calibrate=False,
    )
    root_res_decay: float = coef(
        3.0,
        "-",
        "decay of the initial root residue concentration with depth over the profile, EXP(-3 z / DEPMAX)",
        _at(_INIT, 306, "SoilOrg_init", "WRN(L) = EXP (-3.0 * DEPTH / DEPMAX) * BD(L) * DLAYR(L)"),
    )
    nodule_n_protein: float = coef(
        0.30,
        "g g-1",
        "protein content of the nodule residue",
        _at(_INIT, 319, "SoilOrg_init", "FON(L) = FON(L) + (ICRTN + 0.30 / 6.25 * ICNOD) * FACTOR"),
    )
    protein_per_n: float = coef(
        6.25,
        "g g-1",
        "protein per nitrogen",
        _at(
            _INIT,
            319,
            "SoilOrg_init",
            "FON(L) = FON(L) + (ICRTN + 0.30 / 6.25 * ICNOD) * FACTOR",
            note=_CONST,
        ),
        calibrate=False,
    )
    ssomc_per_oc: float = coef(
        1000.0,
        "kg ha-1 cm-1 g-1 cm3",
        "humus carbon of a layer per % organic carbon, g cm-3 bulk density and cm thickness",
        _at(_INIT, 331, "SoilOrg_init", "SSOMC(L) = OC(L) * 1000. * BD(L) * DLAYR(L)", note=_CONST),
        calibrate=False,
    )
    totorgn_min: float = coef(
        0.001,
        "kg ha-1",
        "organic nitrogen above which the humus nitrogen is the soil's organic nitrogen",
        _at(_INIT, 337, "SoilOrg_init", "IF (TotOrgN(L) .GT. 0.001) THEN", note=_GATE),
        calibrate=False,
    )
    humus_cn_min: float = coef(
        10.0,
        "-",
        "least C:N ratio of the humus (and the ratio taken without soil nitrogen)",
        _at(_INIT, 344, "SoilOrg_init", "IF (CNRAT(L) .LT. 10.0) THEN", note="also :359, :365"),
    )
    ssome_min: float = coef(
        0.01,
        "kg ha-1",
        "least humus nitrogen of a layer",
        _at(_INIT, 368, "SoilOrg_init", "SSOME(L,N) = AMAX1 (SSOME(L,N), 0.01)"),
        calibrate=False,
    )
    # ---------------------------------------------------------------- SOILDYN SEASINIT
    ppm_per_kg: float = coef(
        10.0,
        "mg kg-1 ha kg-1 g cm-3 cm",
        "kg ha-1 to mg kg-1 of a layer KG2PPM = 10 / (BD DLAYR)",
        _at(_SOILDYN, 742, "SOILDYN", "KG2PPM(L) = 10.0 / (BD(L) * DLAYR(L))", note=_CONST),
        calibrate=False,
    )
    totn_min: float = coef(
        1e-5,
        "%",
        "total nitrogen above which the soil's organic nitrogen is known (else TotOrgN = -99)",
        _at(_SOILDYN, 746, "SOILDYN", "IF (TOTN(L) > 1.E-5) THEN", note=_GATE),
        calibrate=False,
    )
    totorgn_ppm_floor: float = coef(
        0.01,
        "mg kg-1",
        "least initial NO3 and NH4 concentration taken off the total nitrogen",
        _at(_SOILDYN, 748, "SOILDYN", "NO3(L) = AMAX1 (NO3(L), 0.01)", note="also :749 for NH4"),
        calibrate=False,
    )
    ppm_per_pct: float = coef(
        1.0e4,
        "mg kg-1",
        "concentration per % (TOTN in % to mg kg-1)",
        _at(
            _SOILDYN, 751, "SOILDYN", "TotOrgN(L) = (TOTN(L)*1.E4 - NO3(L) - NH4(L)) / KG2PPM(L)", note=_CONST
        ),
        calibrate=False,
    )
    totorgn_missing: float = coef(
        -99.0,
        "kg ha-1",
        "the soil's organic nitrogen where the total nitrogen is not known (missing value)",
        _at(_SOILDYN, 754, "SOILDYN", "TotOrgN(L) = -99.", note=_CONST),
        calibrate=False,
    )
    # ---------------------------------------------------------------- NCHECK_organic
    underflow: float = coef(
        1e-5,
        "kg ha-1",
        "a pool below this is set to 0 (underflow trapping)",
        _at(_NCHECK, 42, "NCHECK_organic", "IF (FOM(L)     < 0.00001) FOM(L)     = 0.0", note="also :43-54"),
        calibrate=False,
    )


#: the DSSAT-CSM v4.8.6.0 values of :class:`SoilOrgCoefficients`
SOILORG_COEFFICIENTS = SoilOrgCoefficients()
