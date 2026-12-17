"""The numbers DSSAT-CSM v4.8.6.0 ``SOILDYN`` hard-codes in the soil properties it updates daily
(``Soil/SoilUtilities/SOILDYN.for``).

Each field names its unit, meaning, the source line and the statement it comes from. The numbers of
the organic-matter block of RATE (``SOILDYN.for:1075-1155``: the organic matter density of Adams
1973, the bulk density limits, the regressions of Gupta and Larson 1979) are calibratable; unit
conversions, the particle density of the porosity, the ``dSOM`` threshold and the margin of the two
protections of INTEGR (:1383-1396) are leaves kept out of the calibration vector.

Five of these numbers are also declared by the inorganic nitrogen and organic matter slots, which
compute the same statements on their own soil (``SolutesCoefficients.particle_density``,
``.kg2ppm_num``, ``.oc_conv``, ``.oc_percent``; the ``KG2PPM`` factor of ``SoilOrg_init``): a slot
imports no other slot, so each keeps its copy, and ``tests/unit/test_soil_dyn_coefficients.py``
asserts that the values are equal.

Source: DSSAT-CSM v4.8.6.0 Soil/SoilUtilities/SOILDYN.for (BSD-3, Copyright 1998-2026 DSSAT
Foundation, University of Florida, International Fertilizer Development Center).
"""

from __future__ import annotations

from typing import Any

from agrijax.core.coefficients import Coefficients, Provenance, coef

__all__ = ["SOILDYN_COEFFICIENTS", "SoilDynCoefficients"]

_REF = "dssat-4.8.6.0"
_SOILDYN = "Soil/SoilUtilities/SOILDYN.for"
_CONST = "constant of the reference arithmetic, not calibrated"
_GATE = "a branch threshold or a protection margin of the reference, not calibrated"
_ADAMS = "organic matter density 0.224 g cm-3 (Adams 1973), SOILDYN.for:1086-1095"
_GUPTA = "Gupta and Larson (1979) regression, SOILDYN.for:1143-1153"


def _at(line: int, statement: str, **kw: Any) -> Provenance:
    return Provenance.at(_REF, f"{_SOILDYN}:{line}", routine="SOILDYN", statement=statement, **kw)


class SoilDynCoefficients(Coefficients):
    """``SOILDYN``'s conversion factors, the organic-matter block of RATE and the protections of
    INTEGR."""

    kg2ppm_num: float = coef(
        10.0,
        "mg kg-1 ha kg-1 g cm-2",
        "kg ha-1 to mg kg-1 per unit BD DLAYR of a layer: KG2PPM = 10 / (BD DLAYR)",
        _at(1368, "KG2PPM(L) = 10.0 / (BD(L) * DLAYR(L))", note=_CONST + "; also :742, :997"),
        calibrate=False,
    )
    particle_density: float = coef(
        2.65,
        "g cm-3",
        "particle density of the porosity POROS = 1 - BD / 2.65",
        _at(1379, "POROS(L)  = 1.0 - BD(L) / 2.65", note=_CONST + "; also :743, :998"),
        calibrate=False,
    )
    # ------------------------------------------------------------- RATE: the organic-matter block
    dsom_min: float = coef(
        0.01,
        "kg ha-1",
        "least gain of organic matter over the season start (SomLit - SomLit_init) that changes the soil",
        _at(1077, "IF (dSOM < 0.01) THEN", note=_GATE),
        calibrate=False,
    )
    dlayr_per_som: float = coef(
        4.46e-5,
        "cm ha kg-1",
        "layer thickness added per unit organic matter gained: dDLAYR_SOM = dSOM 4.46E-5",
        _at(1097, "dDLAYR_SOM = dSOM * 4.46E-5", note=_ADAMS),
    )
    som_conv: float = coef(
        1e-05,
        "-",
        "kg[OM] ha-1 per (g cm-3 cm) to a mass fraction: SOM_PCT = SomLit 1e-5 / (BD DLAYR) 100",
        _at(
            1105,
            "SOM_PCT(L) = SomLit(L) * 1.E-5/(BD_SOM(L)*DLAYR_SOM(L))*100.",
            note=_CONST + "; also :1031, :1133",
        ),
        calibrate=False,
    )
    som_percent: float = coef(
        100.0,
        "%",
        "percent per unit mass fraction of the organic matter content SOM_PCT",
        _at(
            1105,
            "SOM_PCT(L) = SomLit(L) * 1.E-5/(BD_SOM(L)*DLAYR_SOM(L))*100.",
            note=_CONST + "; also :1031, :1133",
        ),
        calibrate=False,
    )
    mix_total: float = coef(
        100.0,
        "%",
        "the whole soil in percent in the mixture rule of the bulk density BD_calc",
        _at(
            1110,
            "BD_calc(L) = 100.0 / (SOM_PCT(L) / 0.224 + (100. - SOM_PCT(L)) / 2.65)",
            note=_CONST + "; also :1040",
        ),
        calibrate=False,
    )
    om_density: float = coef(
        0.224,
        "g cm-3",
        "bulk density of the organic matter in the mixture rule of BD_calc",
        _at(1111, "(SOM_PCT(L) / 0.224 + (100. - SOM_PCT(L)) / 2.65)", note=_ADAMS + "; also :1040"),
    )
    mineral_density: float = coef(
        2.65,
        "g cm-3",
        "density of the mineral part in the mixture rule of BD_calc",
        _at(1111, "(SOM_PCT(L) / 0.224 + (100. - SOM_PCT(L)) / 2.65)", note="also :1040"),
    )
    bd_max_rel: float = coef(
        1.2,
        "-",
        "upper limit of the bulk density changed by the organic matter, relative to the baseline BD_INIT",
        _at(1119, "BD_SOM(L) = MIN(BD_SOM(L), BD_INIT(L)*1.2, 1.80)"),
    )
    bd_max: float = coef(
        1.80,
        "g cm-3",
        "upper limit of the bulk density changed by the organic matter",
        _at(1119, "BD_SOM(L) = MIN(BD_SOM(L), BD_INIT(L)*1.2, 1.80)"),
    )
    bd_min_rel: float = coef(
        0.8,
        "-",
        "lower limit of the bulk density changed by the organic matter, relative to the baseline BD_INIT",
        _at(1121, "BD_SOM(L) = MAX(BD_SOM(L), BD_INIT(L)*0.8, 0.95)"),
    )
    bd_min: float = coef(
        0.95,
        "g cm-3",
        "lower limit of the bulk density changed by the organic matter",
        _at(1121, "BD_SOM(L) = MAX(BD_SOM(L), BD_INIT(L)*0.8, 0.95)"),
    )
    dul_doc_coarse: float = coef(
        0.004966,
        "cm3 cm-3 %-1",
        "change of DUL per percent of organic matter gained, coarse layer (DUL at 10 kPa)",
        _at(1146, "dDUL_SOM = 0.004966 * dOC - 0.2423 * dBD_SOM", note=_GUPTA),
    )
    dul_dbd_coarse: float = coef(
        0.2423,
        "cm3 cm-3 (g cm-3)-1",
        "decrease of DUL per unit bulk density gained, coarse layer (DUL at 10 kPa)",
        _at(1146, "dDUL_SOM = 0.004966 * dOC - 0.2423 * dBD_SOM", note=_GUPTA),
    )
    dul_doc_fine: float = coef(
        0.002208,
        "cm3 cm-3 %-1",
        "change of DUL per percent of organic matter gained, other layers (DUL at 33 kPa)",
        _at(1149, "dDUL_SOM = 0.002208 * dOC - 0.1434 * dBD_SOM", note=_GUPTA),
    )
    dul_dbd_fine: float = coef(
        0.1434,
        "cm3 cm-3 (g cm-3)-1",
        "decrease of DUL per unit bulk density gained, other layers (DUL at 33 kPa)",
        _at(1149, "dDUL_SOM = 0.002208 * dOC - 0.1434 * dBD_SOM", note=_GUPTA),
    )
    ll_doc: float = coef(
        0.002228,
        "cm3 cm-3 %-1",
        "change of LL per percent of organic matter gained",
        _at(1154, "dLL_SOM = 0.002228 * dOC + 0.02671 * dBD_SOM", note=_GUPTA),
    )
    ll_dbd: float = coef(
        0.02671,
        "cm3 cm-3 (g cm-3)-1",
        "change of LL per unit bulk density gained",
        _at(1154, "dLL_SOM = 0.002228 * dOC + 0.02671 * dBD_SOM", note=_GUPTA),
    )
    # ------------------------------------------------------------------------ INTEGR: OC, protections
    oc_conv: float = coef(
        1e-05,
        "-",
        "kg[C] ha-1 per (g cm-3 cm) to a mass fraction: OC = SomLitC 1e-5 / (BD DLAYR) 100",
        _at(1202, "OC(L) = SomLitC(L) * 1.E-5 / (BD(L) * DLAYR(L)) * 100.", note=_CONST),
        calibrate=False,
    )
    oc_percent: float = coef(
        100.0,
        "%",
        "percent per unit mass fraction of the organic carbon OC",
        _at(1202, "OC(L) = SomLitC(L) * 1.E-5 / (BD(L) * DLAYR(L)) * 100.", note=_CONST),
        calibrate=False,
    )
    clamp_margin: float = coef(
        0.01,
        "cm3 cm-3",
        "margin of the protections LL < DUL < SAT (SAT = DUL + 0.01, LL = DUL - 0.01)",
        _at(1384, "SAT(L) = DUL(L) + 0.01", note=_GATE + "; also :1391 LL(L) = DUL(L) - 0.01"),
        calibrate=False,
    )


#: the DSSAT-CSM v4.8.6.0 values
SOILDYN_COEFFICIENTS = SoilDynCoefficients()
