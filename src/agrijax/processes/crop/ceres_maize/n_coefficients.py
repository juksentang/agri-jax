"""The coefficients of the CERES-Maize plant nitrogen blocks, as named, documented parameters.

Two kinds, both declared once here (the P10 producer :mod:`~.nfacto` reaches them only through the
values the crop publishes in its tissue-nitrogen record PN4, :class:`~agrijax.iface.nitrogen.CropTissueN`):

* the species nitrogen parameters ``MZ_GROSUB`` reads from ``MZCER048.SPE`` (``*NITROGEN PARAMETERS``,
  ``TMNC``, ``TANCE``, ``RCNP``, ``RANCE``, ``CTCNP1``, ``CTCNP2``; :class:`CeresNSpecies`);
* the literals of the nitrogen code of ``MZ_GROSUB`` (critical and minimum concentrations, grain
  nitrogen; :class:`CeresNGrosubCoefficients`), ``MZ_NUPTAK`` (uptake and root senescence;
  :class:`CeresNUptakeCoefficients`) and ``MZ_ROOTGR`` (the root nitrogen factor ``RNFAC``;
  :class:`CeresNRootCoefficients`).

The literals of ``MZ_NFACTO`` and of the ``XNF``/``NPOOL`` lines live in
:mod:`agrijax.processes.crop.ceres_maize.nfacto_coefficients` (the computed P10 producer); a source
test checks that no name is declared in both modules. Coefficients already declared for the
nitrogen-off maize (``PLTPOP .LE. 0.01``, ``CARBO = 0.001``, the light-interception literals) are
read from :class:`~.coefficients.GrosubCoefficients`, not declared again.

``source`` is ``<file>:<line>`` of DSSAT-CSM v4.8.6.0 and ``fortran`` the statement that holds the
value; ``tests/integration/test_ceres_maize_n_coefficients_source.py`` checks each against the
source tree. Not hoisted: the ``g m-2 <-> kg ha-1`` factor ``10`` (``agrijax.core.units``),
integer powers and the numerical guards.

DSSAT-CSM is distributed under the BSD 3-clause licence (Copyright 1998-2026 DSSAT Foundation,
University of Florida, International Fertilizer Development Center); this code is translated from
its source code (notice retained in ``THIRD_PARTY_NOTICES.md``).
"""

from __future__ import annotations

from typing import Any

import equinox as eqx

from agrijax.core.coefficients import Coefficients, Provenance, coef
from agrijax.core.coefficients import coefficient_table as _coefficient_table

__all__ = [
    "DSSAT_N_COEFFICIENTS",
    "CeresNCoefficients",
    "CeresNGrosubCoefficients",
    "CeresNRootCoefficients",
    "CeresNSpecies",
    "CeresNUptakeCoefficients",
    "coefficient_table",
]

REF_VERSION = "dssat-4.8.6.0"
_DIR = "Plant/CERES-Maize"
_SPE = "Data/Genotype/MZCER048.SPE"
_ROUTINE = {
    "MZ_GROSUB.for": "MZ_GROSUB",
    "MZ_NUPTAK.for": "MZ_NUPTAK",
    "MZ_ROOTS.for": "MZ_ROOTGR",
    "MZCER048.SPE": "MZ_GROSUB",
}


def _c(value: float, unit: str, description: str, source: str, fortran: str) -> Any:
    """A coefficient of a CERES-Maize routine: ``source`` is ``<file>:<line>`` under ``Plant/CERES-Maize``
    (or ``MZCER048.SPE:<line>``, the species file under ``Data/Genotype``)."""
    fname = source.split(":")[0]
    where = f"{_SPE}:{source.split(':')[1]}" if fname == "MZCER048.SPE" else f"{_DIR}/{source}"
    prov = Provenance.at(REF_VERSION, where, routine=_ROUTINE[fname], statement=fortran)
    return coef(value, unit, description, prov)


class CeresNSpecies(Coefficients):
    """The ``*NITROGEN PARAMETERS`` of ``MZCER048.SPE`` (read by ``MZ_GROSUB``, MZ_GROSUB.for:579-616)."""

    tmnc: float = _c(
        0.0045,
        "g g-1",
        "minimum nitrogen concentration of the tops at the seasonal initialisation",
        "MZCER048.SPE:37",
        "TMNC    0.00450",
    )
    tance: float = _c(
        0.044,
        "g g-1",
        "nitrogen concentration of the tops at emergence",
        "MZCER048.SPE:38",
        "TANCE   0.0440",
    )
    rcnp: float = _c(
        0.0106,
        "g g-1",
        "critical nitrogen concentration of the roots",
        "MZCER048.SPE:39",
        "RCNP    0.01060",
    )
    rance: float = _c(
        0.022,
        "g g-1",
        "nitrogen concentration of the roots at emergence",
        "MZCER048.SPE:40",
        "RANCE   0.0220",
    )
    ctcnp1: float = _c(
        1.52,
        "-",
        "intercept of the critical tops concentration TCNP = exp(CTCNP1 - CTCNP2 XSTAGE) / 100",
        "MZCER048.SPE:41",
        "CTCNP1  1.52",
    )
    ctcnp2: float = _c(
        0.16,
        "-",
        "decrease of ln(TCNP) per unit growth stage",
        "MZCER048.SPE:42",
        "CTCNP2  0.160",
    )


class CeresNGrosubCoefficients(Coefficients):
    """Literals of the nitrogen code of ``MZ_GROSUB`` (``DYNAMIC = INTEGR``)."""

    tcnp_percent: float = _c(
        100.0,
        "-",
        "percent-to-fraction divisor of the critical tops concentration",
        "MZ_GROSUB.for:1029",
        "TCNP = EXP (CTCNP1 - CTCNP2 * XSTAGE) / 100.0",
    )
    tmnc_xstage: float = _c(
        4.0,
        "-",
        "growth stage from which the minimum tops concentration stays frozen",
        "MZ_GROSUB.for:1032",
        "IF (XSTAGE .LT. 4.0) THEN",
    )
    tmnc_base: float = _c(
        1.25,
        "-",
        "minimum tops concentration at XSTAGE 0 [%]",
        "MZ_GROSUB.for:1033",
        "TMNC =  (1.25-0.200*XSTAGE)/100.0",
    )
    tmnc_slope: float = _c(
        0.2,
        "-",
        "decrease of the minimum tops concentration per unit growth stage [%]",
        "MZ_GROSUB.for:1033",
        "TMNC =  (1.25-0.200*XSTAGE)/100.0",
    )
    tmnc_percent: float = _c(
        100.0,
        "-",
        "percent-to-fraction divisor of the minimum tops concentration",
        "MZ_GROSUB.for:1033",
        "TMNC =  (1.25-0.200*XSTAGE)/100.0",
    )
    gn_sfac_base: float = _c(
        1.125,
        "-",
        "water factor of the grain nitrogen concentration at TURFAC = 0",
        "MZ_GROSUB.for:1532",
        "SFAC   = 1.125 - 0.1250*TURFAC",
    )
    gn_sfac_slope: float = _c(
        0.125,
        "-",
        "decrease of the water factor of grain nitrogen with TURFAC",
        "MZ_GROSUB.for:1532",
        "SFAC   = 1.125 - 0.1250*TURFAC",
    )
    gn_tfac_base: float = _c(
        0.69,
        "-",
        "temperature factor of the grain nitrogen concentration at 0 degC",
        "MZ_GROSUB.for:1533",
        "TFAC   = 0.690 + 0.0125*TEMPM",
    )
    gn_tfac_slope: float = _c(
        0.0125,
        "degC-1",
        "increase of the temperature factor of grain nitrogen per degC of mean temperature",
        "MZ_GROSUB.for:1533",
        "TFAC   = 0.690 + 0.0125*TEMPM",
    )
    gnp_base: float = _c(
        0.004,
        "g g-1",
        "grain nitrogen concentration at NFAC = 0 (before the water / temperature factor)",
        "MZ_GROSUB.for:1534",
        "GNP    = (0.004+ 0.0130*NFAC)*AMAX1(SFAC,TFAC)",
    )
    gnp_slope: float = _c(
        0.013,
        "g g-1",
        "increase of the grain nitrogen concentration with NFAC",
        "MZ_GROSUB.for:1534",
        "GNP    = (0.004+ 0.0130*NFAC)*AMAX1(SFAC,TFAC)",
    )
    rmnc_frac: float = _c(
        0.75,
        "-",
        "minimum root nitrogen concentration as a fraction of RCNP",
        "MZ_GROSUB.for:1538",
        "RMNC   = 0.75*RCNP",
    )
    xgnp_percent: float = _c(
        100.0,
        "-",
        "fraction-to-percent factor of the grain nitrogen concentration (output only)",
        "MZ_GROSUB.for:2026",
        "XGNP = (GRAINN/GRNWT)*100.0",
    )


class CeresNUptakeCoefficients(Coefficients):
    """Literals of ``MZ_NUPTAK`` (nitrogen demand, supply, uptake and root senescence)."""

    pdwi_default: float = _c(
        1.0,
        "g plant-1",
        "dry matter of new growth the nitrogen demand assumes when PDWI is 0",
        "MZ_NUPTAK.for:139",
        "PDWI = 1.0",
    )
    dng_xstage: float = _c(
        1.2,
        "-",
        "growth stage up to which new growth has no nitrogen demand",
        "MZ_NUPTAK.for:142",
        "IF (XSTAGE .LE. 1.2) THEN",
    )
    smdfr_max: float = _c(
        1.5,
        "-",
        "soil water factor of uptake at the optimum water content (before the clamp to 1)",
        "MZ_NUPTAK.for:176",
        "SMDFR    = 1.5-6.0*((SW(L)-LL(L))/(SAT(L)-LL(L))-0.5)**2",
    )
    smdfr_curv: float = _c(
        6.0,
        "-",
        "curvature of the soil water factor of uptake",
        "MZ_NUPTAK.for:176",
        "SMDFR    = 1.5-6.0*((SW(L)-LL(L))/(SAT(L)-LL(L))-0.5)**2",
    )
    smdfr_opt: float = _c(
        0.5,
        "-",
        "relative water content (between LL and SAT) of the optimum of uptake",
        "MZ_NUPTAK.for:176",
        "SMDFR    = 1.5-6.0*((SW(L)-LL(L))/(SAT(L)-LL(L))-0.5)**2",
    )
    rfac_rlv: float = _c(
        8.0,
        "cm3 cm-1",
        "root length density scale of the root factor of uptake",
        "MZ_NUPTAK.for:179",
        "RFAC     = 1.0-EXP(-8.0*RLV(L))",
    )
    fnh4_shf: float = _c(
        0.075,
        "kg2 ha-1 mg-1 cm-1",
        "potential ammonium uptake per unit concentration and layer thickness at SHF = 1",
        "MZ_NUPTAK.for:180",
        "FNH4     = SHF(L)*0.075",
    )
    fno3_shf: float = _c(
        0.075,
        "kg2 ha-1 mg-1 cm-1",
        "potential nitrate uptake per unit concentration and layer thickness at SHF = 1",
        "MZ_NUPTAK.for:181",
        "FNO3     = SHF(L)*0.075",
    )
    nh4_unavail: float = _c(
        0.5,
        "mg kg-1",
        "ammonium concentration not available to the potential uptake",
        "MZ_NUPTAK.for:182",
        "RNH4U(L) = RFAC*SMDFR*FNH4*(NH4(L)-0.5)*DLAYR(L)",
    )
    no3_floor: float = _c(
        0.25,
        "mg kg-1",
        "nitrate concentration the uptake leaves in a layer",
        "MZ_NUPTAK.for:211",
        "XMIN    = 0.25/KG2PPM(L)",
    )
    nh4_floor: float = _c(
        0.5,
        "mg kg-1",
        "ammonium concentration the uptake leaves in a layer",
        "MZ_NUPTAK.for:214",
        "XMIN    = 0.5/KG2PPM(L)",
    )
    root_n_loss: float = _c(
        0.005,
        "d-1",
        "fraction of the root nitrogen senesced each day",
        "MZ_NUPTAK.for:249",
        "RNLOSS = RANC * RTWT * 0.005 * PLTPOP *",
    )
    residue_cn: float = _c(
        10.0,
        "-",
        "carbon-to-nitrogen ratio of senesced roots without root nitrogen (kg C per kg N)",
        "MZ_NUPTAK.for:263",
        "SENESCE % ResWt(L) = SENESCE % ResE(L,1) * 10.0 / 0.40",
    )
    residue_c_frac: float = _c(
        0.4,
        "-",
        "carbon fraction of senesced root dry matter (kg C per kg dry matter)",
        "MZ_NUPTAK.for:263",
        "SENESCE % ResWt(L) = SENESCE % ResE(L,1) * 10.0 / 0.40",
    )
    ranc_rtwt_gate: float = _c(
        0.1,
        "-",
        "fraction of RTWT in the gate of the end-of-uptake root concentration",
        "MZ_NUPTAK.for:288",
        "IF(RTWT.GT.0.1*RTWT.AND.RTWT.GT.0.0)",
    )
    ranc_rtwt_loss: float = _c(
        0.01,
        "-",
        "fraction of RTWT taken off in the end-of-uptake root concentration",
        "MZ_NUPTAK.for:289",
        "RANC  = ROOTN / (RTWT-0.01*RTWT)",
    )


class CeresNRootCoefficients(Coefficients):
    """Literals of the root nitrogen factor ``RNFAC`` of ``MZ_ROOTGR``."""

    rnfac_scale: float = _c(
        1.17,
        "-",
        "scale of the nitrogen deficit of root growth",
        "MZ_ROOTS.for:153",
        "RNFAC = 1.0 - (1.17*EXP(-0.15*(NO3(L)+NH4(L))))",
    )
    rnfac_rate: float = _c(
        0.15,
        "kg mg-1",
        "decrease of the nitrogen deficit of root growth per mg kg-1 of mineral nitrogen",
        "MZ_ROOTS.for:153",
        "RNFAC = 1.0 - (1.17*EXP(-0.15*(NO3(L)+NH4(L))))",
    )
    rnfac_min: float = _c(
        0.01,
        "-",
        "lower bound of the root nitrogen factor (Jones & Kiniry 1986 p. 94)",
        "MZ_ROOTS.for:154",
        "RNFAC = AMAX1 (RNFAC,0.01)",
    )


class CeresNCoefficients(Coefficients):
    """All CERES-Maize plant nitrogen coefficients (``CeresMaizeNParams.n_coefficients``)."""

    species: CeresNSpecies = eqx.field(default_factory=CeresNSpecies)
    grosub: CeresNGrosubCoefficients = eqx.field(default_factory=CeresNGrosubCoefficients)
    uptake: CeresNUptakeCoefficients = eqx.field(default_factory=CeresNUptakeCoefficients)
    roots: CeresNRootCoefficients = eqx.field(default_factory=CeresNRootCoefficients)


DSSAT_N_COEFFICIENTS = CeresNCoefficients()
"""The DSSAT-CSM v4.8.6.0 values (what ``CeresMaizeNParams.n_coefficients = None`` means)."""


def coefficient_table() -> list[dict[str, Any]]:
    """One row per plant nitrogen coefficient (``species.*``, ``grosub.*``, ``uptake.*``, ``roots.*``),
    see :func:`agrijax.core.coefficients.coefficient_table`."""
    return _coefficient_table(DSSAT_N_COEFFICIENTS)
