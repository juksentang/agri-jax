"""Host-side: the raw nitrogen inputs of a DSSAT-CSM v4.8.6.0 run from the public soil file, FileX and
the engine's standard data (NumPy), read and normalised the way ``dscsm048`` reads them.

* **Soil-file nitrogen columns** (``InputModule/IPSOIL_Inp.for:36``): ``SBDM``, ``SLOC``, ``SLNI``,
  ``SLHW``, ``SCEC``, ``SADC`` and the texture ``SLCL``, ``SLSI`` of each soil-file layer
  (list-directed reads, :406-415; a failed read
  keeps ``-99``, except ``SADC``: a failed read sets every layer's ``ADCOEF`` to ``-99``, :415-419;
  without a ``SADC`` column ``ADCOEF`` is 0) and the surface ``SLNF`` (:357; outside ``[0, 1]``,
  missing included, it becomes 1, :487-490). :func:`soil_n_properties` carries them to the
  ``SOILPROP`` of ``SOILDYN``: matched onto the DSSAT layers (``LMATCH``, IPSOIL_Inp.for:582-591),
  ``INSOIL``'s nitrogen-on defaults (``BD`` and ``PH`` not positive -> 1.2 and 7.0, ``OC`` not positive
  -> missing, ``TOTN`` below -9 -> -9; InputModule/INSOIL.for:83-119), printed into ``DSSAT48.INP``
  (``optempy2k.for:540-578``: ``BD`` ``F5.2``, ``OC`` ``F5.3`` or ``F5.1``, ``TOTN`` ``F6.2``/``F6.3``/
  ``F6.1``, ``PH``, ``CEC``, ``ADCOEF`` ``F6.2``; ``SLNF`` ``F5.2``, format 980 at :810) and read back
  by ``SOILDYN`` (Soil/SoilUtilities/SOILDYN.for:276-300) with its defaults (``BD`` 1.2 below 0.001,
  :510-511; ``PH`` 7 outside ``(1, 10]``, :523-524; ``CEC`` 15.5 if not positive, :535-536; ``ADCOEF``
  0 if not positive, :559-560); ``DMOD`` is the ``SLNF`` so read (:277, :854). ``CLAY`` and ``SILT``
  (printed ``F5.1``) take ``SOILDYN``'s texture defaults (:626-656), and an ``OC`` below 1e-3 % (missing,
  zero or printed 0.000) its texture estimate ``(0.15 (CLAY + SILT) + 0.69) / 10`` (:674-711).
* **Initial mineral nitrogen** (:func:`initial_mineral_n`): the ``*INITIAL CONDITIONS`` layer rows
  (``ICBL``, ``SNH4``, ``SNO3``; ``IPSLIN.for:149-154``) matched onto the DSSAT layers (:165-166), a
  negative value -> 0.01 and above 100 refused (:179-191), ``INSOIL``'s floor at 0 (INSOIL.for:107-112),
  printed into ``DSSAT48.INP`` with ``F6.3``/``F6.2``/``F6.1`` by magnitude (optempy2k.for:316-336)
  and read back by ``SoilNi_init`` (``FORMAT (14X, 2 (1X, F5.1))``, S/Inorganic_N/SoilNi_init.for:
  97-98), the concentration [ppm] before its floor and conversion (:127-132). No level: none (``IPSLIN``
  keeps -99, :82-83, ``INSOIL`` floors it).
* **Initial residue** (:func:`initial_residue`): ``PCR``, ``ICRT``, ``ICND``, ``ICRES``, ``ICREN``,
  ``ICREP``, ``ICRIP``, ``ICRID`` as ``SoilOrg_init`` reads them from ``DSSAT48.INP``
  (S/CERES_OrganicMatter/SoilOrg_init.for:136-146) after ``IPSLIN``'s nitrogen-on limits
  (IPSLIN.for:116-129) and the printing of format 61 (optempy2k.for:304-311: ``NINT`` of the root
  residue and nodules, ``INT`` of the surface residue).
* **Residue chemistry** (:func:`read_residue_table`, :func:`ipsoil`): the rows of ``RESCH048.SDA``
  as ``IPSOIL`` reads them (S/SoilUtilities/IPSOIL.for:140-191; at most 50 types) and its lookup by
  crop or residue type (:227-319) with its built-in defaults (:97-115), the fixed decomposition
  constants ``DMINR``, ``DSNC``, ``RDCHO``, ``RDCEL``, ``RDLIG``, ``PRCHO``, ``PRCEL`` included.
* **Fertiliser materials** (:func:`read_fertilizer_materials`): every ``FERCH048.SDA`` row as
  ``FertTypeRead`` reads it (Management/FertType_mod.for), with ``HASE_check``'s element flags.
* **Fertiliser applications** (:func:`fertilizer_applications`): the treatment's ``*FERTILIZERS``
  level as ``IPMAN`` reads it (InputModule/IPMAN.for:536-600) and ``Fert_Place`` reads it back from
  ``DSSAT48.INP`` (format 77, optempy2k.for:787: depth and amounts ``F5.0``; Fert_Place.for:192-196),
  and the days they are applied on (Fert_Place.for:337-361: the day loop leaves at the first record
  dated after today).

Every value is the ``REAL*4`` the reference holds. Reference: DSSAT-CSM v4.8.6.0 (BSD-3); file, line
and routine are cited, the source is not reproduced.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from agrijax.core.coefficients import Coefficients, Provenance, coef

from ._f77 import nint, read_f, write_f
from ._fixed import list_directed_float, read_lines
from .native_soil import NativeSoil, lmatch, lyrset2, lyrset3
from .observed import y4k_date
from .sol import SoilProfile

__all__ = [
    "DSSAT_N_INPUT",
    "PLACED_METHODS",
    "FertilizerApplication",
    "FertilizerMaterial",
    "InitialResidue",
    "NInputCoefficients",
    "ResidueChemistry",
    "ResidueRow",
    "SoilNProperties",
    "SolNColumns",
    "fertilizer_applications",
    "fertilizer_option",
    "initial_mineral_n",
    "initial_residue",
    "ipsoil",
    "oc_texture_estimate",
    "read_fertilizer_materials",
    "read_residue_table",
    "soil_n_properties",
    "soildyn_texture",
    "sol_n_columns",
    "unsupported_n_features",
    "yrdoy_add",
]

REF = "dssat-4.8.6.0"
IPSOIL_INP = "InputModule/IPSOIL_Inp.for"
INSOIL_FOR = "InputModule/INSOIL.for"
IPSLIN_FOR = "InputModule/IPSLIN.for"
OPTEMPY2K = "InputModule/optempy2k.for"
SOILDYN_FOR = "Soil/SoilUtilities/SOILDYN.for"
IPSOIL_FOR = "Soil/SoilUtilities/IPSOIL.for"
SOILORG_INIT = "Soil/CERES_OrganicMatter/SoilOrg_init.for"
FERTTYPE_FOR = "Management/FertType_mod.for"
IPMAN_FOR = "InputModule/IPMAN.for"
_DEF = "default when the soil file leaves the value missing or invalid"
_F = np.float32
_MISSING = -99.0


def _p(file_line: str, routine: str, note: str = "") -> Provenance:
    return Provenance.at(REF, file_line, routine=routine, note=note)


class NInputCoefficients(Coefficients):
    """The thresholds and defaults of the DSSAT-CSM v4.8.6.0 nitrogen input chain (module docstring)."""

    slnf_low: float = coef(
        0.0, "-", "SLNF below this is invalid", _p(f"{IPSOIL_INP}:487", "IPSOIL_Inp"), calibrate=False
    )
    slnf_high: float = coef(
        1.0, "-", "SLNF above this is invalid", _p(f"{IPSOIL_INP}:487", "IPSOIL_Inp"), calibrate=False
    )
    slnf_default: float = coef(
        1.0,
        "-",
        "mineralisation factor SLNF (DMOD) used when the soil file's value is invalid or missing",
        _p(f"{IPSOIL_INP}:488", "IPSOIL_Inp"),
        calibrate=False,
    )
    adcoef_absent: float = coef(
        0.0,
        "cm3 g-1",
        "ADCOEF of a soil file without an SADC column",
        _p(f"{IPSOIL_INP}:208", "IPSOIL_Inp", "the initial value before the soil file is read"),
        calibrate=False,
    )
    insoil_bd_default: float = coef(
        1.2,
        "g cm-3",
        "bulk density INSOIL sets (nitrogen on) where it is not positive",
        _p(f"{INSOIL_FOR}:115", "INSOIL", _DEF),
        calibrate=False,
    )
    insoil_ph_default: float = coef(
        7.0,
        "-",
        "soil pH INSOIL sets (nitrogen on) where it is not positive",
        _p(f"{INSOIL_FOR}:118", "INSOIL", _DEF),
        calibrate=False,
    )
    totn_floor: float = coef(
        -9.0,
        "%",
        "total nitrogen below this is printed as this (it keeps the DSSAT48.INP format)",
        _p(f"{INSOIL_FOR}:104", "INSOIL"),
        calibrate=False,
    )
    oc_tiny: float = coef(
        9.99,
        "%",
        "organic carbon below this (and positive) is printed F5.3, otherwise F5.1",
        _p(f"{OPTEMPY2K}:558", "OPTEMPY2K"),
        calibrate=False,
    )
    totn_wide: float = coef(
        10.0,
        "%",
        "total nitrogen above this is printed F6.2, below it (and positive) F6.3",
        _p(f"{OPTEMPY2K}:564", "OPTEMPY2K"),
        calibrate=False,
    )
    bd_min: float = coef(
        0.001,
        "g cm-3",
        "a bulk density below this is replaced by the default",
        _p(f"{SOILDYN_FOR}:510", "SOILDYN"),
        calibrate=False,
    )
    bd_default: float = coef(
        1.2,
        "g cm-3",
        "bulk density default of SOILDYN",
        _p(f"{SOILDYN_FOR}:511", "SOILDYN", _DEF),
        calibrate=False,
    )
    ph_low: float = coef(
        1.0,
        "-",
        "a soil pH at or below this is replaced by the default",
        _p(f"{SOILDYN_FOR}:523", "SOILDYN"),
        calibrate=False,
    )
    ph_high: float = coef(
        10.0,
        "-",
        "a soil pH above this is replaced by the default",
        _p(f"{SOILDYN_FOR}:523", "SOILDYN"),
        calibrate=False,
    )
    ph_default: float = coef(
        7.0, "-", "soil pH default of SOILDYN", _p(f"{SOILDYN_FOR}:524", "SOILDYN", _DEF), calibrate=False
    )
    cec_default: float = coef(
        15.5,
        "-",
        "cation exchange capacity default of SOILDYN, cmol kg-1 (no mol in the unit grammar)",
        _p(f"{SOILDYN_FOR}:536", "SOILDYN", _DEF),
        calibrate=False,
    )
    adcoef_default: float = coef(
        0.0,
        "cm3 g-1",
        "anion adsorption coefficient where the soil file's is not positive",
        _p(f"{SOILDYN_FOR}:560", "SOILDYN", _DEF),
        calibrate=False,
    )
    # SOILDYN's texture defaults (SOILDYN.for:626-656) and its estimate of a missing organic carbon
    # (:674-711), applied in this order on the DSSAT48.INP values of every layer
    texture_sum_max: float = coef(
        100.001,
        "%",
        "clay plus silt (plus SAND, still 0 here, :219) above this is no texture: both set missing",
        _p(f"{SOILDYN_FOR}:629", "SOILDYN"),
        calibrate=False,
    )
    texture_low: float = coef(
        -0.001,
        "%",
        "a clay content at or below this is missing (the silt content the same, :645)",
        _p(f"{SOILDYN_FOR}:635", "SOILDYN"),
        calibrate=False,
    )
    texture_high: float = coef(
        100.001,
        "%",
        "a clay content above this is invalid (the silt content the same, :645)",
        _p(f"{SOILDYN_FOR}:635", "SOILDYN"),
        calibrate=False,
    )
    clay_default: float = coef(
        30.0,
        "%",
        "clay content SOILDYN sets where it is missing or invalid",
        _p(f"{SOILDYN_FOR}:636", "SOILDYN", _DEF),
        calibrate=False,
    )
    clay_cap: float = coef(
        100.0,
        "%",
        "clay plus silt above this after the clay default: the clay content becomes this minus the silt",
        _p(f"{SOILDYN_FOR}:640", "SOILDYN"),
        calibrate=False,
    )
    silt_default: float = coef(
        30.0,
        "%",
        "silt content SOILDYN sets where it is missing or invalid",
        _p(f"{SOILDYN_FOR}:646", "SOILDYN", _DEF),
        calibrate=False,
    )
    silt_cap: float = coef(
        100.0,
        "%",
        "clay plus silt above this after the silt default: the silt content becomes this minus the clay",
        _p(f"{SOILDYN_FOR}:650", "SOILDYN"),
        calibrate=False,
    )
    oc_missing: float = coef(
        1.0e-3,
        "%",
        "organic carbon below this is missing and estimated from the texture (soil water on)",
        _p(f"{SOILDYN_FOR}:676", "SOILDYN"),
        calibrate=False,
    )
    oc_texture_slope: float = coef(
        0.15,
        "-",
        "texture estimate of organic carbon: the factor of clay plus silt [%], before the division",
        _p(f"{SOILDYN_FOR}:702", "SOILDYN"),
        calibrate=False,
    )
    oc_texture_base: float = coef(
        0.69,
        "%",
        "texture estimate of organic carbon: the intercept, before the division",
        _p(f"{SOILDYN_FOR}:702", "SOILDYN"),
        calibrate=False,
    )
    oc_texture_div: float = coef(
        10.0,
        "-",
        "texture estimate of organic carbon: the divisor",
        _p(f"{SOILDYN_FOR}:702", "SOILDYN"),
        calibrate=False,
    )
    ic_n_negative: float = coef(
        0.01,
        "mg kg-1",
        "an initial NH4 or NO3 below zero (missing included) becomes this",
        _p(f"{IPSLIN_FOR}:181", "IPSLIN"),
        calibrate=False,
    )
    ic_n_max: float = coef(
        100.0,
        "mg kg-1",
        "an initial NH4 or NO3 above this stops DSSAT",
        _p(f"{IPSLIN_FOR}:183", "IPSLIN"),
        calibrate=False,
    )
    ic_n_three_decimals: float = coef(
        1.0,
        "mg kg-1",
        "an initial NH4 or NO3 below this (and positive) is printed F6.3",
        _p(f"{OPTEMPY2K}:319", "OPTEMPY2K"),
        calibrate=False,
    )
    ic_n_two_decimals: float = coef(
        10.0,
        "mg kg-1",
        "an initial NH4 or NO3 below this (and positive) is printed F6.2, otherwise F6.1",
        _p(f"{OPTEMPY2K}:321", "OPTEMPY2K"),
        calibrate=False,
    )
    ic_efficiency_default: float = coef(
        1.0,
        "-",
        "rhizobia number and effectiveness factors (ICRN, ICRE) where the FileX value is negative",
        _p(f"{IPSLIN_FOR}:120", "IPSLIN"),
        calibrate=False,
    )
    ic_residue_incorporation_default: float = coef(
        100.0,
        "%",
        "initial residue incorporation ICRIP where the FileX value is negative (missing included)",
        _p(f"{IPSLIN_FOR}:129", "IPSLIN"),
        calibrate=False,
    )
    ic_print_floor: float = coef(
        -9.0,
        "%",
        "ICREN / ICREP (and ICRN / ICRE) below this are printed as this",
        _p(f"{OPTEMPY2K}:306", "OPTEMPY2K"),
        calibrate=False,
    )
    residue_incorporation_min: float = coef(
        0.01,
        "%",
        "an incorporation ICRIP below this is none",
        _p(f"{SOILORG_INIT}:144", "SoilOrg_init"),
        calibrate=False,
    )
    residue_depth_min: float = coef(
        0.01,
        "cm",
        "an incorporation depth ICRID below this is none (and then ICRIP = 0, line 146)",
        _p(f"{SOILORG_INIT}:145", "SoilOrg_init"),
        calibrate=False,
    )
    max_residue_types: int = coef(
        50, "-", "residue types IPSOIL holds (NR)", _p(f"{IPSOIL_FOR}:72", "IPSOIL"), static=True
    )
    residue_am: float = coef(
        32.0,
        "cm2 g-1",
        "area covered per unit dry mass of residue (AM) without a RESCH048.SDA row",
        _p(f"{IPSOIL_FOR}:98", "IPSOIL"),
        calibrate=False,
    )
    residue_watfac: float = coef(
        3.8,
        "-",
        "saturation water of the residue, kg kg-1 (WATFAC), without a RESCH048.SDA row",
        _p(f"{IPSOIL_FOR}:99", "IPSOIL"),
        calibrate=False,
    )
    residue_extfac: float = coef(
        0.80,
        "-",
        "light extinction coefficient of the mulch (EXTFAC) without a RESCH048.SDA row",
        _p(f"{IPSOIL_FOR}:100", "IPSOIL"),
        calibrate=False,
    )
    residue_pslig: float = coef(
        0.10,
        "-",
        "lignin fraction of the surface residue (PSLIG) without a RESCH048.SDA row",
        _p(f"{IPSOIL_FOR}:101", "IPSOIL"),
        calibrate=False,
    )
    residue_scn: float = coef(
        1.0,
        "%",
        "nitrogen content of the initial surface residue (SCN) without a RESCH048.SDA row",
        _p(f"{IPSOIL_FOR}:102", "IPSOIL"),
        calibrate=False,
    )
    residue_scp: float = coef(
        0.1,
        "%",
        "phosphorus content of the initial surface residue (SCP) without a RESCH048.SDA row",
        _p(f"{IPSOIL_FOR}:103", "IPSOIL"),
        calibrate=False,
    )
    residue_prlig: float = coef(
        0.10,
        "-",
        "lignin fraction of the root residue (PRLIG) without a RESCH048.SDA row",
        _p(f"{IPSOIL_FOR}:104", "IPSOIL"),
        calibrate=False,
    )
    residue_rcn: float = coef(
        1.0,
        "%",
        "nitrogen content of the initial root residue (RCN) without a RESCH048.SDA row",
        _p(f"{IPSOIL_FOR}:105", "IPSOIL"),
        calibrate=False,
    )
    residue_rcp: float = coef(
        0.02,
        "%",
        "phosphorus content of the initial root residue (RCP) without a RESCH048.SDA row",
        _p(f"{IPSOIL_FOR}:106", "IPSOIL"),
        calibrate=False,
    )
    dminr: float = coef(
        8.3e-05,
        "-",
        "humus mineralisation rate constant (DMINR, d-1)",
        _p(f"{IPSOIL_FOR}:108", "IPSOIL"),
        calibrate=False,
    )
    dsnc: float = coef(
        20.0,
        "-",
        "critical fresh organic matter C:N ratio of decay (DSNC)",
        _p(f"{IPSOIL_FOR}:109", "IPSOIL"),
        calibrate=False,
    )
    rdcho: float = coef(
        0.2,
        "-",
        "decay rate of carbohydrate (RDCHO, d-1)",
        _p(f"{IPSOIL_FOR}:110", "IPSOIL"),
        calibrate=False,
    )
    rdcel: float = coef(
        0.05, "-", "decay rate of cellulose (RDCEL, d-1)", _p(f"{IPSOIL_FOR}:111", "IPSOIL"), calibrate=False
    )
    rdlig: float = coef(
        0.0095, "-", "decay rate of lignin (RDLIG, d-1)", _p(f"{IPSOIL_FOR}:112", "IPSOIL"), calibrate=False
    )
    prcho: float = coef(
        0.20,
        "-",
        "carbohydrate fraction of the residue (PRCHO) before the lignin rescaling",
        _p(f"{IPSOIL_FOR}:113", "IPSOIL"),
        calibrate=False,
    )
    prcel: float = coef(
        0.70,
        "-",
        "cellulose fraction of the residue (PRCEL) before the lignin rescaling",
        _p(f"{IPSOIL_FOR}:114", "IPSOIL"),
        calibrate=False,
    )
    am_units_min: float = coef(
        0.01,
        "cm2 g-1",
        "an AM below this is taken as given in ha kg-1 and scaled by 1e5",
        _p(f"{IPSOIL_FOR}:266", "IPSOIL"),
        calibrate=False,
    )
    am_units_scale: float = coef(
        1.0e5, "-", "the ha kg-1 -> cm2 g-1 scale of AM", _p(f"{IPSOIL_FOR}:267", "IPSOIL"), calibrate=False
    )
    watfac_units_am_min: float = coef(
        0.001,
        "cm2 g-1",
        "an AM (after its rescaling) below this marks WATFAC as given in mm ha kg-1",
        _p(f"{IPSOIL_FOR}:279", "IPSOIL"),
        calibrate=False,
    )
    watfac_units_scale: float = coef(
        1.0e4,
        "-",
        "the mm ha kg-1 -> kg kg-1 scale of WATFAC",
        _p(f"{IPSOIL_FOR}:280", "IPSOIL"),
        calibrate=False,
    )
    element_present: float = coef(
        1.0e-6,
        "%",
        "a fertiliser element content above this means the material carries the element",
        _p(f"{FERTTYPE_FOR}:336", "HASE_check"),
        calibrate=False,
    )
    fertilizer_amount_max: float = coef(
        99999.0,
        "kg ha-1",
        "a fertiliser depth or amount above this stops DSSAT",
        _p(f"{IPMAN_FOR}:563", "IPFERT"),
        calibrate=False,
    )
    fertilizer_method_max: int = coef(
        20, "-", "the largest valid FACD method number (APnnn)", _p(f"{IPMAN_FOR}:577", "IPFERT"), static=True
    )
    fertilizer_type_max: int = coef(
        999, "-", "fertiliser type numbers stay below this", _p(f"{IPMAN_FOR}:571", "IPFERT"), static=True
    )
    day_of_year_max: int = coef(
        366,
        "d",
        "the largest day of year of a fertiliser date",
        _p(f"{IPMAN_FOR}:550", "IPFERT"),
        static=True,
    )


DSSAT_N_INPUT = NInputCoefficients()


# ------------------------------------------------------------------------ helpers
def _num(v: Any) -> float:
    if v is None:
        return math.nan
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip()
    if not s:
        return math.nan
    try:
        return float(s)
    except ValueError:
        return math.nan


def _f5(v: Any) -> np.float32:
    """A FileX value as ``F5.0`` reads it (blank -> 0, missing -> -99; the parsed number otherwise)."""
    x = _num(v)
    if v is None or (isinstance(v, str) and not v.strip()):
        return _F(0.0)
    return _F(_MISSING) if math.isnan(x) else _F(x)


def _printed(x: Any, w: int, d: int) -> np.float32:
    """The ``REAL*4`` read back (``F`` input) after ``x`` was printed ``Fw.d``; an overflow stops DSSAT."""
    text = write_f(x, w, d)
    if "*" in text:
        raise ValueError(f"DSSAT48.INP field overflows: {float(x)!r} in F{w}.{d} (DSSAT stops)")
    return read_f(text, d)


def _printed_int(v: int, w: int) -> np.float32:
    """An integer printed ``Iw`` and read back ``F6.0``; an overflow stops DSSAT."""
    text = str(int(v))
    if len(text) > w:
        raise ValueError(f"DSSAT48.INP field overflows: {v} in I{w} (DSSAT stops)")
    return _F(int(text))


def yrdoy_add(yrdoy: int, days: int) -> int:
    """``INCDAT`` / ``INCYD``: the ``YYYYDDD`` ``days`` days after ``yrdoy``."""
    d = date(yrdoy // 1000, 1, 1) + timedelta(days=yrdoy % 1000 - 1 + days)
    return d.year * 1000 + d.timetuple().tm_yday


def _layer_bottoms(soil: NativeSoil) -> np.ndarray:
    """The ``REAL*4`` layer bottoms ``LYRSET`` gives the input module (before ``DSSAT48.INP``)."""
    return lyrset3(soil.zlayr) if soil.mesol == "3" else lyrset2(soil.zlayr)


# ------------------------------------------------------------------------ soil-file columns
@dataclass(frozen=True)
class SolNColumns:
    """The soil-file nitrogen columns of one profile as ``IPSOIL_Inp`` holds them (soil-file layers,
    ``REAL*4``, ``-99`` missing) and ``SLNF`` after its range check."""

    profile: str
    zlayr: np.ndarray
    bd: np.ndarray
    oc: np.ndarray
    totn: np.ndarray
    ph: np.ndarray
    cec: np.ndarray
    adcoef: np.ndarray
    slnf: np.float32
    clay: np.ndarray
    silt: np.ndarray


def _column(p: SoilProfile, name: str, n: int, absent: float = _MISSING) -> np.ndarray:
    if name not in p.layers:
        return np.full(n, absent, dtype=_F)
    v = np.asarray(p.layers[name], dtype=np.float64)
    return np.where(np.isnan(v), _MISSING, v).astype(_F)


def sol_n_columns(profile: SoilProfile, c: NInputCoefficients = DSSAT_N_INPUT) -> SolNColumns:
    """Host-side: the nitrogen columns of ``profile`` (a :func:`~agrijax.io.dssat.read_sol` profile
    read with ``dssat_spans=True``) as ``IPSOIL_Inp`` reads them (module docstring)."""
    n = profile.n_layers
    if n < 1:
        raise ValueError(f"soil {profile.id}: no layers")
    adcoef = _column(profile, "SADC", n, c.adcoef_absent)
    for row in profile.unread.get("SADC", []):
        # IPSOIL_Inp.for:415-419: a failed SADC read sets the whole ADCOEF array to -99; the later
        # layers are read again
        adcoef[: row + 1] = _F(_MISSING)
    raw = profile.surface.get("SLNF") if "SLNF" in profile.surface else _MISSING
    if isinstance(raw, str) and math.isnan(list_directed_float(raw)):
        raise ValueError(f"soil {profile.id}: SLNF {raw!r} does not read (DSSAT stops, IPSOIL_Inp.for:376)")
    slnf = _F(_num(raw))
    if math.isnan(float(slnf)) or slnf > _F(c.slnf_high) or slnf < _F(c.slnf_low):
        slnf = _F(c.slnf_default)
    return SolNColumns(
        profile=profile.id,
        zlayr=_column(profile, "SLB", n),
        bd=_column(profile, "SBDM", n),
        oc=_column(profile, "SLOC", n),
        totn=_column(profile, "SLNI", n),
        ph=_column(profile, "SLHW", n),
        cec=_column(profile, "SCEC", n),
        adcoef=adcoef,
        slnf=slnf,
        clay=_column(profile, "SLCL", n),
        silt=_column(profile, "SLSI", n),
    )


@dataclass(frozen=True)
class SoilNProperties:
    """The nitrogen-side ``SOILPROP`` of ``SOILDYN`` on the DSSAT layers (``nl`` layers, ``REAL*4``):
    bulk density ``bd`` [g cm-3], organic carbon ``oc`` [%] (``SOILDYN``'s texture estimate where the
    soil file's is missing, the layers ``oc_estimated``), total nitrogen ``totn`` [%] (``-9`` where
    missing), pH, cation exchange capacity ``cec`` [cmol kg-1], anion adsorption coefficient
    ``adcoef`` [cm3 g-1], the mineralisation factor ``dmod`` [-] and the clay and silt contents
    ``clay``, ``silt`` [%] after ``SOILDYN``'s texture defaults."""

    bd: np.ndarray
    oc: np.ndarray
    totn: np.ndarray
    ph: np.ndarray
    cec: np.ndarray
    adcoef: np.ndarray
    dmod: np.float32
    clay: np.ndarray
    silt: np.ndarray
    oc_estimated: np.ndarray

    @property
    def nl(self) -> int:
        return int(self.bd.shape[0])


def soildyn_texture(
    clay: Any, silt: Any, c: NInputCoefficients = DSSAT_N_INPUT
) -> tuple[np.ndarray, np.ndarray]:
    """Host-side: ``SOILDYN``'s texture defaults (S/SoilUtilities/SOILDYN.for:626-656) on the clay and
    silt contents [%] of each layer as read from ``DSSAT48.INP``, ``REAL*4``: clay plus silt above
    100.001 (``SAND`` is still 0, :219) sets both missing (:629-632); a clay content at or below
    -0.001 or above 100.001 becomes 30, capped so that clay plus silt stays at or below 100
    (:635-643); then the same for silt against the clay so set (:645-652)."""
    clay = np.asarray(clay, dtype=_F)
    silt = np.asarray(silt, dtype=_F)
    none = clay + silt > _F(c.texture_sum_max)
    clay = np.where(none, _F(_MISSING), clay).astype(_F)
    silt = np.where(none, _F(_MISSING), silt).astype(_F)
    bad = (clay <= _F(c.texture_low)) | (clay > _F(c.texture_high))
    clay = np.where(bad, _F(c.clay_default), clay).astype(_F)
    clay = np.where(bad & (clay + silt > _F(c.clay_cap)), _F(c.clay_cap) - silt, clay).astype(_F)
    bad = (silt <= _F(c.texture_low)) | (silt > _F(c.texture_high))
    silt = np.where(bad, _F(c.silt_default), silt).astype(_F)
    silt = np.where(bad & (clay + silt > _F(c.silt_cap)), _F(c.silt_cap) - clay, silt).astype(_F)
    return clay, silt


def oc_texture_estimate(oc: Any, clay: Any, silt: Any, c: NInputCoefficients = DSSAT_N_INPUT) -> np.ndarray:
    """Host-side: ``SOILDYN``'s organic carbon [%] (S/SoilUtilities/SOILDYN.for:674-711, soil water
    on): below 1e-3 (missing, zero or printed 0.000) it is ``(0.15 (CLAY + SILT) + 0.69) / 10``
    (:702) in ``REAL*4``, on the clay and silt of :func:`soildyn_texture`; otherwise unchanged."""
    oc = np.asarray(oc, dtype=_F)
    clay = np.asarray(clay, dtype=_F)
    silt = np.asarray(silt, dtype=_F)
    est = (_F(c.oc_texture_slope) * (clay + silt) + _F(c.oc_texture_base)) / _F(c.oc_texture_div)
    return np.where(oc < _F(c.oc_missing), est, oc).astype(_F)


def soil_n_properties(
    columns: SolNColumns, soil: NativeSoil, c: NInputCoefficients = DSSAT_N_INPUT
) -> SoilNProperties:
    """Host-side: ``columns`` on the DSSAT layers of ``soil`` with nitrogen on (module docstring):
    ``LMATCH``, ``INSOIL``, ``DSSAT48.INP`` and ``SOILDYN``'s defaults, its texture defaults and its
    texture estimate of a missing organic carbon (:func:`soildyn_texture`, :func:`oc_texture_estimate`;
    nitrogen on implies soil water on)."""
    if soil.profile != columns.profile:
        raise ValueError(f"soil {soil.profile} and columns of {columns.profile}")
    ds = _layer_bottoms(soil)
    z = columns.zlayr
    bd, oc, totn, ph, cec, adcoef, clay, silt = (
        lmatch(z, v, ds)
        for v in (
            columns.bd, columns.oc, columns.totn, columns.ph, columns.cec, columns.adcoef, columns.clay,
            columns.silt,
        )
    )  # fmt: skip
    # INSOIL.for:83-119 with ISWNIT = Y
    bd = np.where(bd <= 0, _F(c.insoil_bd_default), bd).astype(_F)
    ph = np.where(ph <= 0, _F(c.insoil_ph_default), ph).astype(_F)
    oc = np.where(oc <= 0, _F(_MISSING), oc).astype(_F)
    totn = np.where(totn < _F(c.totn_floor), _F(c.totn_floor), totn).astype(_F)
    # DSSAT48.INP (optempy2k.for:540-578), read back with F6.0 fields (SOILDYN.for:287-300)
    bd = np.asarray([_printed(x, 5, 2) for x in bd], dtype=_F)
    oc = np.asarray([_printed(x, 5, 3) if 0 < x < _F(c.oc_tiny) else _printed(x, 5, 1) for x in oc], dtype=_F)
    totn = np.asarray(
        [
            _printed(x, 6, 2) if x > _F(c.totn_wide) else _printed(x, 6, 3) if x > 0 else _printed(x, 6, 1)
            for x in totn
        ],
        dtype=_F,
    )
    ph, cec, adcoef = (np.asarray([_printed(x, 6, 2) for x in v], dtype=_F) for v in (ph, cec, adcoef))
    clay, silt = (np.asarray([_printed(x, 5, 1) for x in v], dtype=_F) for v in (clay, silt))
    # SOILDYN.for:510-560
    bd = np.where(bd < _F(c.bd_min), _F(c.bd_default), bd).astype(_F)
    ph = np.where((ph <= _F(c.ph_low)) | (ph > _F(c.ph_high)), _F(c.ph_default), ph).astype(_F)
    cec = np.where(cec <= 0, _F(c.cec_default), cec).astype(_F)
    adcoef = np.where(adcoef <= 0, _F(c.adcoef_default), adcoef).astype(_F)
    clay, silt = soildyn_texture(clay, silt, c)
    estimated = oc < _F(c.oc_missing)
    oc = oc_texture_estimate(oc, clay, silt, c)
    dmod = _printed(columns.slnf, 5, 2)
    return SoilNProperties(
        bd=bd, oc=oc, totn=totn, ph=ph, cec=cec, adcoef=adcoef, dmod=dmod, clay=clay, silt=silt,
        oc_estimated=estimated,
    )  # fmt: skip


# ------------------------------------------------------------------------ initial conditions
def _ic_level(x: Mapping[str, Any], trno: int) -> dict[str, Any]:
    from .native_management import treatment_levels

    tr = treatment_levels(x, trno)
    lev = int(tr.get("IC", 0) or 0)
    return dict(x.get("INITIAL CONDITIONS", {}).get(lev, {})) if lev else {}


def _ic_print(x: np.float32, c: NInputCoefficients) -> np.float32:
    """``optempy2k.for:316-336``: ``F6.3`` / ``F6.2`` / ``F6.1`` by magnitude; ``SoilNi_init`` reads the
    last five columns of the field with ``F5.1`` (``SoilNi_init.for:97-98``)."""
    if _F(0.0) < x < _F(c.ic_n_three_decimals):
        d = 3
    elif _F(0.0) < x < _F(c.ic_n_two_decimals):
        d = 2
    else:
        d = 1
    text = write_f(x, 6, d)
    if "*" in text:
        raise ValueError(f"DSSAT48.INP field overflows: {float(x)!r} in F6.{d} (DSSAT stops)")
    return read_f(text[1:], 1)


def initial_mineral_n(
    x: Mapping[str, Any], trno: int, soil: NativeSoil, c: NInputCoefficients = DSSAT_N_INPUT
) -> tuple[np.ndarray, np.ndarray]:
    """Host-side: ``(NO3, NH4)`` [mg kg-1, ``REAL*4``, ``soil.nl`` layers] as ``SoilNi_init`` reads them
    for treatment ``trno`` of the :func:`~agrijax.io.dssat.read_filex` dict ``x`` (module docstring)."""
    ic = _ic_level(x, trno)
    ds = _layer_bottoms(soil)
    nl = soil.nl
    if ic:
        rows = ic.get("rows") or []
        dsi = np.asarray([_f5(r.get("ICBL")) for r in rows], dtype=_F)
        out = []
        for name in ("SNO3", "SNH4"):
            vi = np.asarray([_f5(r.get(name)) for r in rows], dtype=_F)
            v = lmatch(dsi, vi, ds) if len(rows) else np.full(nl, _F(_MISSING), dtype=_F)
            # IPSLIN.for:179-191
            if np.any(v > _F(c.ic_n_max)):
                raise ValueError(f"treatment {trno}: initial {name} above {c.ic_n_max} ppm (DSSAT stops)")
            out.append(np.where(v < 0, _F(c.ic_n_negative), v).astype(_F))
        no3, nh4 = out
    else:  # IPSLIN.for:82-83, 91: no level, -99 kept
        no3 = nh4 = np.full(nl, _F(_MISSING), dtype=_F)
    # INSOIL.for:107-112, then DSSAT48.INP and SoilNi_init
    res = []
    for v in (no3, nh4):
        v = np.where(v <= 0, _F(0.0), v).astype(_F)
        res.append(np.asarray([_ic_print(e, c) for e in v], dtype=_F))
    return res[0], res[1]


@dataclass(frozen=True)
class InitialResidue:
    """The initial residue of the previous crop as ``SoilOrg_init`` reads it (``REAL*4``): crop code
    ``prev_crop``, root residue ``icrt`` and nodules ``icnod`` [kg ha-1], surface residue ``icres``
    [kg ha-1] with its N and P contents ``icren``, ``icrep`` [%], incorporation ``icrip`` [%] and
    depth ``icrid`` [cm]."""

    prev_crop: str
    icrt: np.float32
    icnod: np.float32
    icres: np.float32
    icren: np.float32
    icrep: np.float32
    icrip: np.float32
    icrid: np.float32


def _crop_code(v: Any) -> str:
    """The ``A2`` of a right-aligned FileX field ending at its header (``IPSLIN.for:206``, format 55)."""
    s = "" if v is None else str(v).strip()
    return s[-2:].rjust(2) if s else "  "


def initial_residue(x: Mapping[str, Any], trno: int, c: NInputCoefficients = DSSAT_N_INPUT) -> InitialResidue:
    """Host-side: the initial residue of treatment ``trno`` (module docstring; no level: none)."""
    ic = _ic_level(x, trno)
    zero = _F(0.0)
    if not ic:  # IPSLIN.for:66-78 defaults
        wresr, wresnd, icres, icren, icrep = zero, zero, zero, zero, zero
        icrip, icrid, pcr = _F(c.ic_residue_incorporation_default), zero, "  "
    else:
        pcr = _crop_code(ic.get("PCR"))
        # IPSLIN.for:116-129 (ISWNIT = Y)
        wresr = max(_f5(ic.get("ICRT")), zero)
        wresnd = _f5(ic.get("ICND"))
        wresnd = zero if wresnd < 0 else wresnd
        icres = max(_f5(ic.get("ICRES")), zero)
        icren = max(_f5(ic.get("ICREN")), zero)
        icrep = max(_f5(ic.get("ICREP")), zero)
        icrid = max(_f5(ic.get("ICRID")), zero)
        icrip = _f5(ic.get("ICRIP"))
        icrip = _F(c.ic_residue_incorporation_default) if icrip < 0 else icrip
    # format 61 (optempy2k.for:304-311), read back by SoilOrg_init.for:136
    icrt = _printed_int(nint(wresr), 5)
    icnod = _printed_int(nint(wresnd), 5)
    icres_r = _printed_int(int(float(icres)), 5)
    floor = _F(c.ic_print_floor)
    icren_r = _printed(max(icren, floor), 5, 2)
    icrep_r = _printed(max(icrep, floor), 5, 2)
    icrip_r = _printed(icrip, 5, 0)
    icrid_r = _printed(icrid, 5, 0)
    # SoilOrg_init.for:142-146
    icrt = zero if icrt < 0 else icrt
    icnod = zero if icnod < 0 else icnod
    if icrip_r < _F(c.residue_incorporation_min):
        icrip_r = zero
    if icrid_r < _F(c.residue_depth_min):
        icrid_r = zero
        icrip_r = zero
    return InitialResidue(pcr, icrt, icnod, icres_r, icren_r, icrep_r, icrip_r, icrid_r)


# ------------------------------------------------------------------------ RESCH048.SDA
@dataclass(frozen=True)
class ResidueRow:
    """One row of ``RESCH048.SDA`` (``IPSOIL.for:171``; ``REAL*4``)."""

    restype: str
    crop: str | None
    am: np.float32
    watfac: np.float32
    extfac: np.float32
    pslig: np.float32
    scn: np.float32
    scp: np.float32
    prlig: np.float32
    rcn: np.float32
    rcp: np.float32


def _fixed_reals(text: str, widths: Sequence[int]) -> list[np.float32] | None:
    """Fortran ``Fw.0`` reads of consecutive fields (blank -> 0); ``None`` when one does not read."""
    out: list[np.float32] = []
    k = 0
    for w in widths:
        f = text[k : k + w]
        k += w
        t = f.strip()
        if not t:
            out.append(_F(0.0))
            continue
        try:
            out.append(_F(float(t.replace("d", "e").replace("D", "e"))))
        except ValueError:
            return None
    return out


def _default_row(c: NInputCoefficients) -> ResidueRow:
    return ResidueRow(
        "RE001",
        None,
        _F(c.residue_am),
        _F(c.residue_watfac),
        _F(c.residue_extfac),
        _F(c.residue_pslig),
        _F(c.residue_scn),
        _F(c.residue_scp),
        _F(c.residue_prlig),
        _F(c.residue_rcn),
        _F(c.residue_rcp),
    )


def read_residue_table(path: str | Path | None, c: NInputCoefficients = DSSAT_N_INPUT) -> list[ResidueRow]:
    """Host-side: the ``NR`` (50) residue rows ``IPSOIL`` holds after reading ``path`` (``RESCH048.SDA``;
    ``None`` or a file without the ``@VERSION`` of a 4.8 file: the built-in defaults only; a ``path``
    that does not exist raises :class:`FileNotFoundError`, so that a missing file never runs silently
    on the defaults).
    Data lines (``IGNORE``: ``!``, ``@``, ``*`` and blank lines skipped) are read with
    ``(1X,A5,1X,A2,3F8.0,2(F8.0,2F6.0))``; a line that does not read is skipped. The rows after the
    file's carry the default values, residue type ``RE001`` and no crop."""
    nr = int(c.max_residue_types)
    rows: list[ResidueRow] = []
    if path is not None and not Path(path).is_file():
        raise FileNotFoundError(f"residue chemistry file {path} not found")
    if path is not None:
        lines = read_lines(path)
        ver = next((i for i, ln in enumerate(lines) if ln.startswith("@VERSION")), None)
        if ver is not None:
            data = [ln for ln in lines[ver + 1 :] if ln.strip() and ln[:1] not in "!@"]
            if data and not data[0].startswith(("*", "$")) and "4.8" in data[0][:9]:
                for ln in data[1:]:
                    if ln[:1] in "*$":
                        continue
                    t = ln.ljust(73)
                    vals = _fixed_reals(t[9:73], (8, 8, 8, 8, 6, 6, 8, 6, 6))
                    if vals is None:
                        continue
                    am, watfac, extfac, pslig, scn, scp, prlig, rcn, rcp = vals
                    rows.append(
                        ResidueRow(t[1:6], t[7:9], am, watfac, extfac, pslig, scn, scp, prlig, rcn, rcp)
                    )
    if len(rows) > nr:
        raise ValueError(f"{path}: {len(rows)} residue types, more than IPSOIL's {nr}")
    dflt = _default_row(c)
    return rows + [dflt] * (nr - len(rows))


@dataclass(frozen=True)
class ResidueChemistry:
    """What ``IPSOIL`` returns for one crop or residue type (``REAL*4``): the row's surface and root
    parameters after its unit and missing-value rules, the fixed decomposition constants and
    ``PRCHO``/``PRCEL`` rescaled to ``1 - PRLIG`` (as every call that asks for ``PRLIG``,
    ``PRCHO`` and ``PRCEL`` gets them)."""

    restype: str
    am: np.float32
    watfac: np.float32
    extfac: np.float32
    pslig: np.float32
    scn: np.float32
    scp: np.float32
    prlig: np.float32
    rcn: np.float32
    rcp: np.float32
    dminr: np.float32
    dsnc: np.float32
    rdcho: np.float32
    rdcel: np.float32
    rdlig: np.float32
    prcho: np.float32
    prcel: np.float32


def ipsoil(
    table: Sequence[ResidueRow],
    *,
    crop: str | None = None,
    restype: str | None = None,
    c: NInputCoefficients = DSSAT_N_INPUT,
) -> ResidueChemistry:
    """Host-side: ``IPSOIL``'s answer for ``crop`` (a two-letter code) or ``restype`` (``REnnn``) from
    the rows ``table`` of :func:`read_residue_table` (``IPSOIL.for:227-319``): a blank code is the first
    row, an unknown one the first row too."""
    jj = 0
    if restype is not None:
        if restype.strip():
            jj = next((j for j, r in enumerate(table) if r.restype == restype), 0)
    elif crop is not None:
        cr = crop.ljust(2)[:2]
        if cr.strip():
            jj = next((j for j, r in enumerate(table) if r.crop is not None and r.crop == cr), 0)
    r = table[jj]
    am = r.am
    if am < _F(c.am_units_min):
        am = _F(am * _F(c.am_units_scale))
    watfac = r.watfac
    if am < _F(c.watfac_units_am_min):
        watfac = _F(watfac * _F(c.watfac_units_scale))
    prlig = r.pslig if r.prlig < 0 else r.prlig
    prcho, prcel = _F(c.prcho), _F(c.prcel)
    reduce = _F(_F(_F(1.0) - prlig) / _F(prcho + prcel))
    rcn = r.scn if r.rcn < 0 else r.rcn
    rcp = r.scp if r.rcp < 0 else r.rcp
    return ResidueChemistry(
        restype=r.restype,
        am=am,
        watfac=watfac,
        extfac=r.extfac,
        pslig=r.pslig,
        scn=r.scn,
        scp=r.scp,
        prlig=prlig,
        rcn=rcn,
        rcp=rcp,
        dminr=_F(c.dminr),
        dsnc=_F(c.dsnc),
        rdcho=_F(c.rdcho),
        rdcel=_F(c.rdcel),
        rdlig=_F(c.rdlig),
        prcho=_F(prcho * reduce),
        prcel=_F(prcel * reduce),
    )


# ------------------------------------------------------------------------ FERCH048.SDA
@dataclass(frozen=True)
class FertilizerMaterial:
    """One ``FERCH048.SDA`` row as ``FertTypeRead`` reads it (``REAL*4``; ``fert_n``/``fert_p``/
    ``fert_k`` the ``A6`` contents) and ``HASE_check``'s element flags."""

    code: int
    name: str
    no3_pct: np.float32
    nh4_pct: np.float32
    urea_pct: np.float32
    uieff: np.float32
    uidur: np.float32
    nieff: np.float32
    nidur: np.float32
    nrl50: np.float32
    nrfnc: str
    nsigk: np.float32
    fert_n: str
    fert_p: str
    fert_k: str
    has_n: bool
    has_p: bool
    has_k: bool


def _has_element(text: str, c: NInputCoefficients) -> bool:
    """``HASE_check``: ``var`` in columns 4-6, or an ``F6.0`` content above ``1e-6``."""
    if text[3:6] in ("var", "VAR"):
        return True
    t = text.strip()
    if not t:
        return False
    try:
        return bool(_F(float(t)) > _F(c.element_present))
    except ValueError:
        return False


def read_fertilizer_materials(
    path: str | Path, c: NInputCoefficients = DSSAT_N_INPUT
) -> dict[int, FertilizerMaterial]:
    """Host-side: ``FERCH048.SDA`` -> ``{type number: material}``: the data lines after the ``@CDE``
    header (``IGNORE``: up to the next ``*`` line), read with ``(2X,I3)`` and
    ``(6X,A35,3X,8F6.0,3X,A3,F6.0,6A6)``."""
    lines = read_lines(path)
    start = next((i for i, ln in enumerate(lines) if ln.startswith("@CDE")), None)
    if start is None:
        raise ValueError(f"{path}: no @CDE header (FertTypeRead stops)")
    out: dict[int, FertilizerMaterial] = {}
    for ln in lines[start + 1 :]:
        if ln.startswith(("*", "$")):
            break
        if not ln.strip() or ln.startswith(("!", "@")):
            continue
        t = ln.ljust(140)
        code = int(t[2:5])
        v = _fixed_reals(t[44:92], (6,) * 8)
        nsigk = _fixed_reals(t[98:104], (6,))
        if v is None or nsigk is None:
            raise ValueError(f"{path}: fertiliser row {ln[:5]!r} does not read (FertTypeRead stops)")
        fn, fp, fk = t[104:110], t[110:116], t[116:122]
        no3, nh4, urea, uieff, uidur, nieff, nidur, nrl50 = v
        out[code] = FertilizerMaterial(
            code,
            t[6:41].strip(),
            no3,
            nh4,
            urea,
            uieff,
            uidur,
            nieff,
            nidur,
            nrl50,
            t[95:98],
            nsigk[0],
            fn,
            fp,
            fk,
            _has_element(fn, c),
            _has_element(fp, c),
            _has_element(fk, c),
        )
    return out


# ------------------------------------------------------------------------ *FERTILIZERS
@dataclass(frozen=True)
class FertilizerApplication:
    """One fertiliser application as ``Fert_Place`` applies it: day ``yrdoy`` (``YYYYDDD``), material
    number ``fertype``, method number ``metfer`` (``APnnn``), depth ``ferdep`` [cm] and N, P, K amounts
    ``anfer``, ``apfer``, ``akfer`` [kg ha-1] (``REAL*4`` after ``DSSAT48.INP``), the FileX record
    ``row`` (0-based) it comes from."""

    yrdoy: int
    fertype: int
    metfer: int
    ferdep: np.float32
    anfer: np.float32
    apfer: np.float32
    akfer: np.float32
    row: int


def fertilizer_option(x: Mapping[str, Any], trno: int) -> str:
    """``IFERI`` as ``Fert_Place`` uses it: the ``MANAGEMENT`` ``FERTI`` of the treatment's
    simulation-control level (none: ``R``, ``IPSIM.for:153``), upper case; a code outside ``AFRDN``
    (blank included) applies nothing (``N``, Fert_Place.for:127-133)."""
    from .native_management import treatment_levels

    tr = treatment_levels(x, trno)
    sm = int(tr.get("SM", 0) or 0)
    lev = (x.get("SIMULATION CONTROLS") or {}).get(sm) if sm > 0 else None
    if lev is None:
        return "R"
    code = str(lev.get("MANAGEMENT", {}).get("FERTI", "") or "").strip().upper()[:1]
    return code if code and code in "AFRDN" else "N"


def _section(x: Mapping[str, Any], prefix: str) -> dict[int, Any]:
    for k, v in x.items():
        if k.upper().startswith(prefix):
            return v
    return {}


def _code_number(code: Any) -> int | None:
    s = str(code).strip()
    try:
        return int(s[2:5]) if len(s) >= 5 else None
    except ValueError:
        return None


def fertilizer_applications(
    x: Mapping[str, Any],
    trno: int,
    days: Sequence[int],
    materials: Mapping[int, FertilizerMaterial],
    *,
    yrplt: int | None = None,
    c: NInputCoefficients = DSSAT_N_INPUT,
) -> list[FertilizerApplication]:
    """Host-side: the fertiliser applications of treatment ``trno`` on the simulated ``days``
    (``YYYYDDD``, the first the simulation start), in the order ``Fert_Place`` applies them (module
    docstring). ``IFERI`` ``R`` (dates) or ``D`` (days after planting, ``yrplt`` the planting day);
    ``N`` none; automatic options (``A``, ``F``) raise ``NotImplementedError``. ``IPMAN``'s checks
    stop with ``ValueError``; a method outside ``AP001``-``AP020`` becomes ``AP001`` (IPMAN.for:577-579);
    a material missing from ``materials`` raises."""
    from .native_management import treatment_levels

    tr = treatment_levels(x, trno)
    mf = int(tr.get("MF", 0) or 0)
    iferi = fertilizer_option(x, trno)
    if mf == 0 or iferi == "N":
        return []
    if iferi in "AF":
        raise NotImplementedError(
            f"treatment {trno}: automatic fertilisation (FERTI = {iferi}) is not ported"
        )
    if iferi == "D" and yrplt is None:
        raise ValueError(f"treatment {trno}: FERTI = D needs the planting day")
    level = _section(x, "FERTI").get(mf)
    if level is None:
        raise ValueError(f"treatment {trno}: fertiliser level {mf} not in the experiment file")
    first = int(days[0])
    recs: list[tuple[int, FertilizerApplication]] = []
    for i, r in enumerate(level.get("rows", [])):
        fday = int(_num(r.get("FDATE")))
        if fday < 0 or (iferi == "R" and fday % 1000 > int(c.day_of_year_max)):
            raise ValueError(f"treatment {trno}: fertiliser date {r.get('FDATE')!r} (IPMAN stops)")
        if iferi == "R":
            d = y4k_date(fday, first_weather=first)
            fday = d.year * 1000 + d.timetuple().tm_yday
            if fday < first:
                raise ValueError(
                    f"treatment {trno}: fertiliser on {fday} before the simulation start (IPMAN stops)"
                )
        dep, amt = _f5(r.get("FDEP")), _f5(r.get("FAMN"))
        for v in (dep, amt):
            if v < 0 or v > _F(c.fertilizer_amount_max):
                raise ValueError(f"treatment {trno}: fertiliser depth / amount {float(v)} (IPMAN stops)")
        ftype = _code_number(r.get("FMCD"))
        if ftype is None or not 1 <= ftype < int(c.fertilizer_type_max):
            raise ValueError(f"treatment {trno}: fertiliser type {r.get('FMCD')!r} (IPMAN stops)")
        if ftype not in materials:
            raise ValueError(f"treatment {trno}: fertiliser type {r.get('FMCD')!r} not in FERCH048.SDA")
        meth = _code_number(r.get("FACD"))
        if meth is None or not 1 <= meth <= int(c.fertilizer_method_max):
            meth = 1
        # format 77 (F5.0) read back by Fert_Place.for:194 (F6.0)
        apfer, akfer = _f5(r.get("FAMP")), _f5(r.get("FAMK"))
        app = FertilizerApplication(
            yrdoy=fday,
            fertype=ftype,
            metfer=meth,
            ferdep=_printed(dep, 5, 0),
            anfer=_printed(amt, 5, 0),
            apfer=_printed(apfer, 5, 0),
            akfer=_printed(akfer, 5, 0),
            row=i,
        )
        recs.append((fday, app))
    out: list[FertilizerApplication] = []
    for day in (int(d) for d in days):
        if iferi == "R":
            for fday, app in recs:  # Fert_Place.for:337-345
                if fday == day:
                    out.append(app)
                elif fday > day:
                    break
        else:
            assert yrplt is not None
            dap = max(0, (_as_date(day) - _as_date(yrplt)).days)
            for fday, app in recs:  # Fert_Place.for:349-357
                if (fday != 0 and dap == fday) or (fday == 0 and day == yrplt):
                    out.append(dataclasses.replace(app, yrdoy=day))
                elif fday > dap:
                    break
    return out


def _as_date(yrdoy: int) -> date:
    return date(yrdoy // 1000, 1, 1) + timedelta(days=yrdoy % 1000 - 1)


#: the ``Fert_Place`` methods the nitrogen inputs place (``FertLayers``, Mg/Fert_Place.for:742-783):
#: surface AP001 / AP003, incorporated AP002 / AP004, deep AP007 / AP009
PLACED_METHODS = (1, 2, 3, 4, 7, 9)


def unsupported_n_features(
    x: Mapping[str, Any],
    trno: int,
    materials: Mapping[int, FertilizerMaterial],
    c: NInputCoefficients = DSSAT_N_INPUT,
) -> list[str]:
    """Host-side: what of treatment ``trno``'s fertiliser the nitrogen inputs do not reproduce
    (empty: supported): the nitrogen switch off (``NITRO`` not ``Y``: ``dscsm048`` then simulates no
    soil nitrogen), automatic fertilisation, a method outside :data:`PLACED_METHODS`, a material
    with a urease or nitrification inhibitor (``UIEFF`` or ``NIEFF`` above 1e-6, which set ``UIData``
    / ``NIData``, Mg/Fert_Place.for:485-507) or with controlled release (``NRL50`` above 1e-6,
    ``HASCR``, FertType_mod.for:290), and two applications on the same day."""
    from .native_management import switches, treatment_levels

    tr = treatment_levels(x, trno)
    if switches(x, trno).nitro != "Y":
        return ["NITRO != Y: the experiment simulates no soil nitrogen (nitrogen='ceres' needs NITRO = Y)"]
    mf = int(tr.get("MF", 0) or 0)
    iferi = fertilizer_option(x, trno)
    if mf == 0 or iferi == "N":
        return []
    if iferi in "AF":
        return [f"FERTI = {iferi}: automatic fertilisation not implemented"]
    out: list[str] = []
    level = _section(x, "FERTI").get(mf, {})
    seen: set[int] = set()
    tiny = _F(c.element_present)
    for r in level.get("rows", []):
        meth = _code_number(r.get("FACD"))
        meth = 1 if meth is None or not 1 <= meth <= int(c.fertilizer_method_max) else meth
        if meth not in PLACED_METHODS:
            out.append(
                f"fertiliser method AP{meth:03d}: placement not implemented (AP001-AP004, AP007, AP009 are)"
            )
        ftype = _code_number(r.get("FMCD"))
        m = materials.get(ftype) if ftype is not None else None
        if m is not None and (m.uieff > tiny or m.nieff > tiny):
            out.append(f"fertiliser {r.get('FMCD')}: urease or nitrification inhibitor not implemented")
        if m is not None and m.nrl50 > tiny:
            out.append(f"fertiliser {r.get('FMCD')}: controlled release (NActiveSR) not implemented")
        day = int(_num(r.get("FDATE")))
        if day in seen:
            out.append(f"two fertiliser applications on {r.get('FDATE')}: same-day placement not implemented")
        seen.add(day)
    return list(dict.fromkeys(out))


# ------------------------------------------------------------------------ *RESIDUES
OM_PLACE_FOR = "Management/OM_Place.for"

#: a fully incorporated residue application is admitted with ``nitrogen="ceres"``: the port of
#: ``OM_Place`` and of ``SoilOrg`` on residue days is validated against reference runs with incorporated
#: residues (tests/integration/test_om_place_dssat.py); ``False`` refuses it again. A residue with a
#: surface share stays refused (the mulch is not ported)
INCORPORATED_RESIDUES_VALIDATED = True


class ResidueInputCoefficients(Coefficients):
    """The checks and defaults of the applied residues: ``IPRES`` (InputModule/IPMAN.for:281), the
    ``DSSAT48.INP`` record (optempy2k.for:410-413, format 79) and ``OM_Place``'s SEASINIT
    (Management/OM_Place.for:202-260)."""

    residue_max: float = coef(
        99999.0,
        "kg ha-1",
        "largest applied residue amount (and nitrogen content) IPRES accepts",
        _p(f"{IPMAN_FOR}:384", "IPRES"),
        calibrate=False,
    )
    rinp_with_depth: float = coef(
        100.0,
        "%",
        "incorporation of a residue with a depth but no incorporation percentage",
        _p(f"{IPMAN_FOR}:407", "IPRES"),
        calibrate=False,
    )
    rdep_min: float = coef(
        15.0,
        "cm",
        "least incorporation depth of an incorporated residue",
        _p(f"{IPMAN_FOR}:425", "IPRES"),
        calibrate=False,
    )
    rip_min: float = coef(
        0.001,
        "%",
        "an incorporation percentage below this is none",
        _p(f"{OM_PLACE_FOR}:216", "OM_Place"),
        calibrate=False,
    )
    resn_min: float = coef(
        1e-3,
        "%",
        "a residue nitrogen content below this takes the residue type's SCN of RESCH048.SDA",
        _p(f"{OM_PLACE_FOR}:237", "OM_Place"),
        calibrate=False,
    )
    rdep_none: float = coef(
        0.001,
        "cm",
        "an incorporation depth below this leaves the residue on the surface (RIP = 0)",
        _p(f"{OM_PLACE_FOR}:363", "OM_Place"),
        calibrate=False,
    )
    residue_code_max: int = coef(
        999,
        "-",
        "residue type numbers RE001-RE998 (the code's digits below this)",
        _p(f"{IPMAN_FOR}:364", "IPRES"),
        static=True,
    )


DSSAT_RESIDUE_INPUT = ResidueInputCoefficients()


@dataclass(frozen=True)
class ResidueApplication:
    """One applied residue as ``OM_Place`` holds it after its SEASINIT read (``REAL*4``): the day
    ``resday`` (``YYYYDDD`` for ``RESID = R``, days after planting for ``D``), the residue type
    ``restype`` (``REnnn``), dry matter ``residue`` [kg ha-1], nitrogen content ``resn`` [%], the
    incorporated percentage ``rip`` and depth ``resdep`` [cm]."""

    resday: int
    restype: str
    residue: np.float32
    resn: np.float32
    rip: np.float32
    resdep: np.float32
    row: int

    @property
    def surface_share(self) -> bool:
        """Some of the residue stays on the surface (``RIP < 100`` or no depth, OM_Place.for:363-372)."""
        return bool(self.rip < _F(100.0) or self.resdep < _F(DSSAT_RESIDUE_INPUT.rdep_none))


def residue_option(x: Mapping[str, Any], trno: int) -> str:
    """The treatment's ``RESID`` switch (``IRESI``): ``N`` without a residue level (IPRES sets ``R``
    with nitrogen on, IPMAN.for:327-328)."""
    from .native_management import switches, treatment_levels

    if int(treatment_levels(x, trno).get("MR", 0) or 0) == 0:
        return "N"
    return switches(x, trno).resid


def residue_applications(
    x: Mapping[str, Any],
    trno: int,
    table: Sequence[ResidueRow],
    *,
    first_day: int,
    c: ResidueInputCoefficients = DSSAT_RESIDUE_INPUT,
    cn: NInputCoefficients = DSSAT_N_INPUT,
) -> list[ResidueApplication]:
    """Host-side: the applied residues of treatment ``trno`` (the ``*RESIDUES`` level) as ``OM_Place``
    reads them back from ``DSSAT48.INP``: ``IPRES``'s checks and defaults (InputModule/IPMAN.for:338-436:
    nitrogen not below 0; an incorporation percentage missing with a depth: 100 % to at least 15 cm,
    without a depth: 0; an incorporated residue at least 15 cm deep), the record of format 79
    (optempy2k.for:410-413: the amount ``INT``, ``RESN`` ``F5.2``, ``RINP`` and ``RDEP`` ``F5.0``) read
    with ``(A5,3F6.0,6X,2F6.0,1X,A5)`` (OM_Place.for:212-215), ``RIP`` below 0.001 is 0, the type's
    ``RE`` prefix, and a nitrogen content below 1e-3 % the type's ``SCN`` (``IPSOIL``, :237-247).
    ``first_day`` is the simulation start (``YRSIM``, for the year of a ``YYDDD`` date). ``IPRES``'s
    stops raise ``ValueError``; automatic residue applications (``RESID = A``) ``NotImplementedError``."""
    from .native_management import treatment_levels

    iresi = residue_option(x, trno)
    if iresi == "N":
        return []
    if iresi not in "RD":
        raise NotImplementedError(f"treatment {trno}: residue option RESID = {iresi} is not ported")
    mr = int(treatment_levels(x, trno).get("MR", 0) or 0)
    level = _section(x, "RESID").get(mr)
    if level is None:
        raise ValueError(f"treatment {trno}: residue level {mr} not in the experiment file")
    out: list[ResidueApplication] = []
    for i, r in enumerate(level.get("rows", [])):
        rday = int(_num(r.get("RDATE")))
        code = str(r.get("RCOD", "") or "").strip()
        num = _code_number(code)
        if num is None or not 1 <= num < int(c.residue_code_max):
            raise ValueError(f"treatment {trno}: residue type {code!r} (IPRES stops)")
        if rday < 0 or (iresi == "R" and rday % 1000 > int(cn.day_of_year_max)):
            raise ValueError(f"treatment {trno}: residue date {r.get('RDATE')!r} (IPRES stops)")
        if iresi == "R":
            d = y4k_date(rday, first_weather=first_day)
            rday = d.year * 1000 + d.timetuple().tm_yday
            if rday < first_day:
                raise ValueError(
                    f"treatment {trno}: residue on {rday} before the simulation start (IPRES stops)"
                )
        amt = _f5(r.get("RAMT"))
        resn = max(_f5(r.get("RESN")), _F(0.0))
        rinp, rdep = _f5(r.get("RINP")), _f5(r.get("RDEP"))
        if amt < 0 or amt > _F(c.residue_max) or resn > _F(c.residue_max):
            raise ValueError(
                f"treatment {trno}: residue amount / N {float(amt)}, {float(resn)} (IPRES stops)"
            )
        if rinp < 0:
            if rdep > 0:
                rinp, rdep = _F(c.rinp_with_depth), max(rdep, _F(c.rdep_min))
            else:
                rinp = _F(0.0)
        if rinp > 0 and rdep < _F(c.rdep_min):
            rdep = max(rdep, _F(c.rdep_min))
        # DSSAT48.INP, format 79, read back by OM_Place.for:212-215
        amt_r = _printed_int(int(float(amt)), 5)
        resn_r = _printed(resn, 5, 2)
        rip_r = _printed(rinp, 5, 0)
        dep_r = _printed(rdep, 5, 0)
        if rip_r < _F(c.rip_min):
            rip_r = _F(0.0)
        restype = "RE" + code[2:5]
        if resn_r < _F(c.resn_min):
            resn_r = ipsoil(table, restype=restype).scn
        out.append(ResidueApplication(rday, restype, amt_r, resn_r, rip_r, dep_r, i))
    return out


def residue_refusals(x: Mapping[str, Any], trno: int) -> list[str]:
    """Host-side: why the applied residues of treatment ``trno`` are refused with ``nitrogen="ceres"``
    (empty: none, or admitted). A residue with a surface share is always refused (``SoilOrg``'s mulch
    couples to the soil water and evaporation, which are not ported); a fully incorporated one while
    :data:`INCORPORATED_RESIDUES_VALIDATED` is false."""
    iresi = residue_option(x, trno)
    if iresi == "N":
        return []
    if iresi not in "RD":
        return [f"RESID = {iresi}: automatic residue applications (OM_Place) not implemented"]
    try:
        apps = residue_applications(x, trno, read_residue_table(None), first_day=_first_day(x, trno))
    except (ValueError, NotImplementedError) as e:
        return [f"organic residue applications: {e}"]
    apps = [a for a in apps if a.residue > 0]  # a row without an amount adds nothing (OM_Place)
    if any(a.surface_share for a in apps):
        return [
            "applied residue left on the surface (RINP < 100 or no depth): the mulch of SoilOrg "
            "(surface residue decay, its albedo and evaporation) is not implemented"
        ]
    if apps and not INCORPORATED_RESIDUES_VALIDATED:
        return [
            "fully incorporated organic residue applications: OM_Place is ported but not yet validated "
            "against a reference run with incorporated residues"
        ]
    return []


def _first_day(x: Mapping[str, Any], trno: int) -> int:
    """The simulation start ``YYYYDDD`` of treatment ``trno`` (``SDATE`` of its simulation controls)."""
    from .native_management import treatment_levels

    sm = int(treatment_levels(x, trno).get("SM", 0) or 0)
    ctl = x.get("SIMULATION CONTROLS", {}).get(sm, {})
    sdate = ctl.get("SDATE") if isinstance(ctl, Mapping) else None
    if sdate is None and isinstance(ctl, Mapping):
        for v in ctl.values():
            if isinstance(v, Mapping) and "SDATE" in v:
                sdate = v["SDATE"]
                break
    d = y4k_date(int(_num(sdate)))
    return d.year * 1000 + d.timetuple().tm_yday
