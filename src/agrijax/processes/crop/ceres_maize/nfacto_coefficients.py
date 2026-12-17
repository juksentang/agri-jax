"""The literals of CERES-Maize's ``MZ_NFACTO`` and of the ``XNF``/``NPOOL`` lines of ``MZ_GROSUB``, as
named, documented parameters of the computed P10 producer
(:mod:`agrijax.processes.crop.ceres_maize.nfacto`).

Only these: the species nitrogen parameters (``TANCE``, ``RCNP``, ``RANCE``, ``CTCNP1/2``,
``TMNC``) and the other literals of the plant nitrogen code are declared in
:mod:`~.n_coefficients` and reach the P10 producer through the tissue-nitrogen record PN4 (the
producer reads no crop state; it was a module of ``n_supply`` until the nitrogen day's soil half was
shared, :mod:`~.nfacto`). A source test checks that no name is declared in both modules, and
``tests/integration/test_n_supply_ceres_coefficients_source.py`` checks every default against the
DSSAT-CSM v4.8.6.0 source tree.

DSSAT-CSM is distributed under the BSD 3-clause licence (Copyright 1998-2026 DSSAT Foundation,
University of Florida, International Fertilizer Development Center); this code is translated from
its source code (notice retained in ``THIRD_PARTY_NOTICES.md``).
"""

from __future__ import annotations

from typing import Any

from agrijax.core.coefficients import Coefficients, Provenance, coef
from agrijax.core.coefficients import coefficient_table as _coefficient_table

__all__ = ["DSSAT_NFACTO_COEFFICIENTS", "NfactoCoefficients", "coefficient_table"]

REF_VERSION = "dssat-4.8.6.0"
_DIR = "Plant/CERES-Maize"
_ROUTINE = {"MZ_NFACTO.for": "MZ_NFACTO", "MZ_GROSUB.for": "MZ_GROSUB"}


def _c(value: float, unit: str, description: str, source: str, fortran: str) -> Any:
    prov = Provenance.at(
        REF_VERSION, f"{_DIR}/{source}", routine=_ROUTINE[source.split(":")[0]], statement=fortran
    )
    return coef(value, unit, description, prov)


class NfactoCoefficients(Coefficients):
    """Literals of ``MZ_NFACTO`` (``DYNAMIC = INTEGR``) and of the translocatable-nitrogen lines of
    ``MZ_GROSUB``."""

    nfac_min: float = _c(
        0.001,
        "-",
        "lower bound of the nitrogen factor NFAC",
        "MZ_NFACTO.for:81",
        "NFAC   = AMAX1 (NFAC,0.001)",
    )
    ndef3_nfac: float = _c(
        0.8,
        "-",
        "NFAC below which the grain number is nitrogen-stressed",
        "MZ_NFACTO.for:90",
        "IF (NFAC .LT. 0.8) THEN",
    )
    ndef3_offset: float = _c(
        0.2,
        "-",
        "offset of the grain-number factor over NFAC",
        "MZ_NFACTO.for:91",
        "NDEF3 = 0.2 + NFAC",
    )
    nstres_low_slope: float = _c(
        1.2,
        "-",
        "slope of NSTRES in NFAC at or below the break",
        "MZ_NFACTO.for:99",
        "NSTRES = NFAC*1.2 + 0.2",
    )
    nstres_low_base: float = _c(
        0.2,
        "-",
        "NSTRES at NFAC = 0",
        "MZ_NFACTO.for:99",
        "NSTRES = NFAC*1.2 + 0.2",
    )
    nstres_break: float = _c(
        0.5,
        "-",
        "NFAC above which NSTRES takes its shallow slope",
        "MZ_NFACTO.for:100",
        "IF (NFAC .GT. 0.5) THEN",
    )
    nstres_high_slope: float = _c(
        0.4,
        "-",
        "slope of NSTRES in NFAC above the break",
        "MZ_NFACTO.for:101",
        "NSTRES = NFAC*0.4 + 0.6",
    )
    nstres_high_base: float = _c(
        0.6,
        "-",
        "intercept of NSTRES above the break",
        "MZ_NFACTO.for:101",
        "NSTRES = NFAC*0.4 + 0.6",
    )
    xnf_base: float = _c(
        0.15,
        "-",
        "fraction of the labile vegetative nitrogen available to the grain at NFAC = 0",
        "MZ_GROSUB.for:1551",
        "XNF    = 0.15  + 0.25*NFAC",
    )
    xnf_slope: float = _c(
        0.25,
        "-",
        "increase of that fraction with NFAC",
        "MZ_GROSUB.for:1551",
        "XNF    = 0.15  + 0.25*NFAC",
    )


DSSAT_NFACTO_COEFFICIENTS = NfactoCoefficients()
"""The DSSAT-CSM v4.8.6.0 values (what ``CeresNfactoParams.coefficients = None`` means)."""


def coefficient_table() -> list[dict[str, Any]]:
    """One row per coefficient, see :func:`agrijax.core.coefficients.coefficient_table`."""
    return _coefficient_table(DSSAT_NFACTO_COEFFICIENTS)
