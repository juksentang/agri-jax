"""The opt-in plant nitrogen space of CERES-Maize: the ``*NITROGEN PARAMETERS`` of the species file
as calibratable coefficients of the nitrogen day (:mod:`agrijax.models.day_dssat486_n`).

Not part of the default calibration space (:mod:`agrijax.calib.ceres`: the cultivar coefficients) and
not wired into :func:`agrijax.calib.workflow.calibrate`: a caller opts in by building the space
(:func:`n_space`) on the nitrogen day's crop parameters
(:class:`~agrijax.processes.crop.ceres_maize.n_state.CeresMaizeNParams` with array coefficients,
:func:`n_params`). Paths are relative to the crop parameters, as :data:`agrijax.calib.ceres.CERES_SPECS`.

Bounds: ``MZCER048.SPE`` has no ``MINIMA`` / ``MAXIMA`` rows for its nitrogen parameters, so the
bounds are a harness choice: :data:`SPAN` times the DSSAT-CSM v4.8.6.0 value either way (the values
of :data:`~agrijax.processes.crop.ceres_maize.n_coefficients.DSSAT_N_COEFFICIENTS`, ``MZCER048.SPE:37-42``).
The soil nitrogen coefficients (``DMINR``, the nitrification and denitrification rates) join the
space with the computed soil nitrogen of the day.

**Gradient or derivative-free.** :data:`N_DERIVATIVE_FREE` names the coefficients calibrated
derivative-free by default; it is empty until the gradient-trust report of the nitrogen day
has run: every (coefficient, treatment) pair then goes through the trust report
(:func:`n_gradient_plan`), which falls back to central secants where it finds jumps or
zero-derivative stretches (the ``NFAC`` clamp of ``MZ_NFACTO`` gives such stretches on the days the
tops are above their critical concentration).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from agrijax.processes.crop.ceres_maize import CeresMaizeParams
from agrijax.processes.crop.ceres_maize.n_coefficients import DSSAT_N_COEFFICIENTS
from agrijax.processes.crop.ceres_maize.n_state import CeresMaizeNParams

from .space import ParamSpace, ParamSpec, non_negative, positive
from .trust import GradientPlan
from .trust import gradient_plan as _trust_gradient_plan

__all__ = [
    "N_DERIVATIVE_FREE",
    "N_SPECS",
    "SPAN",
    "n_gradient_plan",
    "n_params",
    "n_space",
]

#: the bounds of every coefficient: the DSSAT value divided and multiplied by this factor (a harness
#: choice: the species file gives no bounds)
SPAN = 1.5
_SPE = "harness choice: the DSSAT-CSM v4.8.6.0 value (Genotype/MZCER048.SPE:{line}) / SPAN to * SPAN"
_N = "agrijax.processes.crop.ceres_maize.n_tissue"
_S = DSSAT_N_COEFFICIENTS.species

#: valid domains: where the plant nitrogen equations are defined for each coefficient
_DOMAIN = {
    "TMNC": positive(f"{_N}.n_conc_kernel / MZ_NFACTO: NFAC = 1 - (TCNP - TANC) / (TCNP - TMNC)"),
    "TANCE": positive(f"{_N}.n_conc_kernel: the emergence nitrogen of the tops, TANCE STOVWT"),
    "RCNP": positive("agrijax.processes.crop.ceres_maize.n_uptake: the root demand RCNP RTWT - ROOTN"),
    "RANCE": positive(f"{_N}.n_conc_kernel: the emergence nitrogen of the roots, RANCE RTWT"),
    "CTCNP1": non_negative(f"{_N}.n_conc_kernel: TCNP = exp(CTCNP1 - CTCNP2 XSTAGE) / 100"),
    "CTCNP2": non_negative(f"{_N}.n_conc_kernel: TCNP = exp(CTCNP1 - CTCNP2 XSTAGE) / 100"),
}
#: ``label: (field of CeresNSpecies, unit, MZCER048.SPE line)``
_FIELDS = {
    "TMNC": ("tmnc", "g g-1", 37),
    "TANCE": ("tance", "g g-1", 38),
    "RCNP": ("rcnp", "g g-1", 39),
    "RANCE": ("rance", "g g-1", 40),
    "CTCNP1": ("ctcnp1", "-", 41),
    "CTCNP2": ("ctcnp2", "-", 42),
}

#: the calibratable plant nitrogen coefficients with their bounds (paths in the crop parameters)
N_SPECS: dict[str, ParamSpec] = {
    label: ParamSpec(
        f"n_coefficients.species.{name}",
        float(getattr(_S, name)) / SPAN,
        float(getattr(_S, name)) * SPAN,
        unit,
        _SPE.format(line=line),
        label=label,
        domain=_DOMAIN[label],
    )
    for label, (name, unit, line) in _FIELDS.items()
}
#: the coefficients calibrated derivative-free by default (none until the gradient-trust report of the
#: nitrogen day has run, module docstring)
N_DERIVATIVE_FREE: tuple[str, ...] = ()


def n_space(names: Sequence[str] | None = None) -> ParamSpace:
    """:class:`ParamSpace` of the named :data:`N_SPECS` (``None``: all of them)."""
    return ParamSpace([N_SPECS[n] for n in (N_SPECS if names is None else names)])


def n_params(crop: CeresMaizeParams, dtype: Any = None) -> CeresMaizeNParams:
    """The crop parameters with the DSSAT plant nitrogen coefficients as arrays (``dtype``), so that
    the paths of :data:`N_SPECS` are leaves of the parameter tree."""
    base = crop if isinstance(crop, CeresMaizeNParams) else CeresMaizeNParams.of(crop)
    return base.replace(n_coefficients=DSSAT_N_COEFFICIENTS.as_arrays(dtype))


def n_gradient_plan(
    report: Mapping[str, Any],
    treatments: Mapping[str, Sequence[str]] | None = None,
    *,
    allow_gradient: Sequence[str] = (),
) -> GradientPlan:
    """:func:`agrijax.calib.trust.gradient_plan` with the nitrogen defaults: the coefficients of
    :data:`N_DERIVATIVE_FREE` derivative-free unless named in ``allow_gradient``, the others by the
    trust report, pair by pair."""
    df = tuple(n for n in N_DERIVATIVE_FREE if n not in set(allow_gradient))
    return _trust_gradient_plan(report, treatments, derivative_free=df)
